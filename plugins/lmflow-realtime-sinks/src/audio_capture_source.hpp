#pragma once

#include <lmflow/flow.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__linux__)
#include <dlfcn.h>
#endif

namespace lmflow_rt {

class AudioCaptureSourceKernel final : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    if (c.NumInputs() != 0 || c.NumOutputs() != 1) {
      throw std::invalid_argument("AudioCaptureSource expects 0 inputs and 1 output");
    }
    c.OutputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
  }

  lmflow::Status Initialize(lmflow::Context& ctx) override {
    input_wav_ = ctx.OptionStr("input_wav", "");
    backend_ = ctx.OptionStr("backend", input_wav_.empty() ? "synthetic" : "wav");
    sample_rate_ = static_cast<int>(ctx.OptionI64("sample_rate", 16000));
    channels_ = static_cast<int>(ctx.OptionI64("channels", 1));
    chunk_ms_ = static_cast<int>(ctx.OptionI64("chunk_ms", 100));
    max_chunks_ = static_cast<int>(ctx.OptionI64("max_chunks", backend_ == "synthetic" ? 10 : 0));
    loop_ = ctx.OptionBool("loop", false);
    realtime_pace_ = ctx.OptionBool("realtime_pace", false);
    tone_hz_ = ctx.OptionF64("tone_hz", 440.0);

    if (sample_rate_ < 8000 || sample_rate_ > 192000) {
      return ctx.Fail("AudioCaptureSource: sample_rate must be in [8000, 192000]");
    }
    if (channels_ < 1 || channels_ > 8) {
      return ctx.Fail("AudioCaptureSource: channels must be in [1, 8]");
    }
    if (chunk_ms_ < 5 || chunk_ms_ > 5000) {
      return ctx.Fail("AudioCaptureSource: chunk_ms must be in [5, 5000]");
    }
    if (backend_ != "synthetic" && backend_ != "wav" && backend_ != "native") {
      return ctx.Fail("AudioCaptureSource: backend must be synthetic, wav, or native");
    }
    if (backend_ == "wav" && input_wav_.empty()) {
      return ctx.Fail("AudioCaptureSource: backend='wav' requires input_wav");
    }

    return ApplyLiveOptions(ctx);
  }

  lmflow::Status BeginRun(lmflow::Context&) override {
    chunks_emitted_ = 0;
    next_ts_us_ = 0;
    wav_cursor_ = 0;
    wav_samples_.clear();
    CloseNative();

    if (backend_ == "wav") {
      LoadWav(input_wav_);
    } else if (backend_ == "native") {
      OpenNative();
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status OnOptionsUpdated(lmflow::Context& ctx) override {
    return ApplyLiveOptions(ctx);
  }

  lmflow::Status Process(lmflow::Context& ctx) override {
    if (max_chunks_ > 0 && chunks_emitted_ >= max_chunks_) {
      ctx.SourceDone();
      return lmflow::Status::Ok();
    }

    const size_t chunk_frames =
        static_cast<size_t>((static_cast<int64_t>(sample_rate_) * chunk_ms_) / 1000);
    const size_t total_samples = chunk_frames * static_cast<size_t>(channels_);
    std::vector<float> buf(total_samples, 0.0f);
    size_t produced_frames = 0;

    if (backend_ == "synthetic") {
      constexpr double kTwoPi = 6.28318530717958647692;
      const uint64_t base_frame =
          static_cast<uint64_t>(chunks_emitted_) * static_cast<uint64_t>(chunk_frames);
      for (size_t f = 0; f < chunk_frames; ++f) {
        const double t = static_cast<double>(base_frame + f) / static_cast<double>(sample_rate_);
        const double env = (std::sin(kTwoPi * 1.5 * t) > -0.2) ? 0.35 : 0.002;
        const float val = static_cast<float>(env * std::sin(kTwoPi * tone_hz_ * t));
        for (int ch = 0; ch < channels_; ++ch) {
          buf[f * static_cast<size_t>(channels_) + static_cast<size_t>(ch)] = val;
        }
      }
      produced_frames = chunk_frames;
    } else if (backend_ == "wav") {
      const size_t total_wav_frames = wav_samples_.size() / static_cast<size_t>(channels_);
      if (wav_cursor_ >= total_wav_frames) {
        if (loop_ && total_wav_frames > 0) {
          wav_cursor_ = 0;
        } else {
          ctx.SourceDone();
          return lmflow::Status::Ok();
        }
      }
      const size_t avail = total_wav_frames - wav_cursor_;
      produced_frames = std::min(chunk_frames, avail);
      const size_t copy_samples = produced_frames * static_cast<size_t>(channels_);
      std::memcpy(buf.data(),
                  wav_samples_.data() + wav_cursor_ * static_cast<size_t>(channels_),
                  copy_samples * sizeof(float));
      wav_cursor_ += produced_frames;
    } else if (backend_ == "native") {
      produced_frames = ReadNative(buf.data(), chunk_frames);
      if (produced_frames == 0) {
        ctx.SourceDone();
        return lmflow::Status::Ok();
      }
    }

    const size_t active_samples = produced_frames * static_cast<size_t>(channels_);
    const float g = mute_ ? 0.0f : static_cast<float>(gain_);
    double sum_sq = 0.0;
    for (size_t i = 0; i < active_samples; ++i) {
      const float s = std::clamp(buf[i] * g, -1.0f, 1.0f);
      buf[i] = s;
      sum_sq += static_cast<double>(s) * static_cast<double>(s);
    }
    const double rms =
        active_samples > 0 ? std::sqrt(sum_sq / static_cast<double>(active_samples)) : 0.0;
    const bool vad_active = rms >= vad_threshold_;

    int64_t shape[2] = {static_cast<int64_t>(produced_frames), static_cast<int64_t>(channels_)};
    LMFlowBuffer out_buf{};
    auto pkt = lmflow::Packet::NewBuffer(2, shape, LMFLOW_DTYPE_F32, &out_buf);
    std::memcpy(out_buf.data, buf.data(), active_samples * sizeof(float));
    pkt.SetMetadata("audio.sample_rate", static_cast<int64_t>(sample_rate_));
    pkt.SetMetadata("audio.channels", static_cast<int64_t>(channels_));
    pkt.SetMetadata("audio.sample_format", "f32");
    pkt.SetMetadata("audio.rms", rms);
    pkt.SetMetadata("audio.vad_active", vad_active);

    const int64_t ts = next_ts_us_;
    const int64_t chunk_dur_us =
        static_cast<int64_t>((produced_frames * 1000000ULL) / static_cast<size_t>(sample_rate_));
    next_ts_us_ += std::max<int64_t>(1, chunk_dur_us);
    ++chunks_emitted_;

    ctx.Emit(0, std::move(pkt).At(ts));
    ctx.CounterAdd("audio_capture.chunks_emitted", 1);

    if (max_chunks_ > 0 && chunks_emitted_ >= max_chunks_) {
      ctx.SourceDone();
      return lmflow::Status::Ok();
    }
    if (realtime_pace_ && backend_ != "native" && chunk_ms_ > 0) {
      ctx.SourceYield(static_cast<uint64_t>(chunk_ms_));
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status EndRun(lmflow::Context&) override {
    CloseNative();
    return lmflow::Status::Ok();
  }
  lmflow::Status Shutdown(lmflow::Context&) override {
    CloseNative();
    return lmflow::Status::Ok();
  }

 private:
  lmflow::Status ApplyLiveOptions(lmflow::Context& ctx) {
    const double g = ctx.OptionF64("gain", 1.0);
    if (!(g >= 0.0 && g <= 4.0)) {
      return ctx.Fail("AudioCaptureSource: gain must be in [0.0, 4.0]");
    }
    const double vad = ctx.OptionF64("vad_threshold", 0.02);
    if (!(vad >= 0.0 && vad <= 1.0)) {
      return ctx.Fail("AudioCaptureSource: vad_threshold must be in [0.0, 1.0]");
    }
    gain_ = g;
    mute_ = ctx.OptionBool("mute", false);
    vad_threshold_ = vad;
    return lmflow::Status::Ok();
  }

  static uint16_t ReadLe16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
  }
  static uint32_t ReadLe32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
  }

  void LoadWav(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
      throw std::runtime_error("AudioCaptureSource: failed to open input_wav '" + path + "'");
    }
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                               std::istreambuf_iterator<char>());
    if (bytes.size() < 44 || std::memcmp(bytes.data(), "RIFF", 4) != 0 ||
        std::memcmp(bytes.data() + 8, "WAVE", 4) != 0) {
      throw std::invalid_argument("AudioCaptureSource: invalid RIFF/WAVE header in '" + path + "'");
    }
    uint16_t audio_fmt = 0;
    uint16_t bits = 0;
    size_t pos = 12;
    while (pos + 8 <= bytes.size()) {
      const uint32_t sz = ReadLe32(bytes.data() + pos + 4);
      const size_t data_pos = pos + 8;
      if (data_pos + sz > bytes.size()) break;
      if (std::memcmp(bytes.data() + pos, "fmt ", 4) == 0 && sz >= 16) {
        audio_fmt = ReadLe16(bytes.data() + data_pos);
        channels_ = static_cast<int>(ReadLe16(bytes.data() + data_pos + 2));
        sample_rate_ = static_cast<int>(ReadLe32(bytes.data() + data_pos + 4));
        bits = ReadLe16(bytes.data() + data_pos + 14);
      } else if (std::memcmp(bytes.data() + pos, "data", 4) == 0) {
        if (audio_fmt == 1 && bits == 16) {
          const size_t count = sz / 2;
          wav_samples_.resize(count);
          for (size_t i = 0; i < count; ++i) {
            const int16_t s = static_cast<int16_t>(ReadLe16(bytes.data() + data_pos + i * 2));
            wav_samples_[i] = static_cast<float>(s) / 32768.0f;
          }
        } else if (audio_fmt == 3 && bits == 32) {
          const size_t count = sz / 4;
          wav_samples_.resize(count);
          std::memcpy(wav_samples_.data(), bytes.data() + data_pos, count * sizeof(float));
        } else {
          throw std::invalid_argument(
              "AudioCaptureSource: only 16-bit PCM or 32-bit float WAV supported");
        }
        return;
      }
      pos = data_pos + sz + (sz & 1u);
    }
    throw std::invalid_argument("AudioCaptureSource: missing data chunk in '" + path + "'");
  }

  void OpenNative() {
#if defined(__linux__)
    void* lib = dlopen("libpulse-simple.so.0", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) {
      throw std::runtime_error(
          "AudioCaptureSource: backend='native' requires libpulse-simple.so.0 on Linux");
    }
    struct PaSampleSpec {
      int format;
      uint32_t rate;
      uint8_t channels;
    };
    using PaNewFn = void* (*)(const char*, const char*, int, const char*, const char*,
                              const PaSampleSpec*, const void*, const void*, int*);
    auto pa_new = reinterpret_cast<PaNewFn>(dlsym(lib, "pa_simple_new"));
    pa_read_ = reinterpret_cast<PaReadFn>(dlsym(lib, "pa_simple_read"));
    pa_free_ = reinterpret_cast<PaFreeFn>(dlsym(lib, "pa_simple_free"));
    if (!pa_new || !pa_read_ || !pa_free_) {
      dlclose(lib);
      throw std::runtime_error("AudioCaptureSource: libpulse-simple.so.0 missing symbols");
    }
    PaSampleSpec ss{5, static_cast<uint32_t>(sample_rate_), static_cast<uint8_t>(channels_)};
    int err = 0;
    void* h = pa_new(nullptr, "LMFlow", 2, nullptr, "AudioCaptureSource",
                     &ss, nullptr, nullptr, &err);
    if (!h) {
      dlclose(lib);
      throw std::runtime_error("AudioCaptureSource: pa_simple_new(RECORD) failed (code " +
                               std::to_string(err) + ")");
    }
    dl_handle_ = lib;
    pa_handle_ = h;
#else
    throw std::runtime_error(
        "AudioCaptureSource: backend='native' is currently implemented for Linux PulseAudio/PipeWire; "
        "use backend='wav' or backend='synthetic' on this platform");
#endif
  }

  size_t ReadNative(float* out, size_t frames) {
#if defined(__linux__)
    if (!pa_handle_ || !pa_read_) return 0;
    int err = 0;
    const size_t bytes = frames * static_cast<size_t>(channels_) * sizeof(float);
    if (pa_read_(pa_handle_, out, bytes, &err) < 0) return 0;
    return frames;
#else
    (void)out;
    (void)frames;
    return 0;
#endif
  }

  void CloseNative() noexcept {
#if defined(__linux__)
    if (pa_free_ && pa_handle_) pa_free_(pa_handle_);
    pa_handle_ = nullptr;
    if (dl_handle_) dlclose(dl_handle_);
    dl_handle_ = nullptr;
#endif
  }

  std::string backend_ = "synthetic";
  std::string input_wav_;
  int sample_rate_ = 16000;
  int channels_ = 1;
  int chunk_ms_ = 100;
  int max_chunks_ = 10;
  bool loop_ = false;
  bool realtime_pace_ = false;
  double tone_hz_ = 440.0;

  double gain_ = 1.0;
  bool mute_ = false;
  double vad_threshold_ = 0.02;

  int chunks_emitted_ = 0;
  int64_t next_ts_us_ = 0;
  std::vector<float> wav_samples_;
  size_t wav_cursor_ = 0;

#if defined(__linux__)
  using PaReadFn = int (*)(void*, void*, size_t, int*);
  using PaFreeFn = void (*)(void*);
  void* dl_handle_ = nullptr;
  void* pa_handle_ = nullptr;
  PaReadFn pa_read_ = nullptr;
  PaFreeFn pa_free_ = nullptr;
#endif
};

}  // namespace lmflow_rt
