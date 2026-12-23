#pragma once

#include <lmflow/flow.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

namespace lmflow_rt {

class NativeAudioOutput {
 public:
  NativeAudioOutput() = default;
  ~NativeAudioOutput() { Close(); }

  NativeAudioOutput(const NativeAudioOutput&) = delete;
  NativeAudioOutput& operator=(const NativeAudioOutput&) = delete;

  bool Open(const std::string& preferred, int sample_rate, int channels,
            const std::string& app_name, const std::string& stream_name,
            std::string* err_out) {
    Close();
    sample_rate_ = sample_rate;
    channels_ = channels;

#if defined(__linux__)
    if (preferred == "auto" || preferred == "native" || preferred == "pulse") {
      if (OpenPulse(sample_rate, channels, app_name, stream_name, err_out)) {
        return true;
      }
      if (preferred == "pulse") return false;
    }
    if (preferred == "auto" || preferred == "native" || preferred == "alsa") {
      if (OpenAlsa(sample_rate, channels, err_out)) {
        return true;
      }
      if (preferred == "alsa") return false;
    }
#elif defined(__APPLE__)
    (void)app_name;
    (void)stream_name;
    if (preferred == "auto" || preferred == "native" || preferred == "coreaudio") {
      if (OpenCoreAudio(sample_rate, channels, err_out)) {
        return true;
      }
      if (preferred == "coreaudio") return false;
    }
#else
    (void)preferred;
    (void)app_name;
    (void)stream_name;
#endif
    if (err_out && err_out->empty()) {
      *err_out = "no native audio playback backend available";
    }
    return false;
  }

  bool IsOpen() const noexcept { return kind_ != Kind::None; }

  bool WriteF32(const float* samples, size_t num_frames, std::string* err_out) {
    if (!IsOpen() || num_frames == 0) return true;
#if defined(__linux__)
    if (kind_ == Kind::Pulse && pa_write_) {
      int pa_err = 0;
      const size_t bytes = num_frames * static_cast<size_t>(channels_) * sizeof(float);
      if (pa_write_(pa_handle_, samples, bytes, &pa_err) < 0) {
        if (err_out) *err_out = "pa_simple_write failed (code " + std::to_string(pa_err) + ")";
        return false;
      }
      return true;
    }
    if (kind_ == Kind::Alsa && alsa_writei_) {
      long rc = alsa_writei_(alsa_handle_, samples, static_cast<unsigned long>(num_frames));
      if (rc < 0 && alsa_prepare_) {
        alsa_prepare_(alsa_handle_);
        rc = alsa_writei_(alsa_handle_, samples, static_cast<unsigned long>(num_frames));
      }
      if (rc < 0) {
        if (err_out) *err_out = "snd_pcm_writei failed (code " + std::to_string(rc) + ")";
        return false;
      }
      return true;
    }
#elif defined(__APPLE__)
    if (kind_ == Kind::CoreAudio) {
      return WriteCoreAudio(samples, num_frames, err_out);
    }
#else
    (void)samples;
    (void)err_out;
#endif
    return true;
  }

  void FlushImmediate() noexcept {
#if defined(__linux__)
    if (kind_ == Kind::Pulse && pa_flush_ && pa_handle_) {
      int pa_err = 0;
      pa_flush_(pa_handle_, &pa_err);
    } else if (kind_ == Kind::Alsa && alsa_drop_ && alsa_handle_) {
      alsa_drop_(alsa_handle_);
      if (alsa_prepare_) alsa_prepare_(alsa_handle_);
    }
#elif defined(__APPLE__)
    if (kind_ == Kind::CoreAudio && aq_reset_ && aq_handle_) {
      aq_reset_(aq_handle_);
    }
#endif
  }

  void Drain() noexcept {
#if defined(__linux__)
    if (kind_ == Kind::Pulse && pa_drain_ && pa_handle_) {
      int pa_err = 0;
      pa_drain_(pa_handle_, &pa_err);
    } else if (kind_ == Kind::Alsa && alsa_drain_ && alsa_handle_) {
      alsa_drain_(alsa_handle_);
    }
#elif defined(__APPLE__)
    if (kind_ == Kind::CoreAudio && aq_stop_ && aq_handle_) {
      aq_stop_(aq_handle_, 0);
      if (aq_start_) aq_start_(aq_handle_, nullptr);
    }
#endif
  }

  void Close() noexcept {
#if defined(__linux__)
    if (kind_ == Kind::Pulse) {
      if (pa_free_ && pa_handle_) pa_free_(pa_handle_);
      pa_handle_ = nullptr;
      if (dl_handle_) dlclose(dl_handle_);
      dl_handle_ = nullptr;
    } else if (kind_ == Kind::Alsa) {
      if (alsa_close_ && alsa_handle_) alsa_close_(alsa_handle_);
      alsa_handle_ = nullptr;
      if (dl_handle_) dlclose(dl_handle_);
      dl_handle_ = nullptr;
    }
#elif defined(__APPLE__)
    if (kind_ == Kind::CoreAudio) {
      if (aq_stop_ && aq_handle_) aq_stop_(aq_handle_, 1);
      if (aq_dispose_ && aq_handle_) aq_dispose_(aq_handle_, 1);
      aq_handle_ = nullptr;
      if (dl_handle_) dlclose(dl_handle_);
      dl_handle_ = nullptr;
    }
#endif
    kind_ = Kind::None;
  }

 private:
  enum class Kind { None, Pulse, Alsa, CoreAudio };
  Kind kind_ = Kind::None;
  int sample_rate_ = 24000;
  int channels_ = 1;
  void* dl_handle_ = nullptr;

#if defined(__linux__)
  struct PaSampleSpec {
    int format;
    uint32_t rate;
    uint8_t channels;
  };
  using PaNewFn = void* (*)(const char*, const char*, int, const char*, const char*,
                            const PaSampleSpec*, const void*, const void*, int*);
  using PaWriteFn = int (*)(void*, const void*, size_t, int*);
  using PaDrainFn = int (*)(void*, int*);
  using PaFlushFn = int (*)(void*, int*);
  using PaFreeFn = void (*)(void*);

  void* pa_handle_ = nullptr;
  PaWriteFn pa_write_ = nullptr;
  PaDrainFn pa_drain_ = nullptr;
  PaFlushFn pa_flush_ = nullptr;
  PaFreeFn pa_free_ = nullptr;

  bool OpenPulse(int sample_rate, int channels, const std::string& app_name,
                 const std::string& stream_name, std::string* err_out) {
    void* lib = dlopen("libpulse-simple.so.0", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) {
      if (err_out) *err_out = "libpulse-simple.so.0 not found";
      return false;
    }
    auto pa_new = reinterpret_cast<PaNewFn>(dlsym(lib, "pa_simple_new"));
    auto pa_write = reinterpret_cast<PaWriteFn>(dlsym(lib, "pa_simple_write"));
    auto pa_drain = reinterpret_cast<PaDrainFn>(dlsym(lib, "pa_simple_drain"));
    auto pa_flush = reinterpret_cast<PaFlushFn>(dlsym(lib, "pa_simple_flush"));
    auto pa_free = reinterpret_cast<PaFreeFn>(dlsym(lib, "pa_simple_free"));
    if (!pa_new || !pa_write || !pa_free) {
      dlclose(lib);
      if (err_out) *err_out = "libpulse-simple.so.0 missing required symbols";
      return false;
    }
    PaSampleSpec ss{};
    ss.format = 5;
    ss.rate = static_cast<uint32_t>(sample_rate);
    ss.channels = static_cast<uint8_t>(channels);
    int pa_err = 0;
    void* h = pa_new(nullptr, app_name.c_str(), 1, nullptr, stream_name.c_str(),
                     &ss, nullptr, nullptr, &pa_err);
    if (!h) {
      dlclose(lib);
      if (err_out) *err_out = "pa_simple_new failed (code " + std::to_string(pa_err) + ")";
      return false;
    }
    dl_handle_ = lib;
    pa_handle_ = h;
    pa_write_ = pa_write;
    pa_drain_ = pa_drain;
    pa_flush_ = pa_flush;
    pa_free_ = pa_free;
    kind_ = Kind::Pulse;
    return true;
  }

  using AlsaOpenFn = int (*)(void**, const char*, int, int);
  using AlsaSetParamsFn = int (*)(void*, int, int, unsigned int, unsigned int, int, unsigned int);
  using AlsaWriteiFn = long (*)(void*, const void*, unsigned long);
  using AlsaVoidFn = int (*)(void*);

  void* alsa_handle_ = nullptr;
  AlsaWriteiFn alsa_writei_ = nullptr;
  AlsaVoidFn alsa_prepare_ = nullptr;
  AlsaVoidFn alsa_drop_ = nullptr;
  AlsaVoidFn alsa_drain_ = nullptr;
  AlsaVoidFn alsa_close_ = nullptr;

  bool OpenAlsa(int sample_rate, int channels, std::string* err_out) {
    void* lib = dlopen("libasound.so.2", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) {
      if (err_out) *err_out = "libasound.so.2 not found";
      return false;
    }
    auto fn_open = reinterpret_cast<AlsaOpenFn>(dlsym(lib, "snd_pcm_open"));
    auto fn_params = reinterpret_cast<AlsaSetParamsFn>(dlsym(lib, "snd_pcm_set_params"));
    auto fn_writei = reinterpret_cast<AlsaWriteiFn>(dlsym(lib, "snd_pcm_writei"));
    auto fn_prepare = reinterpret_cast<AlsaVoidFn>(dlsym(lib, "snd_pcm_prepare"));
    auto fn_drop = reinterpret_cast<AlsaVoidFn>(dlsym(lib, "snd_pcm_drop"));
    auto fn_drain = reinterpret_cast<AlsaVoidFn>(dlsym(lib, "snd_pcm_drain"));
    auto fn_close = reinterpret_cast<AlsaVoidFn>(dlsym(lib, "snd_pcm_close"));
    if (!fn_open || !fn_params || !fn_writei || !fn_close) {
      dlclose(lib);
      if (err_out) *err_out = "libasound.so.2 missing required symbols";
      return false;
    }
    void* pcm = nullptr;
    if (fn_open(&pcm, "default", 0, 0) < 0 || !pcm) {
      dlclose(lib);
      if (err_out) *err_out = "snd_pcm_open(\"default\") failed";
      return false;
    }
    if (fn_params(pcm, 14, 3, static_cast<unsigned int>(channels),
                  static_cast<unsigned int>(sample_rate), 1, 50000) < 0) {
      fn_close(pcm);
      dlclose(lib);
      if (err_out) *err_out = "snd_pcm_set_params failed";
      return false;
    }
    dl_handle_ = lib;
    alsa_handle_ = pcm;
    alsa_writei_ = fn_writei;
    alsa_prepare_ = fn_prepare;
    alsa_drop_ = fn_drop;
    alsa_drain_ = fn_drain;
    alsa_close_ = fn_close;
    kind_ = Kind::Alsa;
    return true;
  }
#elif defined(__APPLE__)
  struct Asbd {
    double mSampleRate;
    uint32_t mFormatID;
    uint32_t mFormatFlags;
    uint32_t mBytesPerPacket;
    uint32_t mFramesPerPacket;
    uint32_t mBytesPerFrame;
    uint32_t mChannelsPerFrame;
    uint32_t mBitsPerChannel;
    uint32_t mReserved;
  };
  struct AqBuffer {
    const uint32_t mAudioDataBytesCapacity;
    void* const mAudioData;
    uint32_t mAudioDataByteSize;
    void* mUserData;
    const uint32_t mPacketDescriptionCapacity;
    void* const mPacketDescriptions;
    uint32_t mPacketDescriptionCount;
  };
  using AqCallback = void (*)(void*, void*, AqBuffer*);
  using AqNewOutputFn = int32_t (*)(const Asbd*, AqCallback, void*, void*, void*, uint32_t, void**);
  using AqAllocFn = int32_t (*)(void*, uint32_t, AqBuffer**);
  using AqEnqueueFn = int32_t (*)(void*, AqBuffer*, uint32_t, const void*);
  using AqFreeFn = int32_t (*)(void*, AqBuffer*);
  using AqStartFn = int32_t (*)(void*, const void*);
  using AqResetFn = int32_t (*)(void*);
  using AqStopFn = int32_t (*)(void*, uint8_t);
  using AqDisposeFn = int32_t (*)(void*, uint8_t);

  void* aq_handle_ = nullptr;
  AqAllocFn aq_alloc_ = nullptr;
  AqEnqueueFn aq_enqueue_ = nullptr;
  AqFreeFn aq_free_ = nullptr;
  AqStartFn aq_start_ = nullptr;
  AqResetFn aq_reset_ = nullptr;
  AqStopFn aq_stop_ = nullptr;
  AqDisposeFn aq_dispose_ = nullptr;

  static void FreeOnComplete(void* user, void* aq, AqBuffer* buf) {
    auto* self = static_cast<NativeAudioOutput*>(user);
    if (self && self->aq_free_ && aq && buf) {
      self->aq_free_(aq, buf);
    }
  }

  bool OpenCoreAudio(int sample_rate, int channels, std::string* err_out) {
    void* lib = dlopen(
        "/System/Library/Frameworks/AudioToolbox.framework/AudioToolbox",
        RTLD_LAZY | RTLD_LOCAL);
    if (!lib) {
      if (err_out) *err_out = "AudioToolbox.framework could not be opened";
      return false;
    }
    auto fn_new = reinterpret_cast<AqNewOutputFn>(dlsym(lib, "AudioQueueNewOutput"));
    aq_alloc_ = reinterpret_cast<AqAllocFn>(dlsym(lib, "AudioQueueAllocateBuffer"));
    aq_enqueue_ = reinterpret_cast<AqEnqueueFn>(dlsym(lib, "AudioQueueEnqueueBuffer"));
    aq_free_ = reinterpret_cast<AqFreeFn>(dlsym(lib, "AudioQueueFreeBuffer"));
    aq_start_ = reinterpret_cast<AqStartFn>(dlsym(lib, "AudioQueueStart"));
    aq_reset_ = reinterpret_cast<AqResetFn>(dlsym(lib, "AudioQueueReset"));
    aq_stop_ = reinterpret_cast<AqStopFn>(dlsym(lib, "AudioQueueStop"));
    aq_dispose_ = reinterpret_cast<AqDisposeFn>(dlsym(lib, "AudioQueueDispose"));
    if (!fn_new || !aq_alloc_ || !aq_enqueue_ || !aq_free_ || !aq_start_ || !aq_stop_ || !aq_dispose_) {
      dlclose(lib);
      if (err_out) *err_out = "AudioToolbox missing AudioQueue symbols";
      return false;
    }
    Asbd fmt{};
    fmt.mSampleRate = static_cast<double>(sample_rate);
    fmt.mFormatID = 0x6C70636Du;
    fmt.mFormatFlags = 1u | 4u;
    fmt.mFramesPerPacket = 1;
    fmt.mChannelsPerFrame = static_cast<uint32_t>(channels);
    fmt.mBitsPerChannel = 32;
    fmt.mBytesPerFrame = static_cast<uint32_t>(channels) * sizeof(float);
    fmt.mBytesPerPacket = fmt.mBytesPerFrame;
    void* aq = nullptr;
    int32_t st = fn_new(&fmt, &NativeAudioOutput::FreeOnComplete, this, nullptr, nullptr, 0, &aq);
    if (st != 0 || !aq) {
      dlclose(lib);
      if (err_out) *err_out = "AudioQueueNewOutput failed (OSStatus " + std::to_string(st) + ")";
      return false;
    }
    if (aq_start_(aq, nullptr) != 0) {
      aq_dispose_(aq, 1);
      dlclose(lib);
      if (err_out) *err_out = "AudioQueueStart failed";
      return false;
    }
    dl_handle_ = lib;
    aq_handle_ = aq;
    kind_ = Kind::CoreAudio;
    return true;
  }

  bool WriteCoreAudio(const float* samples, size_t num_frames, std::string* err_out) {
    const uint32_t bytes =
        static_cast<uint32_t>(num_frames * static_cast<size_t>(channels_) * sizeof(float));
    AqBuffer* buf = nullptr;
    if (aq_alloc_(aq_handle_, bytes, &buf) != 0 || !buf) {
      if (err_out) *err_out = "AudioQueueAllocateBuffer failed";
      return false;
    }
    std::memcpy(buf->mAudioData, samples, bytes);
    buf->mAudioDataByteSize = bytes;
    if (aq_enqueue_(aq_handle_, buf, 0, nullptr) != 0) {
      aq_free_(aq_handle_, buf);
      if (err_out) *err_out = "AudioQueueEnqueueBuffer failed";
      return false;
    }
    return true;
  }
#endif
};

class AudioPlaybackSinkKernel final : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    if (c.NumInputs() != 1 || c.NumOutputs() != 0) {
      throw std::invalid_argument("AudioPlaybackSink expects 1 input and 0 outputs");
    }
    c.InputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
  }

  lmflow::Status Initialize(lmflow::Context& ctx) override {
    backend_ = ctx.OptionStr("backend", "auto");
    strict_device_ = ctx.OptionBool("strict_device", false);
    sample_rate_ = static_cast<int>(ctx.OptionI64("sample_rate", 24000));
    channels_ = static_cast<int>(ctx.OptionI64("channels", 1));
    app_name_ = ctx.OptionStr("app_name", "LMFlow");
    stream_name_ = ctx.OptionStr("stream_name", "AudioPlaybackSink");
    output_wav_ = ctx.OptionStr("output_wav", "");
    realtime_pace_ = ctx.OptionBool("realtime_pace", false);

    if (sample_rate_ < 8000 || sample_rate_ > 192000) {
      return ctx.Fail("AudioPlaybackSink: sample_rate must be in [8000, 192000]");
    }
    if (channels_ < 1 || channels_ > 8) {
      return ctx.Fail("AudioPlaybackSink: channels must be in [1, 8]");
    }
    if (backend_ != "auto" && backend_ != "native" && backend_ != "pulse" &&
        backend_ != "alsa" && backend_ != "coreaudio" && backend_ != "wav" &&
        backend_ != "null") {
      return ctx.Fail(("AudioPlaybackSink: unsupported backend '" + backend_ + "'").c_str());
    }
    if (backend_ == "wav" && output_wav_.empty()) {
      return ctx.Fail("AudioPlaybackSink: backend='wav' requires non-empty output_wav");
    }

    return ApplyLiveOptions(ctx, true);
  }

  lmflow::Status BeginRun(lmflow::Context&) override {
    frames_played_ = 0;
    packets_received_ = 0;
    packets_dropped_barge_in_ = 0;
    wav_pcm16_.clear();
    opened_rate_ = 0;
    opened_channels_ = 0;
    native_.Close();
    return lmflow::Status::Ok();
  }

  lmflow::Status OnOptionsUpdated(lmflow::Context& ctx) override {
    return ApplyLiveOptions(ctx, false);
  }

  lmflow::Status Process(lmflow::Context& ctx) override {
    if (ctx.InputIsEmpty(0)) return lmflow::Status::Ok();
    auto pkt = ctx.Input(0);
    if (pkt.IsEmpty()) return lmflow::Status::Ok();

    ++packets_received_;
    const int64_t ts = ctx.InputTimestamp();
    if (drop_older_than_us_ >= 0 && ts < drop_older_than_us_) {
      ++packets_dropped_barge_in_;
      ctx.CounterAdd("audio_playback.packets_dropped_barge_in", 1);
      return lmflow::Status::Ok();
    }

    int pkt_rate = sample_rate_;
    int64_t sr_meta = 0;
    if (pkt.Metadata("audio.sample_rate", &sr_meta) && sr_meta >= 8000 && sr_meta <= 192000) {
      pkt_rate = static_cast<int>(sr_meta);
    }

    LMFlowBuffer buf{};
    if (!pkt.AsBuffer(&buf) || !buf.data) {
      return ctx.Fail("AudioPlaybackSink: input 0 must be a non-null Buffer");
    }
    if (buf.ndim < 1 || buf.ndim > 2) {
      return ctx.Fail("AudioPlaybackSink: Buffer must be 1D [frames] or 2D [frames, ch]");
    }
    const size_t num_frames = static_cast<size_t>(buf.shape[0]);
    const int pkt_channels = (buf.ndim == 2) ? static_cast<int>(buf.shape[1]) : channels_;
    if (pkt_channels < 1 || pkt_channels > 8) {
      return ctx.Fail("AudioPlaybackSink: channels out of [1, 8]");
    }
    if (num_frames == 0) return lmflow::Status::Ok();

    const size_t total_samples = num_frames * static_cast<size_t>(pkt_channels);
    scratch_.resize(total_samples);
    const float gain = mute_ ? 0.0f : static_cast<float>(volume_);

    if (buf.dtype == LMFLOW_DTYPE_F32) {
      const auto* src = static_cast<const float*>(buf.data);
      for (size_t i = 0; i < total_samples; ++i) {
        scratch_[i] = std::clamp(src[i] * gain, -1.0f, 1.0f);
      }
    } else if (buf.dtype == LMFLOW_DTYPE_I16) {
      const auto* src = static_cast<const int16_t*>(buf.data);
      constexpr float kScale = 1.0f / 32768.0f;
      for (size_t i = 0; i < total_samples; ++i) {
        scratch_[i] = std::clamp(static_cast<float>(src[i]) * kScale * gain, -1.0f, 1.0f);
      }
    } else {
      return ctx.Fail("AudioPlaybackSink: Buffer dtype must be F32 or I16");
    }

    if (backend_ != "null" && backend_ != "wav") {
      if (!native_.IsOpen() || opened_rate_ != pkt_rate || opened_channels_ != pkt_channels) {
        std::string err;
        if (!native_.Open(backend_, pkt_rate, pkt_channels, app_name_, stream_name_, &err)) {
          if (strict_device_ || backend_ == "native" || backend_ == "pulse" ||
              backend_ == "alsa" || backend_ == "coreaudio") {
            return ctx.Fail(("AudioPlaybackSink: " + err).c_str());
          }
        } else {
          opened_rate_ = pkt_rate;
          opened_channels_ = pkt_channels;
        }
      }
      if (native_.IsOpen()) {
        std::string err;
        if (!native_.WriteF32(scratch_.data(), num_frames, &err)) {
          if (strict_device_) {
            return ctx.Fail(("AudioPlaybackSink: " + err).c_str());
          }
          native_.Close();
        }
      }
    }

    if (!output_wav_.empty()) {
      wav_rate_ = pkt_rate;
      wav_channels_ = pkt_channels;
      const size_t old_size = wav_pcm16_.size();
      wav_pcm16_.resize(old_size + total_samples);
      for (size_t i = 0; i < total_samples; ++i) {
        const float clamped = std::clamp(scratch_[i], -1.0f, 1.0f);
        wav_pcm16_[old_size + i] = static_cast<int16_t>(std::lrintf(clamped * 32767.0f));
      }
    }

    if (realtime_pace_ && !native_.IsOpen()) {
      const auto dur_us =
          static_cast<int64_t>((num_frames * 1000000ULL) / static_cast<size_t>(pkt_rate));
      if (dur_us > 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(dur_us));
      }
    }

    frames_played_ += num_frames;
    ctx.CounterAdd("audio_playback.frames_played", static_cast<int64_t>(num_frames));
    return lmflow::Status::Ok();
  }

  lmflow::Status EndRun(lmflow::Context& ctx) override {
    if (ctx.TerminationKind() == LMFLOW_TERMINATION_KIND_NORMAL) {
      native_.Drain();
    } else {
      native_.FlushImmediate();
    }
    native_.Close();

    if (!output_wav_.empty()) {
      WriteWavFile(output_wav_, wav_pcm16_, wav_rate_ > 0 ? wav_rate_ : sample_rate_,
                   wav_channels_ > 0 ? wav_channels_ : channels_);
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status Shutdown(lmflow::Context&) override {
    native_.Close();
    return lmflow::Status::Ok();
  }

 private:
  lmflow::Status ApplyLiveOptions(lmflow::Context& ctx, bool is_init) {
    const double vol = ctx.OptionF64("volume", 1.0);
    if (!(vol >= 0.0 && vol <= 2.0)) {
      return ctx.Fail("AudioPlaybackSink: volume must be in [0.0, 2.0]");
    }
    const bool mute = ctx.OptionBool("mute", false);
    const int64_t cancel_gen = ctx.OptionI64("cancel_generation", 0);
    const int64_t drop_ts = ctx.OptionI64("drop_older_than_us", -1);

    if (!is_init && cancel_gen != cancel_generation_) {
      native_.FlushImmediate();
      ctx.CounterAdd("audio_playback.barge_in_flushes", 1);
    }
    volume_ = vol;
    mute_ = mute;
    cancel_generation_ = cancel_gen;
    drop_older_than_us_ = drop_ts;
    return lmflow::Status::Ok();
  }

  static void WriteLe16(std::ofstream& out, uint16_t v) {
    char b[2] = {static_cast<char>(v & 0xFF), static_cast<char>((v >> 8) & 0xFF)};
    out.write(b, 2);
  }
  static void WriteLe32(std::ofstream& out, uint32_t v) {
    char b[4] = {
        static_cast<char>(v & 0xFF),
        static_cast<char>((v >> 8) & 0xFF),
        static_cast<char>((v >> 16) & 0xFF),
        static_cast<char>((v >> 24) & 0xFF),
    };
    out.write(b, 4);
  }

  static void WriteWavFile(const std::string& path, const std::vector<int16_t>& pcm,
                           int sample_rate, int channels) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
      throw std::runtime_error("AudioPlaybackSink: failed to open output_wav '" + path + "'");
    }
    const uint32_t data_bytes = static_cast<uint32_t>(pcm.size() * sizeof(int16_t));
    const uint32_t byte_rate = static_cast<uint32_t>(sample_rate * channels * 2);
    const uint16_t block_align = static_cast<uint16_t>(channels * 2);
    out.write("RIFF", 4);
    WriteLe32(out, 36u + data_bytes);
    out.write("WAVE", 4);
    out.write("fmt ", 4);
    WriteLe32(out, 16u);
    WriteLe16(out, 1u);
    WriteLe16(out, static_cast<uint16_t>(channels));
    WriteLe32(out, static_cast<uint32_t>(sample_rate));
    WriteLe32(out, byte_rate);
    WriteLe16(out, block_align);
    WriteLe16(out, 16u);
    out.write("data", 4);
    WriteLe32(out, data_bytes);
    if (!pcm.empty()) {
      out.write(reinterpret_cast<const char*>(pcm.data()),
                static_cast<std::streamsize>(data_bytes));
    }
    if (!out.good()) {
      throw std::runtime_error("AudioPlaybackSink: write failed for '" + path + "'");
    }
  }

  std::string backend_ = "auto";
  bool strict_device_ = false;
  int sample_rate_ = 24000;
  int channels_ = 1;
  std::string app_name_ = "LMFlow";
  std::string stream_name_ = "AudioPlaybackSink";
  std::string output_wav_;
  bool realtime_pace_ = false;

  double volume_ = 1.0;
  bool mute_ = false;
  int64_t cancel_generation_ = 0;
  int64_t drop_older_than_us_ = -1;

  NativeAudioOutput native_;
  int opened_rate_ = 0;
  int opened_channels_ = 0;

  std::vector<float> scratch_;
  std::vector<int16_t> wav_pcm16_;
  int wav_rate_ = 0;
  int wav_channels_ = 0;
  uint64_t frames_played_ = 0;
  uint64_t packets_received_ = 0;
  uint64_t packets_dropped_barge_in_ = 0;
};

}  // namespace lmflow_rt
