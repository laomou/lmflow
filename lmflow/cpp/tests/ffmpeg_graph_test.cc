#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ffmpeg/audio_ffmpeg.hpp"
#include "ffmpeg/video_ffmpeg.hpp"
#include "lmflow/flow.hpp"
#include "lmflow/gpu_buffer.hpp"

namespace {
namespace fs = std::filesystem;

void Require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

class TempDir {
 public:
  TempDir() {
    std::random_device random;
    path_ = fs::temp_directory_path() /
            ("lmflow-ffmpeg-test-" + std::to_string(random()) + "-" +
             std::to_string(
                 std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(path_);
  }

  ~TempDir() {
    std::error_code error;
    fs::remove_all(path_, error);
  }

  const fs::path& path() const { return path_; }

 private:
  fs::path path_;
};

std::string YamlQuote(const std::string& value) {
  std::string output = "\"";
  for (char c : value) {
    if (c == '\\' || c == '"') output.push_back('\\');
    output.push_back(c);
  }
  output.push_back('"');
  return output;
}

void WriteFile(const fs::path& path, const std::vector<uint8_t>& bytes) {
  std::ofstream stream(path, std::ios::binary);
  Require(stream.good(), "failed to open test file for writing");
  if (!bytes.empty()) {
    stream.write(reinterpret_cast<const char*>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
  }
  Require(stream.good(), "failed to write test file");
}

std::vector<uint8_t> ReadFile(const fs::path& path) {
  std::ifstream stream(path, std::ios::binary);
  Require(stream.good(), "failed to open test file for reading");
  stream.seekg(0, std::ios::end);
  const std::streamoff size = stream.tellg();
  Require(size >= 0, "failed to determine test file size");
  stream.seekg(0, std::ios::beg);
  std::vector<uint8_t> bytes(static_cast<size_t>(size));
  if (!bytes.empty()) {
    stream.read(reinterpret_cast<char*>(bytes.data()),
                static_cast<std::streamsize>(bytes.size()));
  }
  Require(stream.good(), "failed to read test file");
  return bytes;
}

void AppendLe16(std::vector<uint8_t>* bytes, uint16_t value) {
  bytes->push_back(static_cast<uint8_t>(value));
  bytes->push_back(static_cast<uint8_t>(value >> 8));
}

void AppendLe32(std::vector<uint8_t>* bytes, uint32_t value) {
  bytes->push_back(static_cast<uint8_t>(value));
  bytes->push_back(static_cast<uint8_t>(value >> 8));
  bytes->push_back(static_cast<uint8_t>(value >> 16));
  bytes->push_back(static_cast<uint8_t>(value >> 24));
}

void AppendTag(std::vector<uint8_t>* bytes, const char* tag) {
  bytes->insert(bytes->end(), tag, tag + 4);
}

uint16_t ReadLe16(const std::vector<uint8_t>& bytes, size_t offset) {
  Require(offset + 2 <= bytes.size(), "truncated WAV field");
  return static_cast<uint16_t>(bytes[offset]) |
         static_cast<uint16_t>(bytes[offset + 1]) << 8;
}

uint32_t ReadLe32(const std::vector<uint8_t>& bytes, size_t offset) {
  Require(offset + 4 <= bytes.size(), "truncated WAV field");
  return static_cast<uint32_t>(bytes[offset]) |
         static_cast<uint32_t>(bytes[offset + 1]) << 8 |
         static_cast<uint32_t>(bytes[offset + 2]) << 16 |
         static_cast<uint32_t>(bytes[offset + 3]) << 24;
}

void WriteWav(const fs::path& path, int sample_rate, int channels,
              const std::vector<int16_t>& samples) {
  Require(sample_rate > 0 && channels > 0, "invalid WAV format");
  Require(samples.size() % static_cast<size_t>(channels) == 0,
          "WAV samples are not channel-aligned");
  const uint32_t data_size = static_cast<uint32_t>(samples.size() * sizeof(int16_t));
  const uint16_t block_align = static_cast<uint16_t>(channels * sizeof(int16_t));
  std::vector<uint8_t> bytes;
  AppendTag(&bytes, "RIFF");
  AppendLe32(&bytes, 36 + data_size);
  AppendTag(&bytes, "WAVE");
  AppendTag(&bytes, "fmt ");
  AppendLe32(&bytes, 16);
  AppendLe16(&bytes, 1);  // PCM
  AppendLe16(&bytes, static_cast<uint16_t>(channels));
  AppendLe32(&bytes, static_cast<uint32_t>(sample_rate));
  AppendLe32(&bytes, static_cast<uint32_t>(sample_rate) * block_align);
  AppendLe16(&bytes, block_align);
  AppendLe16(&bytes, 16);
  AppendTag(&bytes, "data");
  AppendLe32(&bytes, data_size);
  for (int16_t sample : samples) AppendLe16(&bytes, static_cast<uint16_t>(sample));
  WriteFile(path, bytes);
}

struct WavInfo {
  int sample_rate = 0;
  int channels = 0;
  int bits_per_sample = 0;
  size_t data_size = 0;
};

WavInfo ReadWavInfo(const fs::path& path) {
  const std::vector<uint8_t> bytes = ReadFile(path);
  Require(bytes.size() >= 12 && std::memcmp(bytes.data(), "RIFF", 4) == 0 &&
              std::memcmp(bytes.data() + 8, "WAVE", 4) == 0,
          "output is not a RIFF/WAVE file");
  WavInfo info;
  bool found_format = false;
  bool found_data = false;
  size_t offset = 12;
  while (offset + 8 <= bytes.size()) {
    const char* tag = reinterpret_cast<const char*>(bytes.data() + offset);
    const uint32_t chunk_size = ReadLe32(bytes, offset + 4);
    const size_t data_offset = offset + 8;
    Require(data_offset + chunk_size <= bytes.size(), "truncated WAV chunk");
    if (std::memcmp(tag, "fmt ", 4) == 0 && chunk_size >= 16) {
      Require(ReadLe16(bytes, data_offset) == 1, "expected PCM WAV output");
      info.channels = ReadLe16(bytes, data_offset + 2);
      info.sample_rate = static_cast<int>(ReadLe32(bytes, data_offset + 4));
      info.bits_per_sample = ReadLe16(bytes, data_offset + 14);
      found_format = true;
    } else if (std::memcmp(tag, "data", 4) == 0) {
      info.data_size = chunk_size;
      found_data = true;
    }
    offset = data_offset + chunk_size + (chunk_size & 1U);
  }
  Require(found_format && found_data, "WAV output is missing fmt or data chunk");
  return info;
}

void RunGraph(const std::string& yaml, const std::string& name) {
  lmflow::Graph graph = lmflow::Graph::from_yaml(yaml.c_str());
  const lmflow::Status start = graph.start();
  Require(start.ok(), name + " start failed: " + graph.last_error());
  const lmflow::Status finish = graph.finish();
  Require(finish.ok(), name + " failed: " + graph.last_error());
}

void ExpectGraphFailure(const std::string& yaml, const std::string& expected,
                        const std::string& name) {
  lmflow::Graph graph = lmflow::Graph::from_yaml(yaml.c_str());
  lmflow::Status status = graph.start();
  if (status.ok()) status = graph.finish();
  Require(!status.ok(), name + " unexpectedly succeeded");
  Require(std::string(graph.last_error()).find(expected) != std::string::npos,
          name + " returned an unexpected error: " + graph.last_error());
}

std::string AudioGraph(const fs::path& input, const std::string& decoder_format,
                       const std::string& encoder_format, const fs::path& output) {
  return std::string(R"(
    nodes:
      - name: read
        kernel: AudioFileRead
        output_ports: [data]
        options: { path: )") + YamlQuote(input.string()) + R"( }
      - name: decode
        kernel: AudioDecode
        input_ports: [data]
        output_ports: [pcm]
        options: { format: )" + YamlQuote(decoder_format) + R"( }
      - name: encode
        kernel: AudioEncode
        input_ports: [pcm]
        output_ports: [encoded]
        options: { format: )" + YamlQuote(encoder_format) + R"( }
      - name: write
        kernel: AudioFileWrite
        input_ports: [encoded]
        options: { path: )" + YamlQuote(output.string()) + R"( }
  )";
}

std::string VideoGraph(const fs::path& input, const std::string& decoder_format,
                       const std::string& encoder_format, const fs::path& output) {
  return std::string(R"(
    nodes:
      - name: read
        kernel: VideoFileRead
        output_ports: [data]
        options: { path: )") + YamlQuote(input.string()) + R"( }
      - name: decode
        kernel: VideoDecode
        input_ports: [data]
        output_ports: [rgb]
        options: { format: )" + YamlQuote(decoder_format) + R"( }
      - name: encode
        kernel: VideoEncode
        input_ports: [rgb]
        output_ports: [encoded]
        options: { format: )" + YamlQuote(encoder_format) + R"( }
      - name: write
        kernel: VideoFileWrite
        input_ports: [encoded]
        options: { path: )" + YamlQuote(output.string()) + R"( }
  )";
}

bool LooksLikeMp3(const std::vector<uint8_t>& bytes) {
  if (bytes.size() >= 3 && std::memcmp(bytes.data(), "ID3", 3) == 0) return true;
  return bytes.size() >= 2 && bytes[0] == 0xFF &&
         (bytes[1] & 0xE0) == 0xE0;
}

void TestAvioSeekBounds() {
  size_t position = 123;
  Require(lmflow::ffmpeg::CheckedAvioSeekPosition(10, 5, &position) == 0 &&
              position == 15,
          "AVIO seek should accept a positive offset");
  Require(lmflow::ffmpeg::CheckedAvioSeekPosition(10, -10, &position) == 0 &&
              position == 0,
          "AVIO seek should accept an exact seek to zero");
  Require(lmflow::ffmpeg::CheckedAvioSeekPosition(10, -11, &position) ==
              AVERROR(EINVAL),
          "AVIO seek should reject a negative resulting position");
  Require(lmflow::ffmpeg::CheckedAvioSeekPosition(
              static_cast<uint64_t>(std::numeric_limits<int64_t>::max()), 1,
              &position) == AVERROR(EOVERFLOW),
          "AVIO seek should reject signed addition overflow");
  if (static_cast<uint64_t>(std::numeric_limits<size_t>::max()) >=
      static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    Require(lmflow::ffmpeg::CheckedAvioSeekPosition(
                static_cast<uint64_t>(std::numeric_limits<int64_t>::max()), 0,
                &position) == 0 &&
                position == static_cast<size_t>(std::numeric_limits<int64_t>::max()),
            "AVIO seek should accept the largest signed position when representable");
  } else {
    Require(lmflow::ffmpeg::CheckedAvioSeekPosition(
                static_cast<uint64_t>(std::numeric_limits<int64_t>::max()), 0,
                &position) == AVERROR(EOVERFLOW),
            "AVIO seek should reject a position outside size_t range");
  }
  if (static_cast<uint64_t>(std::numeric_limits<size_t>::max()) >
      static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    Require(lmflow::ffmpeg::CheckedAvioSeekPosition(
                static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1,
                0, &position) == AVERROR(EOVERFLOW),
            "AVIO seek should reject a base outside int64 range");
  }
  size_t write_end = 0;
  Require(lmflow::ffmpeg::CheckedAvioWriteEnd(5, 7, &write_end) == 0 &&
              write_end == 12,
          "AVIO write should accept a representable end offset");
  Require(lmflow::ffmpeg::CheckedAvioWriteEnd(
              std::numeric_limits<size_t>::max(), 1, &write_end) ==
              AVERROR(EOVERFLOW),
          "AVIO write should reject size_t addition overflow");
  Require(lmflow::ffmpeg::CheckedAvioWriteEnd(
              std::numeric_limits<size_t>::max(), 0, &write_end) == 0 &&
              write_end == std::numeric_limits<size_t>::max(),
          "AVIO write should accept a zero-length write at the maximum offset");
  std::printf("ffmpeg_graph_test: AVIO seek overflow boundaries passed\\n");
}

void TestAudioRoundTrip(const TempDir& dir) {
  constexpr int kSampleRate = 8000;
  constexpr int kFrames = 2400;
  std::vector<int16_t> pcm(static_cast<size_t>(kFrames));
  for (int i = 0; i < kFrames; ++i) {
    const double phase = 2.0 * 3.14159265358979323846 * 440.0 * i / kSampleRate;
    pcm[static_cast<size_t>(i)] = static_cast<int16_t>(12000.0 * std::sin(phase));
  }
  const fs::path wav_input = dir.path() / "input.wav";
  const fs::path mp3_output = dir.path() / "output.mp3";
  const fs::path wav_output = dir.path() / "roundtrip.wav";
  WriteWav(wav_input, kSampleRate, 1, pcm);

  RunGraph(AudioGraph(wav_input, "wav", "mp3", mp3_output),
           "WAV to MP3 graph");
  const std::vector<uint8_t> mp3 = ReadFile(mp3_output);
  Require(LooksLikeMp3(mp3), "AudioEncode(format=mp3) did not produce MP3 bytes");

  RunGraph(AudioGraph(mp3_output, "mp3", "wav", wav_output),
           "MP3 to WAV graph");
  const WavInfo wav = ReadWavInfo(wav_output);
  Require(wav.sample_rate == kSampleRate && wav.channels == 1 &&
              wav.bits_per_sample == 16 && wav.data_size > 0,
          "AudioEncode(format=wav) produced an unexpected WAV format");

  const std::vector<uint8_t> wav_bytes = ReadFile(wav_input);
  std::string error;
  lmflow::ffmpeg::AudioDecoder wrong_codec;
  Require(!wrong_codec.OpenMemory(wav_bytes, 0, 0, &error, AV_CODEC_ID_MP3),
          "AudioDecode(format=mp3) accepted WAV input");
  Require(error.find("does not match") != std::string::npos,
          "audio codec mismatch error was not descriptive");

  lmflow::ffmpeg::AudioDecoder wrong_container;
  Require(!wrong_container.OpenMemory(mp3, 0, 0, &error, AV_CODEC_ID_NONE, "wav"),
          "AudioDecode(format=wav) accepted MP3 input");
  Require(error.find("expected a wav stream") != std::string::npos,
          "audio container mismatch error was not descriptive");

  const std::string invalid_format =
      std::string(R"(
        nodes:
          - name: read
            kernel: AudioFileRead
            output_ports: [data]
            options: { path: )") + YamlQuote(wav_input.string()) + R"( }
          - name: decode
            kernel: AudioDecode
            input_ports: [data]
            output_ports: [pcm]
            options: { format: ogg }
      )";
  ExpectGraphFailure(invalid_format, "format must be mp3 or wav",
                     "invalid AudioDecode format");

  std::printf("ffmpeg_graph_test: WAV <-> MP3 graph round-trip passed\n");
}

void TestAudioGraphResetReuse(const TempDir& dir) {
  constexpr int kSampleRate = 8000;
  const fs::path input = dir.path() / "reused-audio.wav";
  const fs::path output = dir.path() / "reused-audio-out.wav";
  const std::vector<int16_t> first(2400, 12000);
  const std::vector<int16_t> second(1200, -9000);
  WriteWav(input, kSampleRate, 1, first);

  lmflow::Graph graph =
      lmflow::Graph::from_yaml(AudioGraph(input, "wav", "wav", output).c_str());
  const auto run = [&](const char* name) {
    const lmflow::Status start = graph.start();
    Require(start.ok(), std::string(name) + " start failed: " + graph.last_error());
    const lmflow::Status finish = graph.finish();
    Require(finish.ok(), std::string(name) + " finish failed: " + graph.last_error());
  };
  const auto data_size = [&]() {
    const WavInfo wav = ReadWavInfo(output);
    Require(wav.sample_rate == kSampleRate && wav.channels == 1 &&
                wav.bits_per_sample == 16,
            "reused audio graph produced an unexpected WAV format");
    return wav.data_size;
  };

  run("first audio graph run");
  Require(data_size() == first.size() * sizeof(int16_t),
          "first audio graph run produced the wrong sample count");

  WriteWav(input, kSampleRate, 1, second);
  Require(graph.reset().ok(), "audio graph reset failed");
  run("second audio graph run");
  Require(data_size() == second.size() * sizeof(int16_t),
          "second audio graph run retained prior-session audio state");

  WriteWav(input, kSampleRate, 1, {});
  Require(graph.reset().ok(), "audio graph reset before empty run failed");
  run("empty audio graph run");
  Require(fs::file_size(output) == 0,
          "empty audio graph run emitted a stale encoder finalization packet");

  std::printf("ffmpeg_graph_test: audio graph reset reuse passed\n");
}

lmflow::ffmpeg::FramePtr MakeSyntheticFrame(
    AVSampleFormat format, int sample_rate, uint64_t channel_mask,
    int nb_samples, int64_t timestamp_us, float sample_value) {
  auto frame = lmflow::ffmpeg::FramePtr(av_frame_alloc());
  Require(frame != nullptr, "av_frame_alloc failed for synthetic audio frame");
  frame->format = format;
  frame->sample_rate = sample_rate;
  frame->nb_samples = nb_samples;
  frame->pts = timestamp_us;
  frame->best_effort_timestamp = timestamp_us;
  Require(av_channel_layout_from_mask(&frame->ch_layout, channel_mask) >= 0,
          "av_channel_layout_from_mask failed for synthetic audio frame");
  Require(av_frame_get_buffer(frame.get(), 0) >= 0,
          "av_frame_get_buffer failed for synthetic audio frame");
  const int bytes = av_get_bytes_per_sample(format);
  Require(bytes > 0, "unsupported synthetic audio sample format");
  const bool planar = av_sample_fmt_is_planar(format) != 0;
  for (int i = 0; i < nb_samples; ++i) {
    for (int channel = 0; channel < frame->ch_layout.nb_channels; ++channel) {
      uint8_t* destination =
          planar
              ? frame->extended_data[channel] + static_cast<size_t>(i) * bytes
              : frame->extended_data[0] +
                    (static_cast<size_t>(i) * frame->ch_layout.nb_channels +
                     static_cast<size_t>(channel)) *
                        bytes;
      Require(
          lmflow::ffmpeg::WriteAudioSample(destination, format, sample_value),
          "failed to fill synthetic audio frame");
    }
  }
  return frame;
}

void RequireContiguousTimestamps(
    const std::vector<lmflow::ffmpeg::AudioFrame>& frames, int sample_rate) {
  Require(!frames.empty(), "cannot check timestamps for empty audio output");
  int64_t samples = 0;
  const int64_t origin = frames.front().timestamp_us;
  for (const auto& frame : frames) {
    Require(frame.sample_rate == sample_rate,
            "timestamp check encountered an unexpected sample rate");
    const int64_t expected =
        origin + av_rescale_q(samples, AVRational{1, sample_rate},
                              AVRational{1, 1000000});
    Require(frame.timestamp_us == expected,
            "audio output timestamps are not sample-contiguous");
    samples += static_cast<int64_t>(frame.samples.size() / frame.channels);
  }
}

int64_t AudioSampleCount(
    const std::vector<lmflow::ffmpeg::AudioFrame>& frames) {
  int64_t samples = 0;
  for (const auto& frame : frames) {
    Require(frame.channels > 0 &&
                frame.samples.size() % static_cast<size_t>(frame.channels) == 0,
            "synthetic audio output is not channel-aligned");
    samples += static_cast<int64_t>(frame.samples.size() / frame.channels);
  }
  return samples;
}

void CollectPendingAndDrain(lmflow::ffmpeg::AudioDecoder* decoder,
                            std::vector<lmflow::ffmpeg::AudioFrame>* frames,
                            std::string* error) {
  lmflow::ffmpeg::AudioFrame frame;
  while (lmflow::ffmpeg::AudioDecoderTestAccess::PopPending(decoder, &frame)) {
    frames->push_back(std::move(frame));
  }
  while (
      lmflow::ffmpeg::AudioDecoderTestAccess::Drain(decoder, &frame, error)) {
    frames->push_back(std::move(frame));
  }
  Require(error->empty(), "failed to drain synthetic audio decoder: " + *error);
}

void TestAudioSourcePrimingAndDrainStates() {
  class PrimingDecoder {
   public:
    bool NextFrame(lmflow::ffmpeg::AudioFrame* output, bool* eof,
                   std::string* error) {
      *error = "unexpected priming decoder error";
      if (calls_++ < 2) {
        output->samples.clear();
        output->channels = 1;
        *eof = false;
        return true;
      }
      if (calls_ == 3) {
        output->samples = {0.25F, -0.5F};
        output->channels = 1;
        *eof = false;
        return true;
      }
      *eof = true;
      return true;
    }

   private:
    int calls_ = 0;
  };

  PrimingDecoder decoder;
  lmflow::ffmpeg::AudioFrame output;
  bool eof = true;
  std::string error;
  Require(lmflow::ffmpeg::NextNonEmptyAudioFrame(&decoder, &output, &eof,
                                                 &error),
          "priming decoder failed before producing samples");
  Require(!eof && output.samples == std::vector<float>({0.25F, -0.5F}),
          "audio source did not skip empty non-EOF frames");
  Require(lmflow::ffmpeg::NextNonEmptyAudioFrame(&decoder, &output, &eof,
                                                 &error) &&
              eof,
          "audio source lost the terminal EOF after priming");

  using lmflow::ffmpeg::AudioDecoder;
  using lmflow::ffmpeg::AudioDecoderTestAccess;
  AudioDecoder no_resampler;
  Require(AudioDecoderTestAccess::DrainStatus(&no_resampler, &output, nullptr) ==
              AudioDecoderTestAccess::DrainResult::kEof,
          "draining an absent resampler did not report no-data");

  auto input = MakeSyntheticFrame(AV_SAMPLE_FMT_S16, 48000,
                                  AV_CH_LAYOUT_MONO, 1024, 0, 0.25F);
  AudioDecoder resampled;
  AudioDecoderTestAccess::Configure(&resampled, 48000, 1, 8000, 1);
  Require(AudioDecoderTestAccess::Convert(&resampled, input.get(), &output,
                                          &error),
          "failed to prime resampler drain test: " + error);
  Require(!output.samples.empty(),
          "resampler did not produce an initial frame");
  bool saw_drained_frame = false;
  for (int i = 0; i < 8; ++i) {
    const auto status =
        AudioDecoderTestAccess::DrainStatus(&resampled, &output, nullptr);
    if (status == AudioDecoderTestAccess::DrainResult::kFrame) {
      Require(!output.samples.empty(), "drain reported a frame without samples");
      saw_drained_frame = true;
      continue;
    }
    Require(status == AudioDecoderTestAccess::DrainResult::kEof,
            "resampler drain returned an unexpected error state");
    break;
  }
  Require(saw_drained_frame, "resampler drain never exposed buffered samples");
}

void TestAudioS64SaturationAndZeroLengthWrites() {
  const AVSampleFormat formats[] = {AV_SAMPLE_FMT_S64, AV_SAMPLE_FMT_S64P};
  for (AVSampleFormat format : formats) {
    const struct {
      float input;
      int64_t expected;
    } cases[] = {
        {std::numeric_limits<float>::max(),
         std::numeric_limits<int64_t>::max()},
        {-std::numeric_limits<float>::max(),
         std::numeric_limits<int64_t>::min()},
        {std::numeric_limits<float>::infinity(),
         std::numeric_limits<int64_t>::max()},
        {-std::numeric_limits<float>::infinity(),
         std::numeric_limits<int64_t>::min()},
        {1.0F, std::numeric_limits<int64_t>::max()},
        {-1.0F, std::numeric_limits<int64_t>::min()},
        {0.5F, int64_t{1} << 62},
        {std::numeric_limits<float>::quiet_NaN(), 0},
    };
    for (const auto& test : cases) {
      int64_t value = 0;
      Require(lmflow::ffmpeg::WriteAudioSample(
                  reinterpret_cast<uint8_t*>(&value), format, test.input),
              "S64 sample conversion rejected a supported format");
      Require(value == test.expected,
              "S64 sample conversion did not saturate safely");
    }
  }

  lmflow::ffmpeg::MemoryOutput output;
  Require(lmflow::ffmpeg::MemoryOutputTestAccess::Write(&output, nullptr, 0) ==
              0,
          "zero-length AVIO write with a null buffer failed");
  Require(lmflow::ffmpeg::MemoryOutputTestAccess::Write(&output, nullptr, 1) < 0,
          "non-empty AVIO write with a null buffer was accepted");
  Require(lmflow::ffmpeg::MemoryOutputTestAccess::Write(&output, nullptr, -1) < 0,
          "negative-length AVIO write was accepted");
}

void TestAudioDecoderResamplerTransitions() {
  using lmflow::ffmpeg::AudioDecoder;
  using lmflow::ffmpeg::AudioDecoderTestAccess;
  using lmflow::ffmpeg::AudioFrame;
  constexpr int kInputRate = 48000;
  constexpr int kOutputRate = 8000;
  constexpr int kSamples = 1024;
  std::string error;

  auto first_format_frame = MakeSyntheticFrame(
      AV_SAMPLE_FMT_S16, kInputRate, AV_CH_LAYOUT_MONO, kSamples, 0, 0.25F);
  auto second_format_frame = MakeSyntheticFrame(
      AV_SAMPLE_FMT_S32, 44100, AV_CH_LAYOUT_MONO, kSamples, 21333, -0.25F);

  AudioDecoder first_format_only;
  AudioDecoderTestAccess::Configure(&first_format_only, kInputRate, 1,
                                    kOutputRate, 1);
  std::vector<AudioFrame> first_format_output;
  AudioFrame output;
  Require(AudioDecoderTestAccess::Convert(
              &first_format_only, first_format_frame.get(), &output, &error),
          "failed to convert first format segment: " + error);
  first_format_output.push_back(std::move(output));
  CollectPendingAndDrain(&first_format_only, &first_format_output, &error);

  AudioDecoder second_format_only;
  AudioDecoderTestAccess::Configure(&second_format_only, 44100, 1, kOutputRate,
                                    1);
  std::vector<AudioFrame> second_format_output;
  Require(AudioDecoderTestAccess::Convert(
              &second_format_only, second_format_frame.get(), &output, &error),
          "failed to convert second format segment: " + error);
  second_format_output.push_back(std::move(output));
  CollectPendingAndDrain(&second_format_only, &second_format_output, &error);

  AudioDecoder format_transition;
  AudioDecoderTestAccess::Configure(&format_transition, kInputRate, 1,
                                    kOutputRate, 1);
  std::vector<AudioFrame> transition_output;
  Require(AudioDecoderTestAccess::Convert(
              &format_transition, first_format_frame.get(), &output, &error),
          "failed to convert format transition input: " + error);
  transition_output.push_back(std::move(output));
  Require(AudioDecoderTestAccess::Convert(
              &format_transition, second_format_frame.get(), &output, &error),
          "failed to convert changed audio format: " + error);
  transition_output.push_back(std::move(output));
  CollectPendingAndDrain(&format_transition, &transition_output, &error);
  const int64_t expected_format_samples =
      AudioSampleCount(first_format_output) +
      AudioSampleCount(second_format_output);
  Require(AudioSampleCount(transition_output) == expected_format_samples,
          "audio format change dropped delayed resampler samples");
  RequireContiguousTimestamps(transition_output, kOutputRate);

  auto first_layout_frame = MakeSyntheticFrame(
      AV_SAMPLE_FMT_S16, kInputRate, AV_CH_LAYOUT_2POINT1, kSamples, 0, 0.2F);
  auto second_layout_frame =
      MakeSyntheticFrame(AV_SAMPLE_FMT_S16, kInputRate, AV_CH_LAYOUT_SURROUND,
                         kSamples, 21333, -0.2F);
  AudioDecoder layout_transition;
  AudioDecoderTestAccess::Configure(&layout_transition, kInputRate, 3,
                                    kOutputRate, 2);
  std::vector<AudioFrame> layout_output;
  Require(AudioDecoderTestAccess::Convert(
              &layout_transition, first_layout_frame.get(), &output, &error),
          "failed to convert first channel layout: " + error);
  layout_output.push_back(std::move(output));
  SwrContext* previous_resampler =
      AudioDecoderTestAccess::Resampler(&layout_transition);
  Require(AudioDecoderTestAccess::Convert(
              &layout_transition, second_layout_frame.get(), &output, &error),
          "failed to convert changed channel layout: " + error);
  layout_output.push_back(std::move(output));
  SwrContext* current_resampler =
      AudioDecoderTestAccess::Resampler(&layout_transition);
  Require(previous_resampler != nullptr && current_resampler != nullptr &&
              previous_resampler != current_resampler,
          "same-count channel layout change reused the stale resampler");
  CollectPendingAndDrain(&layout_transition, &layout_output, &error);
  Require(AudioSampleCount(layout_output) > 0,
          "channel layout change produced no audio samples");
  RequireContiguousTimestamps(layout_output, kOutputRate);

  std::printf(
      "ffmpeg_graph_test: resampler format/layout transitions passed\n");
}

void TestAudioDecoderTimestampOverflow() {
  using lmflow::ffmpeg::AudioDecoderTestAccess;
  constexpr int64_t minimum = std::numeric_limits<int64_t>::min();
  constexpr int64_t maximum = std::numeric_limits<int64_t>::max();

  Require(AudioDecoderTestAccess::TimestampsClose(0, 0),
          "equal timestamps should be close");
  Require(AudioDecoderTestAccess::TimestampsClose(1, 0) &&
              AudioDecoderTestAccess::TimestampsClose(0, 1),
          "one-microsecond timestamp differences should be close");
  Require(AudioDecoderTestAccess::TimestampsClose(maximum, maximum - 1) &&
              AudioDecoderTestAccess::TimestampsClose(minimum + 1, minimum),
          "one-microsecond differences at int64 limits should be close");
  Require(!AudioDecoderTestAccess::TimestampsClose(maximum, -1) &&
              !AudioDecoderTestAccess::TimestampsClose(-1, maximum),
          "opposite-sign extreme timestamps should not be close");
  Require(!AudioDecoderTestAccess::TimestampsClose(maximum, minimum) &&
              !AudioDecoderTestAccess::TimestampsClose(minimum, maximum) &&
              !AudioDecoderTestAccess::TimestampsClose(maximum, 0) &&
              !AudioDecoderTestAccess::TimestampsClose(0, minimum),
          "extreme timestamp distances should not be close");

  Require(AudioDecoderTestAccess::SaturatingAdd(maximum, 1) == maximum,
          "positive timestamp overflow should saturate at INT64_MAX");
  Require(AudioDecoderTestAccess::SaturatingAdd(minimum, -1) == minimum,
          "negative timestamp overflow should saturate at INT64_MIN");
  Require(AudioDecoderTestAccess::SaturatingAdd(maximum, minimum) == -1 &&
              AudioDecoderTestAccess::SaturatingAdd(-1, 1) == 0,
          "non-overflowing timestamp addition changed its result");
  std::printf("ffmpeg_graph_test: timestamp overflow boundaries passed\n");
}

void TestAudioDecoderTimestampDiscontinuity() {
  using lmflow::ffmpeg::AudioDecoder;
  using lmflow::ffmpeg::AudioDecoderTestAccess;
  using lmflow::ffmpeg::AudioFrame;
  constexpr int kInputRate = 48000;
  constexpr int kOutputRate = 8000;
  constexpr int kSamples = 1024;
  constexpr int64_t kGapTimestampUs = 100000;
  auto first_frame = MakeSyntheticFrame(AV_SAMPLE_FMT_S16, kInputRate,
                                        AV_CH_LAYOUT_MONO, kSamples, 0, 0.25F);
  auto second_frame =
      MakeSyntheticFrame(AV_SAMPLE_FMT_S16, kInputRate, AV_CH_LAYOUT_MONO,
                         kSamples, kGapTimestampUs, -0.25F);
  std::string error;

  auto convert_segment = [&](AVFrame* input, std::vector<AudioFrame>* output) {
    AudioDecoder decoder;
    AudioDecoderTestAccess::Configure(&decoder, kInputRate, 1, kOutputRate, 1);
    AudioFrame converted;
    Require(
        AudioDecoderTestAccess::Convert(&decoder, input, &converted, &error),
        "failed to convert discontinuity fixture segment: " + error);
    output->push_back(std::move(converted));
    CollectPendingAndDrain(&decoder, output, &error);
  };
  std::vector<AudioFrame> first_segment;
  std::vector<AudioFrame> second_segment;
  convert_segment(first_frame.get(), &first_segment);
  convert_segment(second_frame.get(), &second_segment);

  AudioDecoder decoder;
  AudioDecoderTestAccess::Configure(&decoder, kInputRate, 1, kOutputRate, 1);
  std::vector<AudioFrame> output;
  AudioFrame converted;
  Require(AudioDecoderTestAccess::Convert(&decoder, first_frame.get(),
                                          &converted, &error),
          "failed to convert first timestamp segment: " + error);
  output.push_back(std::move(converted));
  Require(AudioDecoderTestAccess::Convert(&decoder, second_frame.get(),
                                          &converted, &error),
          "failed to convert timestamp discontinuity: " + error);
  output.push_back(std::move(converted));
  CollectPendingAndDrain(&decoder, &output, &error);
  const int64_t expected_samples =
      AudioSampleCount(first_segment) + AudioSampleCount(second_segment);
  Require(AudioSampleCount(output) == expected_samples,
          "timestamp discontinuity lost or duplicated samples: got " +
              std::to_string(AudioSampleCount(output)) + ", expected " +
              std::to_string(expected_samples));

  bool found_gap = false;
  int64_t gap_origin_us = 0;
  int64_t samples_after_gap = 0;
  for (const auto& frame : output) {
    if (!found_gap && frame.timestamp_us >= kGapTimestampUs) {
      Require(frame.timestamp_us == kGapTimestampUs,
              "timestamp discontinuity did not reset the output timeline");
      found_gap = true;
      gap_origin_us = frame.timestamp_us;
    }
    if (found_gap) {
      const int64_t expected_timestamp =
          gap_origin_us + av_rescale_q(samples_after_gap,
                                       AVRational{1, kOutputRate},
                                       AVRational{1, 1000000});
      Require(frame.timestamp_us == expected_timestamp,
              "audio timestamps are not contiguous after a discontinuity");
      samples_after_gap += static_cast<int64_t>(frame.samples.size());
    }
  }
  Require(found_gap,
          "timestamp discontinuity fixture produced no post-gap audio");
  std::printf("ffmpeg_graph_test: resampler timestamp discontinuity passed\n");
}

void TestAudioDecoderResampledTimestamps(const TempDir& dir) {
  constexpr int kInputRate = 48000;
  constexpr int kOutputRate = 8000;
  constexpr int kInputFrames = 5000;
  std::vector<int16_t> pcm(static_cast<size_t>(kInputFrames));
  for (int i = 0; i < kInputFrames; ++i) {
    const double phase = 2.0 * 3.14159265358979323846 * 440.0 * i / kInputRate;
    pcm[static_cast<size_t>(i)] =
        static_cast<int16_t>(12000.0 * std::sin(phase));
  }
  const fs::path wav_path = dir.path() / "resample-input.wav";
  WriteWav(wav_path, kInputRate, 1, pcm);
  const std::vector<uint8_t> wav_bytes = ReadFile(wav_path);

  std::string error;
  lmflow::ffmpeg::AudioDecoder decoder;
  Require(decoder.OpenMemory(wav_bytes, kOutputRate, 0, &error),
          "failed to open WAV resampler fixture: " + error);
  int64_t total_samples = 0;
  int64_t timestamp_origin_us = 0;
  bool first_frame = true;
  int output_frames = 0;
  for (;;) {
    lmflow::ffmpeg::AudioFrame frame;
    bool eof = false;
    Require(decoder.NextFrame(&frame, &eof, &error),
            "failed to decode resampler fixture: " + error);
    if (eof) break;
    Require(frame.sample_rate == kOutputRate && frame.channels == 1,
            "resampled audio frame has unexpected metadata");
    if (first_frame) {
      timestamp_origin_us = frame.timestamp_us;
      first_frame = false;
    }
    const int64_t expected_timestamp =
        timestamp_origin_us + av_rescale_q(total_samples,
                                           AVRational{1, kOutputRate},
                                           AVRational{1, 1000000});
    Require(frame.timestamp_us == expected_timestamp,
            "resampled audio timestamps are not sample-contiguous: got " +
                std::to_string(frame.timestamp_us) + ", expected " +
                std::to_string(expected_timestamp));
    total_samples += static_cast<int64_t>(frame.samples.size());
    ++output_frames;
  }
  const int64_t expected_samples =
      av_rescale_rnd(kInputFrames, kOutputRate, kInputRate, AV_ROUND_UP);
  const int64_t sample_difference = total_samples > expected_samples
                                        ? total_samples - expected_samples
                                        : expected_samples - total_samples;
  Require(output_frames > 1,
          "resampler fixture did not produce multiple output frames");
  Require(sample_difference <= 2,
          "resampler fixture lost or duplicated samples: got " +
              std::to_string(total_samples) + ", expected " +
              std::to_string(expected_samples));
  std::printf("ffmpeg_graph_test: resampled timestamps and drain passed\n");
}

void TestAudioEncoderPacketTimestamps() {
  constexpr int kSampleRate = 8000;
  constexpr int kFrames = 5000;
  lmflow::ffmpeg::AudioFrame input;
  input.sample_rate = kSampleRate;
  input.channels = 1;
  input.samples.resize(static_cast<size_t>(kFrames));
  for (int i = 0; i < kFrames; ++i) {
    const double phase = 2.0 * 3.14159265358979323846 * 440.0 * i / kSampleRate;
    input.samples[static_cast<size_t>(i)] =
        static_cast<float>(0.25 * std::sin(phase));
  }
  std::string error;
  lmflow::ffmpeg::AudioEncoder encoder(AV_CODEC_ID_MP3, "mp3");
  Require(encoder.AddFrame(input, &error),
          "failed to encode MP3 PTS fixture: " + error);
  std::vector<uint8_t> mp3;
  Require(encoder.Finish(&mp3, &error),
          "failed to finish MP3 PTS fixture: " + error);

  lmflow::ffmpeg::MemoryInput memory(mp3);
  AVFormatContext* format = nullptr;
  Require(memory.Open(&format, &error),
          "failed to open MP3 PTS fixture: " + error);
  lmflow::ffmpeg::FormatContextPtr format_holder(format);
  const int stream_index =
      av_find_best_stream(format, AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);
  Require(stream_index >= 0, "MP3 PTS fixture has no audio stream");
  AVStream* stream = format->streams[stream_index];
  int64_t first_pts = AV_NOPTS_VALUE;
  int64_t previous_end = AV_NOPTS_VALUE;
  int packets = 0;
  for (;;) {
    lmflow::ffmpeg::PacketPtr packet(av_packet_alloc());
    Require(packet != nullptr, "av_packet_alloc failed for MP3 PTS fixture");
    const int result = av_read_frame(format, packet.get());
    if (result == AVERROR_EOF) break;
    Require(result >= 0, "failed to read MP3 PTS packet: " +
                             lmflow::ffmpeg::AvError(result));
    if (packet->stream_index != stream_index) continue;
    Require(packet->pts != AV_NOPTS_VALUE && packet->duration > 0,
            "MP3 packet has invalid timestamp or duration");
    if (first_pts == AV_NOPTS_VALUE) first_pts = packet->pts;
    if (previous_end != AV_NOPTS_VALUE) {
      Require(packet->pts == previous_end,
              "MP3 packet timestamps are not contiguous");
    }
    previous_end = packet->pts + packet->duration;
    ++packets;
  }
  Require(packets >= 2, "MP3 PTS fixture produced fewer than two packets");
  const int64_t duration_samples = av_rescale_q(
      previous_end - first_pts, stream->time_base, AVRational{1, kSampleRate});
  Require(duration_samples >= kFrames,
          "MP3 packet timestamps advance by less than the frame sample count");
  std::printf("ffmpeg_graph_test: audio encoder packet timestamps passed\n");
}

void TestMemoryOutputFlushError() {
  std::string error;
  lmflow::ffmpeg::MemoryOutput output;
  Require(output.Open("mp3", &error), "failed to open MemoryOutput: " + error);
  const uint8_t payload[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  avio_write(output.context()->pb, payload, sizeof(payload));
  Require(output.context()->pb->error == 0,
          "failed to buffer MemoryOutput payload");
  output.SetWriteFailureAfterForTest(0);
  std::vector<uint8_t> bytes{0xAA};
  Require(!output.Finish(&bytes, &error),
          "MemoryOutput::Finish ignored the final AVIO write failure");
  Require(error.find("avio_flush failed") != std::string::npos,
          "MemoryOutput::Finish returned an unhelpful flush error: " + error);
  Require(bytes.size() == 1 && bytes[0] == 0xAA,
          "MemoryOutput::Finish replaced output after a failed flush");
  std::printf("ffmpeg_graph_test: MemoryOutput final flush error passed\n");
}

std::vector<lmflow::ffmpeg::VideoFrame> MakeVideoFrames() {
  constexpr int kWidth = 32;
  constexpr int kHeight = 24;
  constexpr int kFrames = 6;
  std::vector<lmflow::ffmpeg::VideoFrame> frames;
  frames.reserve(kFrames);
  for (int index = 0; index < kFrames; ++index) {
    lmflow::ffmpeg::VideoFrame frame;
    frame.width = kWidth;
    frame.height = kHeight;
    frame.fps_num = 6;
    frame.fps_den = 1;
    frame.timestamp_us = static_cast<int64_t>(index) * 1000000 / frame.fps_num;
    frame.rgb.resize(static_cast<size_t>(kWidth * kHeight * 3));
    for (int y = 0; y < kHeight; ++y) {
      for (int x = 0; x < kWidth; ++x) {
        const size_t offset = static_cast<size_t>((y * kWidth + x) * 3);
        frame.rgb[offset] = static_cast<uint8_t>(x * 255 / (kWidth - 1));
        frame.rgb[offset + 1] = static_cast<uint8_t>(y * 255 / (kHeight - 1));
        frame.rgb[offset + 2] = static_cast<uint8_t>(index * 255 / (kFrames - 1));
      }
    }
    frames.push_back(std::move(frame));
  }
  return frames;
}

bool HasEncoder(const char* name) {
  return avcodec_find_encoder_by_name(name) != nullptr;
}

void RequireVideoPacketTimeline(
    const std::vector<uint8_t>& bytes, AVCodecID expected_codec,
    const std::vector<lmflow::ffmpeg::VideoFrame>& frames,
    bool check_final_duration, const std::string& label) {
  std::string error;
  lmflow::ffmpeg::MemoryInput memory(bytes);
  AVFormatContext* format = nullptr;
  Require(memory.Open(&format, &error),
          "failed to open " + label + " timestamp fixture: " + error);
  lmflow::ffmpeg::FormatContextPtr format_holder(format);
  const int stream_index =
      av_find_best_stream(format, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
  Require(stream_index >= 0, label + " has no video stream");
  AVStream* stream = format->streams[stream_index];
  Require(stream->codecpar->codec_id == expected_codec,
          label + " has the wrong codec");

  const int64_t origin_us = frames.front().timestamp_us;
  const AVRational microsecond_time_base{1, 1000000};
  const int64_t nominal_duration_us =
      lmflow::ffmpeg::NominalVideoFrameDurationUs(frames.front().fps_num,
                                                 frames.front().fps_den);
  size_t index = 0;
  int64_t last_end_pts = AV_NOPTS_VALUE;
  for (;;) {
    lmflow::ffmpeg::PacketPtr packet(av_packet_alloc());
    Require(packet != nullptr, "av_packet_alloc failed for " + label);
    const int result = av_read_frame(format, packet.get());
    if (result == AVERROR_EOF) break;
    Require(result >= 0, "failed to read " + label + " packet: " +
                             lmflow::ffmpeg::AvError(result));
    if (packet->stream_index != stream_index) continue;
    Require(index < frames.size(), label + " has too many packets");
    const int64_t pts_us = frames[index].timestamp_us - origin_us;
    const int64_t duration_us =
        index + 1 < frames.size()
            ? frames[index + 1].timestamp_us - frames[index].timestamp_us
            : nominal_duration_us;
    const int64_t expected_pts =
        av_rescale_q(pts_us, microsecond_time_base, stream->time_base);
    const int64_t expected_duration =
        av_rescale_q(duration_us, microsecond_time_base, stream->time_base);
    Require(packet->pts == expected_pts,
            label + " packet " + std::to_string(index) + " PTS changed: got " +
                std::to_string(packet->pts) + ", expected " +
                std::to_string(expected_pts));
    Require(packet->duration > 0,
            label + " packet " + std::to_string(index) +
                " has no positive duration");
    if (index + 1 < frames.size() || check_final_duration) {
      const int64_t duration_difference =
          packet->duration > expected_duration
              ? packet->duration - expected_duration
              : expected_duration - packet->duration;
      Require(duration_difference <= 1,
              label + " packet " + std::to_string(index) +
                  " duration changed: got " +
                  std::to_string(packet->duration) + ", expected " +
                  std::to_string(expected_duration) + " (time_base " +
                  std::to_string(stream->time_base.num) + "/" +
                  std::to_string(stream->time_base.den) + ", input gap " +
                  std::to_string(duration_us) + "us)");
    }
    last_end_pts = packet->pts + packet->duration;
    ++index;
  }
  Require(index == frames.size(),
          label + " changed the packet/frame count: got " +
              std::to_string(index) + ", expected " +
              std::to_string(frames.size()));
  if (check_final_duration && last_end_pts != AV_NOPTS_VALUE &&
      format->duration != AV_NOPTS_VALUE) {
    const int64_t container_end = av_rescale_q(
        format->duration, AVRational{1, AV_TIME_BASE}, stream->time_base);
    const int64_t duration_difference =
        container_end > last_end_pts ? container_end - last_end_pts
                                     : last_end_pts - container_end;
    Require(duration_difference <= 1,
            label + " container duration changed: got " +
                std::to_string(container_end) + ", expected " +
                std::to_string(last_end_pts));
  }
}

void RequireDecodedVideoTimeline(
    const std::vector<uint8_t>& bytes,
    const std::vector<lmflow::ffmpeg::VideoFrame>& frames,
    const std::string& label) {
  std::string error;
  lmflow::ffmpeg::VideoDecoder decoder;
  Require(decoder.OpenMemory(bytes, &error),
          "failed to open " + label + " decoded timestamp fixture: " + error);
  const int64_t origin_us = frames.front().timestamp_us;
  size_t index = 0;
  for (;;) {
    lmflow::ffmpeg::VideoFrame frame;
    bool eof = false;
    Require(decoder.NextFrame(&frame, &eof, &error),
            "failed to decode " + label + " timestamp fixture: " + error);
    if (eof) break;
    Require(index < frames.size(), label + " decoded too many frames");
    Require(frame.timestamp_us == frames[index].timestamp_us - origin_us,
            label + " decoded frame " + std::to_string(index) +
                " timestamp changed: got " +
                std::to_string(frame.timestamp_us) + ", expected " +
                std::to_string(frames[index].timestamp_us - origin_us));
    ++index;
  }
  Require(index == frames.size(),
          label + " decoded the wrong number of frames: got " +
              std::to_string(index) + ", expected " +
              std::to_string(frames.size()));
}

void TestVideoTimestampHelpers() {
  lmflow::ffmpeg::VideoTimestampTracker tracker;
  const AVRational microseconds{1, 1000000};
  Require(tracker.Next(AV_NOPTS_VALUE, microseconds, 30, 1) == 0,
          "PTS-less first video frame must start at timestamp zero");
  Require(tracker.Next(AV_NOPTS_VALUE, microseconds, 30, 1) == 33333,
          "PTS-less video frame did not advance by the nominal duration");
  Require(tracker.Next(100000, microseconds, 30, 1) == 100000,
          "real video timestamp did not replace the fallback timeline");
  Require(tracker.Next(AV_NOPTS_VALUE, microseconds, 30, 1) == 133333,
          "fallback timeline did not resume after a real timestamp");

  std::vector<lmflow::ffmpeg::VideoFrame> frames = MakeVideoFrames();
  constexpr int64_t origin_us = 500000;
  constexpr int64_t gaps_us[] = {100000, 300000, 50000, 350000, 125000};
  int64_t timestamp_us = origin_us;
  for (size_t index = 0; index < frames.size(); ++index) {
    frames[index].timestamp_us = timestamp_us;
    if (index + 1 < frames.size()) timestamp_us += gaps_us[index];
  }
  const int64_t nominal_us =
      lmflow::ffmpeg::NominalVideoFrameDurationUs(6, 1);
  int64_t relative_pts_us = 0;
  for (size_t index = 0; index < frames.size(); ++index) {
    Require(lmflow::ffmpeg::VideoPacketDurationUs(
                frames, origin_us, nominal_us, relative_pts_us) ==
                (index + 1 < frames.size() ? gaps_us[index] : nominal_us),
            "packet duration was not recovered from its own PTS");
    if (index + 1 < frames.size()) relative_pts_us += gaps_us[index];
  }
  Require(lmflow::ffmpeg::VideoPacketDurationUs(frames, origin_us, nominal_us,
                                                -1) == 100000,
          "packet before the first input frame used the wrong duration");
  Require(lmflow::ffmpeg::VideoPacketDurationUs(frames, origin_us, nominal_us,
                                                relative_pts_us - 1) == 125000,
          "packet between input frames used the next frame's duration");
  Require(lmflow::ffmpeg::VideoPacketDurationUs(frames, origin_us, nominal_us,
                                                relative_pts_us + 1) == nominal_us,
          "flushed tail packet did not use the nominal duration");
  std::printf("ffmpeg_graph_test: video timestamp helpers passed\n");
}

void TestVideoEncoderRejectsInvalidTimestamps() {
  Require(lmflow::ffmpeg::NominalVideoFrameDurationUs(6, 1) == 166667,
          "nominal duration for 6 fps is incorrect");
  Require(lmflow::ffmpeg::NominalVideoFrameDurationUs(30000, 1001) == 33367,
          "nominal duration for 30000/1001 fps is incorrect");
  Require(lmflow::ffmpeg::NominalVideoFrameDurationUs(1, 1) == 1000000,
          "nominal duration for 1 fps is incorrect");
  Require(lmflow::ffmpeg::NominalVideoFrameDurationUs(0, 1) == 0,
          "invalid frame rate should not produce a nominal duration");

  std::string error;
  const std::vector<lmflow::ffmpeg::VideoFrame> frames = MakeVideoFrames();

  lmflow::ffmpeg::VideoFrame negative = frames.front();
  negative.timestamp_us = -1;
  lmflow::ffmpeg::VideoEncoder negative_encoder(AV_CODEC_ID_H264, "mp4");
  Require(!negative_encoder.AddFrame(negative, &error) &&
              error.find("timestamps must be non-negative") != std::string::npos,
          "VideoEncoder accepted a negative timestamp");

  lmflow::ffmpeg::VideoEncoder duplicate_encoder(AV_CODEC_ID_H264, "mp4");
  Require(duplicate_encoder.AddFrame(frames.front(), &error),
          "failed to add first duplicate-timestamp frame: " + error);
  Require(!duplicate_encoder.AddFrame(frames.front(), &error) &&
              error.find("timestamps must be strictly increasing") !=
                  std::string::npos,
          "VideoEncoder accepted duplicate timestamps");

  lmflow::ffmpeg::VideoEncoder decreasing_encoder(AV_CODEC_ID_H264, "mp4");
  Require(decreasing_encoder.AddFrame(frames[1], &error),
          "failed to add first decreasing-timestamp frame: " + error);
  lmflow::ffmpeg::VideoFrame earlier = frames.front();
  Require(!decreasing_encoder.AddFrame(earlier, &error) &&
              error.find("timestamps must be strictly increasing") !=
                  std::string::npos,
          "VideoEncoder accepted decreasing timestamps");

  std::printf("ffmpeg_graph_test: invalid video timestamps rejected\n");
}

void TestVideoTimestampPreservation(const TempDir& dir) {
  if (!HasEncoder("libx264") || !HasEncoder("libx265")) {
    std::printf("ffmpeg_graph_test: skip video timestamp preservation; "
                "libx264/libx265 are unavailable\n");
    return;
  }

  std::vector<lmflow::ffmpeg::VideoFrame> frames = MakeVideoFrames();
  constexpr int64_t kTimestampOriginUs = 500000;
  constexpr int64_t kFrameGapsUs[] = {100000, 300000, 50000, 350000, 125000};
  int64_t timestamp_us = kTimestampOriginUs;
  for (size_t index = 0; index < frames.size(); ++index) {
    frames[index].timestamp_us = timestamp_us;
    if (index + 1 < frames.size()) timestamp_us += kFrameGapsUs[index];
  }

  std::vector<uint8_t> h264;
  std::string error;
  lmflow::ffmpeg::VideoEncoder encoder(AV_CODEC_ID_H264, "mp4");
  for (const auto& frame : frames) {
    Require(encoder.AddFrame(frame, &error),
            "failed to add variable-timestamp H.264 frame: " + error);
  }
  Require(encoder.Finish(&h264, &error),
          "failed to finish variable-timestamp H.264: " + error);
  RequireVideoPacketTimeline(h264, AV_CODEC_ID_H264, frames, true,
                             "direct H.264 output");

  const fs::path h264_input = dir.path() / "vfr-input-h264.mp4";
  const fs::path h265_output = dir.path() / "vfr-output-h265.mp4";
  WriteFile(h264_input, h264);
  RunGraph(VideoGraph(h264_input, "h264", "h265", h265_output),
           "variable-timestamp H.264 to H.265 graph");
  const std::vector<uint8_t> h265 = ReadFile(h265_output);
  RequireVideoPacketTimeline(h265, AV_CODEC_ID_H265, frames, false,
                             "transcoded H.265 output");
  RequireDecodedVideoTimeline(h265, frames, "transcoded H.265 output");

  std::printf("ffmpeg_graph_test: variable video timestamps preserved\n");
}

void TestVideoRoundTrip(const TempDir& dir) {
  if (!HasEncoder("libx264") || !HasEncoder("libx265")) {
    std::printf("ffmpeg_graph_test: skip H.264/H.265 round-trip; "
                "libx264/libx265 are unavailable\n");
    return;
  }

  const std::vector<lmflow::ffmpeg::VideoFrame> frames = MakeVideoFrames();
  std::vector<uint8_t> h264;
  std::string error;
  lmflow::ffmpeg::VideoEncoder encoder(AV_CODEC_ID_H264, "mp4");
  for (const auto& frame : frames) {
    Require(encoder.AddFrame(frame, &error), "failed to encode H.264: " + error);
  }
  Require(encoder.Finish(&h264, &error), "failed to finish H.264: " + error);
  Require(!h264.empty(), "H.264 encoder produced no bytes");

  const fs::path h264_input = dir.path() / "input-h264.mp4";
  const fs::path h265_output = dir.path() / "output-h265.mp4";
  WriteFile(h264_input, h264);
  RunGraph(VideoGraph(h264_input, "h264", "h265", h265_output),
           "H.264 to H.265 graph");
  const std::vector<uint8_t> h265 = ReadFile(h265_output);
  Require(!h265.empty(), "VideoEncode(format=h265) produced no bytes");

  lmflow::ffmpeg::VideoDecoder decoder;
  Require(decoder.OpenMemory(h265, &error, AV_CODEC_ID_H265),
          "failed to open H.265 output: " + error);
  int decoded_frames = 0;
  for (;;) {
    lmflow::ffmpeg::VideoFrame frame;
    bool eof = false;
    Require(decoder.NextFrame(&frame, &eof, &error),
            "failed to decode H.265 output: " + error);
    if (eof) break;
    Require(frame.width == frames.front().width &&
                frame.height == frames.front().height &&
                frame.rgb.size() ==
                    static_cast<size_t>(frame.width * frame.height * 3),
            "decoded H.265 frame has unexpected dimensions");
    ++decoded_frames;
  }
  Require(decoded_frames == static_cast<int>(frames.size()),
          "H.264 to H.265 round-trip changed the frame count");

  lmflow::ffmpeg::VideoDecoder wrong_codec;
  Require(!wrong_codec.OpenMemory(h264, &error, AV_CODEC_ID_H265),
          "VideoDecode(format=h265) accepted H.264 input");
  Require(error.find("does not match") != std::string::npos,
          "video codec mismatch error was not descriptive");

  ExpectGraphFailure(VideoGraph(h264_input, "av1", "h265", h265_output),
                     "format must be h264 or h265",
                     "invalid VideoDecode format");
  ExpectGraphFailure(VideoGraph(h264_input, "h264", "av1", h265_output),
                     "format must be h264 or h265",
                     "invalid VideoEncode format");

  std::printf("ffmpeg_graph_test: H.264 -> H.265 graph round-trip passed\n");
}

void TestVideoGraphResetReuse(const TempDir& dir) {
  if (!HasEncoder("libx264") || !HasEncoder("libx265")) {
    std::printf("ffmpeg_graph_test: skip graph reset reuse; "
                "libx264/libx265 are unavailable\n");
    return;
  }

  const auto encode_h264 = [](const std::vector<lmflow::ffmpeg::VideoFrame>& frames,
                              std::vector<uint8_t>* bytes) {
    std::string error;
    lmflow::ffmpeg::VideoEncoder encoder(AV_CODEC_ID_H264, "mp4");
    for (const auto& frame : frames) {
      Require(encoder.AddFrame(frame, &error), "failed to encode H.264 fixture: " + error);
    }
    Require(encoder.Finish(bytes, &error), "failed to finish H.264 fixture: " + error);
    Require(!bytes->empty(), "H.264 fixture is empty");
  };
  const auto decoded_frame_count = [](const std::vector<uint8_t>& bytes) {
    std::string error;
    lmflow::ffmpeg::VideoDecoder decoder;
    Require(decoder.OpenMemory(bytes, &error, AV_CODEC_ID_H265),
            "failed to open reused H.265 output: " + error);
    int count = 0;
    for (;;) {
      lmflow::ffmpeg::VideoFrame frame;
      bool eof = false;
      Require(decoder.NextFrame(&frame, &eof, &error),
              "failed to decode reused H.265 output: " + error);
      if (eof) return count;
      ++count;
    }
  };

  const fs::path input = dir.path() / "reused-video-h264.mp4";
  const fs::path output = dir.path() / "reused-video-h265.mp4";
  const std::vector<lmflow::ffmpeg::VideoFrame> all_frames = MakeVideoFrames();
  const std::vector<lmflow::ffmpeg::VideoFrame> second_frames(
      all_frames.begin(), all_frames.begin() + 2);
  std::vector<uint8_t> h264;
  encode_h264(all_frames, &h264);
  WriteFile(input, h264);

  lmflow::Graph graph =
      lmflow::Graph::from_yaml(VideoGraph(input, "h264", "h265", output).c_str());
  Require(graph.start().ok(), "first video graph run failed to start");
  Require(graph.finish().ok(), "first video graph run failed to finish");
  Require(decoded_frame_count(ReadFile(output)) == 6,
          "first video graph run changed the frame count");

  encode_h264(second_frames, &h264);
  WriteFile(input, h264);
  Require(graph.reset().ok(), "video graph reset failed");
  Require(graph.start().ok(), "second video graph run failed to start");
  Require(graph.finish().ok(), "second video graph run failed to finish");
  Require(decoded_frame_count(ReadFile(output)) == 2,
          "second video graph run retained prior-session encoder/decoder state");

  std::printf("ffmpeg_graph_test: video graph reset reuse passed\n");
}

void TestMediaMux(const TempDir& dir) {
  if (!HasEncoder("libx264")) {
    std::printf("ffmpeg_graph_test: skip MediaMux; libx264 is unavailable\n");
    return;
  }

  std::vector<uint8_t> h264;
  std::string error;
  lmflow::ffmpeg::VideoEncoder video_encoder(AV_CODEC_ID_H264, "mp4");
  for (const auto& frame : MakeVideoFrames()) {
    Require(video_encoder.AddFrame(frame, &error),
            "failed to encode MediaMux video fixture: " + error);
  }
  Require(video_encoder.Finish(&h264, &error),
          "failed to finish MediaMux video fixture: " + error);

  lmflow::ffmpeg::AudioFrame audio;
  audio.sample_rate = 44100;
  audio.channels = 1;
  audio.samples.resize(44100);
  for (size_t i = 0; i < audio.samples.size(); ++i) {
    const double phase = 2.0 * 3.14159265358979323846 * 440.0 * i / 44100.0;
    audio.samples[i] = static_cast<float>(0.25 * std::sin(phase));
  }
  std::vector<uint8_t> mp3;
  lmflow::ffmpeg::AudioEncoder audio_encoder(AV_CODEC_ID_MP3, "mp3");
  Require(audio_encoder.AddFrame(audio, &error),
          "failed to encode MediaMux audio fixture: " + error);
  Require(audio_encoder.Finish(&mp3, &error),
          "failed to finish MediaMux audio fixture: " + error);
  Require(LooksLikeMp3(mp3), "MediaMux audio fixture is not MP3");

  const fs::path video_input = dir.path() / "mux-input-h264.mp4";
  const fs::path audio_input = dir.path() / "mux-input.mp3";
  const fs::path output_path = dir.path() / "mux-output.mp4";
  WriteFile(video_input, h264);
  WriteFile(audio_input, mp3);

  const std::string yaml = std::string(R"(
    nodes:
      - name: video_read
        kernel: VideoFileRead
        output_ports: [video_bytes]
        options: { path: )") + YamlQuote(video_input.string()) + R"( }
      - name: audio_read
        kernel: AudioFileRead
        output_ports: [audio_bytes]
        options: { path: )" + YamlQuote(audio_input.string()) + R"( }
      - name: mux
        kernel: MediaMux
        input_ports: [video_bytes, audio_bytes]
        output_ports: [muxed]
        options: { format: mp4 }
      - name: write
        kernel: VideoFileWrite
        input_ports: [muxed]
        options: { path: )" + YamlQuote(output_path.string()) + R"( }
  )";
  RunGraph(yaml, "MediaMux graph");
  const std::vector<uint8_t> muxed = ReadFile(output_path);
  Require(!muxed.empty(), "MediaMux produced no bytes");

  lmflow::ffmpeg::VideoDecoder video_decoder;
  Require(video_decoder.OpenMemory(muxed, &error, AV_CODEC_ID_H264),
          "failed to open muxed video stream: " + error);
  int video_frames = 0;
  for (;;) {
    lmflow::ffmpeg::VideoFrame frame;
    bool eof = false;
    Require(video_decoder.NextFrame(&frame, &eof, &error),
            "failed to decode muxed video stream: " + error);
    if (eof) break;
    ++video_frames;
  }
  Require(video_frames == static_cast<int>(MakeVideoFrames().size()),
          "MediaMux changed the video frame count: got " +
              std::to_string(video_frames));

  lmflow::ffmpeg::AudioDecoder audio_decoder;
  Require(audio_decoder.OpenMemory(muxed, 0, 0, &error, AV_CODEC_ID_MP3),
          "failed to open muxed audio stream: " + error);
  int audio_frames = 0;
  for (;;) {
    lmflow::ffmpeg::AudioFrame frame;
    bool eof = false;
    Require(audio_decoder.NextFrame(&frame, &eof, &error),
            "failed to decode muxed audio stream: " + error);
    if (eof) break;
    ++audio_frames;
  }
  Require(audio_frames > 0, "MediaMux output has no decodable audio frames");

  const std::string invalid_format = std::string(R"(
    nodes:
      - name: video_read
        kernel: VideoFileRead
        output_ports: [video_bytes]
        options: { path: )") + YamlQuote(video_input.string()) + R"( }
      - name: audio_read
        kernel: AudioFileRead
        output_ports: [audio_bytes]
        options: { path: )" + YamlQuote(audio_input.string()) + R"( }
      - name: mux
        kernel: MediaMux
        input_ports: [video_bytes, audio_bytes]
        output_ports: [muxed]
        options: { format: mkv }
  )";
  ExpectGraphFailure(invalid_format, "format must be mp4", "invalid MediaMux format");

  std::printf("ffmpeg_graph_test: MediaMux audio/video graph passed\n");
}

void TestMediaMuxGraphResetReuse(const TempDir& dir) {
  if (!HasEncoder("libx264")) {
    std::printf("ffmpeg_graph_test: skip MediaMux reset reuse; libx264 is unavailable\n");
    return;
  }

  const auto encode_video = [](const std::vector<lmflow::ffmpeg::VideoFrame>& frames,
                               std::vector<uint8_t>* bytes) {
    std::string error;
    lmflow::ffmpeg::VideoEncoder encoder(AV_CODEC_ID_H264, "mp4");
    for (const auto& frame : frames) {
      Require(encoder.AddFrame(frame, &error),
              "failed to encode reused MediaMux video fixture: " + error);
    }
    Require(encoder.Finish(bytes, &error),
            "failed to finish reused MediaMux video fixture: " + error);
  };
  const auto encode_audio = [](size_t sample_count, float frequency,
                               std::vector<uint8_t>* bytes) {
    lmflow::ffmpeg::AudioFrame frame;
    frame.sample_rate = 44100;
    frame.channels = 1;
    frame.samples.resize(sample_count);
    for (size_t i = 0; i < sample_count; ++i) {
      const double phase = 2.0 * 3.14159265358979323846 * frequency * i / 44100.0;
      frame.samples[i] = static_cast<float>(0.25 * std::sin(phase));
    }
    std::string error;
    lmflow::ffmpeg::AudioEncoder encoder(AV_CODEC_ID_MP3, "mp3");
    Require(encoder.AddFrame(frame, &error),
            "failed to encode reused MediaMux audio fixture: " + error);
    Require(encoder.Finish(bytes, &error),
            "failed to finish reused MediaMux audio fixture: " + error);
    Require(LooksLikeMp3(*bytes), "reused MediaMux audio fixture is not MP3");
  };
  const auto inspect = [](const std::vector<uint8_t>& bytes, int* video_frames,
                          int64_t* audio_samples) {
    std::string error;
    lmflow::ffmpeg::VideoDecoder video_decoder;
    Require(video_decoder.OpenMemory(bytes, &error, AV_CODEC_ID_H264),
            "failed to open reused MediaMux video output: " + error);
    *video_frames = 0;
    for (;;) {
      lmflow::ffmpeg::VideoFrame frame;
      bool eof = false;
      Require(video_decoder.NextFrame(&frame, &eof, &error),
              "failed to decode reused MediaMux video output: " + error);
      if (eof) break;
      ++*video_frames;
    }

    lmflow::ffmpeg::AudioDecoder audio_decoder;
    Require(audio_decoder.OpenMemory(bytes, 0, 0, &error, AV_CODEC_ID_MP3),
            "failed to open reused MediaMux audio output: " + error);
    *audio_samples = 0;
    for (;;) {
      lmflow::ffmpeg::AudioFrame frame;
      bool eof = false;
      Require(audio_decoder.NextFrame(&frame, &eof, &error),
              "failed to decode reused MediaMux audio output: " + error);
      if (eof) break;
      Require(frame.channels > 0, "reused MediaMux audio has no channels");
      *audio_samples += static_cast<int64_t>(frame.samples.size() / frame.channels);
    }
    Require(*video_frames > 0 && *audio_samples > 0,
            "reused MediaMux output is missing audio or video");
  };
  const auto make_yaml = [](const fs::path& video_input,
                            const fs::path& audio_input, const fs::path& output) {
    return std::string(R"(
      nodes:
        - name: video_read
          kernel: VideoFileRead
          output_ports: [video_bytes]
          options: { path: )") + YamlQuote(video_input.string()) + R"( }
        - name: audio_read
          kernel: AudioFileRead
          output_ports: [audio_bytes]
          options: { path: )" + YamlQuote(audio_input.string()) + R"( }
        - name: mux
          kernel: MediaMux
          input_ports: [video_bytes, audio_bytes]
          output_ports: [muxed]
          options: { format: mp4 }
        - name: write
          kernel: VideoFileWrite
          input_ports: [muxed]
          options: { path: )" + YamlQuote(output.string()) + R"( }
    )";
  };

  const fs::path video_input = dir.path() / "reused-mux-input-h264.mp4";
  const fs::path audio_input = dir.path() / "reused-mux-input.mp3";
  const fs::path output = dir.path() / "reused-mux-output.mp4";
  const fs::path baseline_output = dir.path() / "reused-mux-baseline.mp4";
  const std::vector<lmflow::ffmpeg::VideoFrame> all_frames = MakeVideoFrames();
  const std::vector<lmflow::ffmpeg::VideoFrame> second_frames(
      all_frames.begin(), all_frames.begin() + 2);
  std::vector<uint8_t> video_bytes;
  std::vector<uint8_t> audio_bytes;
  encode_video(all_frames, &video_bytes);
  encode_audio(44100, 440.0f, &audio_bytes);
  WriteFile(video_input, video_bytes);
  WriteFile(audio_input, audio_bytes);

  lmflow::Graph graph = lmflow::Graph::from_yaml(
      make_yaml(video_input, audio_input, output).c_str());
  Require(graph.start().ok(), "first MediaMux reset-reuse run failed to start");
  Require(graph.finish().ok(), "first MediaMux reset-reuse run failed to finish");
  int video_frames = 0;
  int64_t audio_samples = 0;
  inspect(ReadFile(output), &video_frames, &audio_samples);
  Require(video_frames == 6, "first MediaMux reset-reuse run changed video frames");

  encode_video(second_frames, &video_bytes);
  encode_audio(22050, 880.0f, &audio_bytes);
  WriteFile(video_input, video_bytes);
  WriteFile(audio_input, audio_bytes);

  lmflow::Graph baseline = lmflow::Graph::from_yaml(
      make_yaml(video_input, audio_input, baseline_output).c_str());
  Require(baseline.start().ok(), "fresh MediaMux baseline failed to start");
  Require(baseline.finish().ok(), "fresh MediaMux baseline failed to finish");
  int baseline_video_frames = 0;
  int64_t baseline_audio_samples = 0;
  inspect(ReadFile(baseline_output), &baseline_video_frames, &baseline_audio_samples);
  Require(baseline_video_frames == 2,
          "fresh MediaMux baseline changed the second-session video frame count");

  Require(graph.reset().ok(), "MediaMux graph reset failed");
  Require(graph.start().ok(), "second MediaMux reset-reuse run failed to start");
  Require(graph.finish().ok(), "second MediaMux reset-reuse run failed to finish");
  inspect(ReadFile(output), &video_frames, &audio_samples);
  Require(video_frames == baseline_video_frames &&
              audio_samples == baseline_audio_samples,
          "second MediaMux run retained prior-session video or audio bytes");

  std::printf("ffmpeg_graph_test: MediaMux graph reset reuse passed\n");
}

void TestCaptureGraphResetReuse() {
  if (av_find_input_format("lavfi") == nullptr) {
    std::printf("ffmpeg_graph_test: skip capture reset reuse; lavfi is unavailable\n");
    return;
  }

  {
    lmflow::Graph graph = lmflow::Graph::from_yaml(R"(
      nodes:
        - name: capture
          kernel: VideoCapture
          output_ports: [frame]
          options:
            input_format: lavfi
            path: "testsrc=size=32x24:rate=6"
            max_frames: 2
      input_ports: []
      output_ports: [frame]
    )");
    lmflow::Poller poller = graph.add_poller("frame");
    for (int run = 0; run < 2; ++run) {
      Require(graph.start().ok(),
              std::string("VideoCapture run ") + std::to_string(run) +
                  " failed to start: " + graph.last_error());
      Require(poller.next_timeout(5000).has_value(),
              "VideoCapture reset run did not emit its first frame");
      Require(poller.next_timeout(5000).has_value(),
              "VideoCapture reset run did not emit its second frame");
      Require(graph.finish().ok(),
              std::string("VideoCapture run ") + std::to_string(run) +
                  " failed to finish: " + graph.last_error());
      Require(!poller.next_timeout(0).has_value(),
              "VideoCapture reset run emitted more than max_frames");
      if (run == 0) {
        Require(graph.reset().ok(), "VideoCapture graph reset failed");
      }
    }
  }

  {
    lmflow::Graph graph = lmflow::Graph::from_yaml(R"(
      nodes:
        - name: capture
          kernel: AudioCapture
          output_ports: [pcm]
          options:
            input_format: lavfi
            path: "sine=frequency=440:sample_rate=8000"
            max_frames: 800
      input_ports: []
      output_ports: [pcm]
    )");
    lmflow::Poller poller = graph.add_poller("pcm");
    for (int run = 0; run < 2; ++run) {
      Require(graph.start().ok(),
              std::string("AudioCapture run ") + std::to_string(run) +
                  " failed to start: " + graph.last_error());
      Require(poller.next_timeout(5000).has_value(),
              "AudioCapture reset run did not emit any samples");
      Require(graph.finish().ok(),
              std::string("AudioCapture run ") + std::to_string(run) +
                  " failed to finish: " + graph.last_error());
      Require(!poller.next_timeout(0).has_value(),
              "AudioCapture reset run emitted more than max_frames");
      if (run == 0) {
        Require(graph.reset().ok(), "AudioCapture graph reset failed");
      }
    }
  }

  std::printf("ffmpeg_graph_test: capture graph reset reuse passed\n");
}

void TestDecoderReopenMemoryIsSafe(const TempDir& dir) {
  const fs::path wav_path = dir.path() / "reopen.wav";
  const std::vector<int16_t> pcm(400, 1000);
  WriteWav(wav_path, 8000, 1, pcm);
  const std::vector<uint8_t> wav_bytes = ReadFile(wav_path);
  const std::vector<uint8_t> invalid_bytes = {0x00, 0x01, 0x02, 0x03};

  std::string error;
  lmflow::ffmpeg::AudioDecoder audio_decoder;
  Require(audio_decoder.OpenMemory(wav_bytes, 0, 0, &error),
          "first AudioDecoder::OpenMemory failed: " + error);
  // Re-opening must close format_ before replacing memory_ (no UAF on format_->pb).
  Require(audio_decoder.OpenMemory(wav_bytes, 0, 0, &error),
          "second AudioDecoder::OpenMemory failed: " + error);
  Require(!audio_decoder.OpenMemory(invalid_bytes, 0, 0, &error),
          "corrupt AudioDecoder::OpenMemory should fail cleanly");
  audio_decoder.Close();

  if (HasEncoder("libx264")) {
    std::vector<uint8_t> h264;
    lmflow::ffmpeg::VideoEncoder encoder(AV_CODEC_ID_H264, "mp4");
    for (const auto& frame : MakeVideoFrames()) {
      Require(encoder.AddFrame(frame, &error), "encode reopen fixture failed: " + error);
    }
    Require(encoder.Finish(&h264, &error), "finish reopen fixture failed: " + error);
    lmflow::ffmpeg::VideoDecoder video_decoder;
    Require(video_decoder.OpenMemory(h264, &error, AV_CODEC_ID_H264),
            "first VideoDecoder::OpenMemory failed: " + error);
    Require(video_decoder.OpenMemory(h264, &error, AV_CODEC_ID_H264),
            "second VideoDecoder::OpenMemory failed: " + error);
    Require(!video_decoder.OpenMemory(invalid_bytes, &error, AV_CODEC_ID_H264),
            "corrupt VideoDecoder::OpenMemory should fail cleanly");
    video_decoder.Close();
  }
  std::printf("ffmpeg_graph_test: decoder reopen safety passed\n");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 3 && std::strcmp(argv[1], "--fixture-wav") == 0) {
      constexpr int kSampleRate = 44100;
      constexpr int kFrames = 44100;
      std::vector<int16_t> pcm(static_cast<size_t>(kFrames));
      for (int i = 0; i < kFrames; ++i) {
        const double phase = 2.0 * 3.14159265358979323846 * 440.0 * i / kSampleRate;
        pcm[static_cast<size_t>(i)] = static_cast<int16_t>(12000.0 * std::sin(phase));
      }
      fs::create_directories(fs::path(argv[2]).parent_path());
      WriteWav(argv[2], kSampleRate, 1, pcm);
      return 0;
    }
    if (argc == 3 && std::strcmp(argv[1], "--fixture-h264") == 0) {
      if (!HasEncoder("libx264")) return 0;
      std::vector<uint8_t> h264;
      std::string error;
      lmflow::ffmpeg::VideoEncoder encoder(AV_CODEC_ID_H264, "mp4");
      for (const auto& frame : MakeVideoFrames()) {
        Require(encoder.AddFrame(frame, &error),
                "failed to encode H.264 fixture: " + error);
      }
      Require(encoder.Finish(&h264, &error),
              "failed to finish H.264 fixture: " + error);
      fs::create_directories(fs::path(argv[2]).parent_path());
      WriteFile(argv[2], h264);
      return 0;
    }
    TestAvioSeekBounds();
    TestMemoryOutputFlushError();
    const TempDir dir;
    TestAudioRoundTrip(dir);
    TestAudioGraphResetReuse(dir);
    TestAudioSourcePrimingAndDrainStates();
    TestAudioS64SaturationAndZeroLengthWrites();
    TestAudioDecoderResamplerTransitions();
    TestAudioDecoderTimestampOverflow();
    TestAudioDecoderTimestampDiscontinuity();
    TestAudioDecoderResampledTimestamps(dir);
    TestAudioEncoderPacketTimestamps();
    TestVideoTimestampHelpers();
    TestVideoEncoderRejectsInvalidTimestamps();
    TestVideoTimestampPreservation(dir);
    TestVideoRoundTrip(dir);
    TestVideoGraphResetReuse(dir);
    TestMediaMux(dir);
    TestMediaMuxGraphResetReuse(dir);
    TestCaptureGraphResetReuse();
    TestDecoderReopenMemoryIsSafe(dir);
    {
      if (HasEncoder("libx264")) {
        const std::vector<lmflow::ffmpeg::VideoFrame> frames = MakeVideoFrames();
        std::vector<uint8_t> h264;
        std::string err;
        lmflow::ffmpeg::VideoEncoder encoder(AV_CODEC_ID_H264, "mp4");
        for (const auto& frame : frames) {
          Require(encoder.AddFrame(frame, &err),
                  "failed to encode VideoDecodeHw fixture: " + err);
        }
        Require(encoder.Finish(&h264, &err),
                "failed to finish VideoDecodeHw fixture: " + err);
        const fs::path mp4_path = dir.path() / "hw-decode-fixture.mp4";
        WriteFile(mp4_path, h264);

        const std::string yaml = std::string(R"(
          output_ports: [rgb]
          nodes:
            - name: decode_hw
              kernel: VideoDecodeHw
              output_ports: [gpu_frame]
              options:
                path: )") + YamlQuote(mp4_path.string()) + R"(
                hwaccel: auto
                fallback_to_software: true
            - name: to_host
              kernel: GpuBufferToHost
              input_ports: [gpu_frame]
              output_ports: [rgb]
        )";
        lmflow::Graph graph = lmflow::Graph::from_yaml(yaml.c_str());
        lmflow::Poller poller = graph.add_poller("rgb");
        for (int run = 0; run < 2; ++run) {
          Require(graph.start().ok(),
                  std::string("VideoDecodeHw run start failed: ") + graph.last_error());
          int count = 0;
          int64_t prev_ts = -1;
          while (auto pkt = poller.next_timeout(5000)) {
            LMFlowBuffer buf{};
            Require(pkt->AsBuffer(&buf) && buf.ndim == 3 &&
                        buf.shape[0] == 24 && buf.shape[1] == 32 &&
                        buf.shape[2] == 3 && buf.dtype == LMFLOW_DTYPE_U8,
                    "VideoDecodeHw frame has unexpected buffer shape/dtype");
            Require(pkt->Timestamp() > prev_ts,
                    "VideoDecodeHw timestamps must be strictly increasing");
            prev_ts = pkt->Timestamp();
            ++count;
          }
          Require(graph.finish().ok(),
                  std::string("VideoDecodeHw run finish failed: ") + graph.last_error());
          Require(count == static_cast<int>(frames.size()),
                  "VideoDecodeHw frame count mismatch: got " +
                      std::to_string(count));
          if (run == 0) {
            Require(graph.reset().ok(), "VideoDecodeHw graph reset failed");
          }
        }
        std::printf("ffmpeg_graph_test: VideoDecodeHw + GpuBufferToHost + reset reuse passed\n");
      }
    }
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "ffmpeg_graph_test: %s\n", error.what());
    return 1;
  }
}
