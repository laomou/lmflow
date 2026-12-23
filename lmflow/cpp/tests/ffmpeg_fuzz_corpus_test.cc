// Deterministic malformed-media fuzz corpus for FFmpeg audio/video decoders
// and graph pipelines (Issue #534). Exercises truncated containers, hostile
// headers, bit-flipped payloads, and on_error: skip recovery under ASan/UBSan.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "ffmpeg/audio_ffmpeg.hpp"
#include "ffmpeg/video_ffmpeg.hpp"
#include "lmflow/flow.hpp"

namespace {
namespace fs = std::filesystem;

void Require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

class TempDir {
 public:
  TempDir() {
    std::random_device rd;
    path_ = fs::temp_directory_path() /
            ("lmflow-ffmpeg-fuzz-" + std::to_string(rd()) + "-" +
             std::to_string(std::mt19937_64(rd())()));
    fs::create_directories(path_);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path_, ec);
  }
  const fs::path& path() const { return path_; }

 private:
  fs::path path_;
};

std::string YamlQuote(const std::string& value) {
  std::string out = "\"";
  for (char c : value) {
    if (c == '\\' || c == '"') out.push_back('\\');
    out.push_back(c);
  }
  out.push_back('"');
  return out;
}

void WriteFile(const fs::path& path, const std::vector<uint8_t>& bytes) {
  std::ofstream out(path, std::ios::binary);
  Require(out.good(), "failed to open fuzz fixture: " + path.string());
  if (!bytes.empty()) {
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
  }
  Require(out.good(), "failed to write fuzz fixture: " + path.string());
}

void AppendLe16(std::vector<uint8_t>* out, uint16_t v) {
  out->push_back(static_cast<uint8_t>(v));
  out->push_back(static_cast<uint8_t>(v >> 8));
}

void AppendLe32(std::vector<uint8_t>* out, uint32_t v) {
  out->push_back(static_cast<uint8_t>(v));
  out->push_back(static_cast<uint8_t>(v >> 8));
  out->push_back(static_cast<uint8_t>(v >> 16));
  out->push_back(static_cast<uint8_t>(v >> 24));
}

void AppendBe32(std::vector<uint8_t>* out, uint32_t v) {
  out->push_back(static_cast<uint8_t>(v >> 24));
  out->push_back(static_cast<uint8_t>(v >> 16));
  out->push_back(static_cast<uint8_t>(v >> 8));
  out->push_back(static_cast<uint8_t>(v));
}

void AppendTag(std::vector<uint8_t>* out, const char* tag) {
  out->insert(out->end(), tag, tag + 4);
}

std::vector<uint8_t> BuildValidWavBytes(int sample_rate = 8000,
                                        int channels = 1,
                                        int frames = 1600) {
  const uint32_t data_size =
      static_cast<uint32_t>(frames * channels * sizeof(int16_t));
  const uint16_t block_align = static_cast<uint16_t>(channels * sizeof(int16_t));
  std::vector<uint8_t> bytes;
  AppendTag(&bytes, "RIFF");
  AppendLe32(&bytes, 36 + data_size);
  AppendTag(&bytes, "WAVE");
  AppendTag(&bytes, "fmt ");
  AppendLe32(&bytes, 16);
  AppendLe16(&bytes, 1);
  AppendLe16(&bytes, static_cast<uint16_t>(channels));
  AppendLe32(&bytes, static_cast<uint32_t>(sample_rate));
  AppendLe32(&bytes, static_cast<uint32_t>(sample_rate) * block_align);
  AppendLe16(&bytes, block_align);
  AppendLe16(&bytes, 16);
  AppendTag(&bytes, "data");
  AppendLe32(&bytes, data_size);
  for (int i = 0; i < frames * channels; ++i) {
    const double phase = 2.0 * 3.14159265358979323846 * 440.0 * i / sample_rate;
    AppendLe16(&bytes, static_cast<uint16_t>(
                           static_cast<int16_t>(10000.0 * std::sin(phase))));
  }
  return bytes;
}

std::vector<uint8_t> BuildValidVideoBytes() {
  constexpr int kWidth = 32;
  constexpr int kHeight = 24;
  lmflow::ffmpeg::VideoEncoder encoder(AV_CODEC_ID_MJPEG, "mp4");
  std::string error;
  for (int i = 0; i < 4; ++i) {
    lmflow::ffmpeg::VideoFrame frame;
    frame.width = kWidth;
    frame.height = kHeight;
    frame.fps_num = 10;
    frame.fps_den = 1;
    frame.timestamp_us = static_cast<int64_t>(i) * 100000;
    frame.rgb.assign(static_cast<size_t>(kWidth * kHeight * 3),
                     static_cast<uint8_t>(40 + i * 40));
    if (!encoder.AddFrame(frame, &error)) {
      return {};
    }
  }
  std::vector<uint8_t> out;
  if (!encoder.Finish(&out, &error)) {
    return {};
  }
  return out;
}

void DrainAudioMemorySafe(const std::vector<uint8_t>& bytes,
                          AVCodecID codec = AV_CODEC_ID_NONE,
                          const char* format = nullptr) {
  lmflow::ffmpeg::AudioDecoder decoder;
  std::string error;
  if (!decoder.OpenMemory(bytes, 0, 0, &error, codec, format)) {
    return;
  }
  for (int guard = 0; guard < 128; ++guard) {
    lmflow::ffmpeg::AudioFrame frame;
    bool eof = false;
    if (!decoder.NextFrame(&frame, &eof, &error) || eof) {
      break;
    }
  }
}

void DrainVideoMemorySafe(const std::vector<uint8_t>& bytes,
                          AVCodecID codec = AV_CODEC_ID_NONE) {
  lmflow::ffmpeg::VideoDecoder decoder;
  std::string error;
  if (!decoder.OpenMemory(bytes, &error, codec)) {
    return;
  }
  for (int guard = 0; guard < 64; ++guard) {
    lmflow::ffmpeg::VideoFrame frame;
    bool eof = false;
    if (!decoder.NextFrame(&frame, &eof, &error) || eof) {
      break;
    }
  }
}

std::vector<std::vector<uint8_t>> BuildMalformedContainerCorpus(
    const std::vector<uint8_t>& valid_wav,
    const std::vector<uint8_t>& valid_video) {
  std::vector<std::vector<uint8_t>> corpus;

  // 1) Empty, tiny, ASCII junk, and all-0xFF blobs.
  corpus.push_back({});
  corpus.push_back({0x00});
  corpus.push_back({0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF});
  {
    const char* text = "not a media file at all - lmflow issue 534 fuzz corpus";
    corpus.emplace_back(text, text + std::strlen(text));
  }

  // 2) Truncated WAV at header and payload boundaries.
  const size_t wav_cuts[] = {1, 4, 8, 12, 16, 20, 24, 32, 36, 40, 43, 44, 45, 64, 128};
  for (size_t cut : wav_cuts) {
    if (cut < valid_wav.size()) {
      corpus.emplace_back(valid_wav.begin(), valid_wav.begin() + static_cast<std::ptrdiff_t>(cut));
    }
  }

  // 3) Hostile WAV headers: absurd chunk sizes, 0 channels, 0 Hz, 255 channels, 0 block_align.
  {
    std::vector<uint8_t> huge_riff = valid_wav;
    huge_riff[4] = 0xFF; huge_riff[5] = 0xFF; huge_riff[6] = 0xFF; huge_riff[7] = 0xFF;
    huge_riff[40] = 0xFF; huge_riff[41] = 0xFF; huge_riff[42] = 0xFF; huge_riff[43] = 0xFF;
    corpus.push_back(std::move(huge_riff));
  }
  {
    std::vector<uint8_t> zero_ch = valid_wav;
    zero_ch[22] = 0; zero_ch[23] = 0;  // channels = 0
    zero_ch[32] = 0; zero_ch[33] = 0;  // block_align = 0
    corpus.push_back(std::move(zero_ch));
  }
  {
    std::vector<uint8_t> bad_rate = valid_wav;
    bad_rate[24] = 0; bad_rate[25] = 0; bad_rate[26] = 0; bad_rate[27] = 0;  // sample_rate = 0
    bad_rate[34] = 0xFF; bad_rate[35] = 0xFF;  // bits_per_sample = 65535
    corpus.push_back(std::move(bad_rate));
  }
  {
    std::vector<uint8_t> bad_codec = valid_wav;
    bad_codec[20] = 0xFE; bad_codec[21] = 0xFF;  // WAVE_FORMAT_EXTENSIBLE without ext header
    corpus.push_back(std::move(bad_codec));
  }

  // 4) Hostile ISO BMFF / MP4 boxes: huge sizes, size=0, size=1 with 64-bit overflow.
  {
    std::vector<uint8_t> mp4_overflow;
    AppendBe32(&mp4_overflow, 1);
    AppendTag(&mp4_overflow, "ftyp");
    AppendBe32(&mp4_overflow, 0xFFFFFFFFU);
    AppendBe32(&mp4_overflow, 0xFFFFFFFFU);
    AppendTag(&mp4_overflow, "isom");
    corpus.push_back(std::move(mp4_overflow));
  }
  {
    std::vector<uint8_t> mp4_zero_moov;
    AppendBe32(&mp4_zero_moov, 20);
    AppendTag(&mp4_zero_moov, "ftyp");
    AppendTag(&mp4_zero_moov, "isom");
    AppendBe32(&mp4_zero_moov, 0);
    AppendTag(&mp4_zero_moov, "isom");
    AppendBe32(&mp4_zero_moov, 0);
    AppendTag(&mp4_zero_moov, "moov");
    AppendBe32(&mp4_zero_moov, 0x7FFFFFFFU);
    AppendTag(&mp4_zero_moov, "trak");
    corpus.push_back(std::move(mp4_zero_moov));
  }

  // 5) Truncated valid MP4/MJPEG container.
  if (!valid_video.empty()) {
    const size_t vid_cuts[] = {1, 8, 16, 32, 64, 128, valid_video.size() / 4, valid_video.size() / 2, valid_video.size() - 1};
    for (size_t cut : vid_cuts) {
      if (cut < valid_video.size()) {
        corpus.emplace_back(valid_video.begin(), valid_video.begin() + static_cast<std::ptrdiff_t>(cut));
      }
    }
  }

  // 6) Deterministic PRNG bit-flipped mutations of valid WAV and MP4 payloads.
  std::mt19937_64 rng(0x53405340ULL);
  for (int i = 0; i < 48; ++i) {
    std::vector<uint8_t> mutated = (i % 2 == 0 || valid_video.empty()) ? valid_wav : valid_video;
    const size_t flips = 1 + static_cast<size_t>(rng() % 12);
    for (size_t f = 0; f < flips && !mutated.empty(); ++f) {
      const size_t pos = static_cast<size_t>(rng() % mutated.size());
      mutated[pos] ^= static_cast<uint8_t>(1U << (rng() % 8));
    }
    if ((i % 5) == 0 && mutated.size() > 16) {
      mutated.resize(static_cast<size_t>(rng() % mutated.size()));
    }
    corpus.push_back(std::move(mutated));
  }

  // 7) Deterministic random byte blobs (64B..4KB).
  for (int i = 0; i < 16; ++i) {
    const size_t len = 64 + static_cast<size_t>(rng() % 4032);
    std::vector<uint8_t> noise(len);
    for (uint8_t& b : noise) b = static_cast<uint8_t>(rng() & 0xFFU);
    corpus.push_back(std::move(noise));
  }

  return corpus;
}

void TestMemoryDecoderFuzzCorpus(const std::vector<std::vector<uint8_t>>& corpus) {
  for (const auto& blob : corpus) {
    DrainAudioMemorySafe(blob, AV_CODEC_ID_NONE, nullptr);
    DrainAudioMemorySafe(blob, AV_CODEC_ID_NONE, "wav");
    DrainAudioMemorySafe(blob, AV_CODEC_ID_MP3, nullptr);
    DrainVideoMemorySafe(blob, AV_CODEC_ID_NONE);
    DrainVideoMemorySafe(blob, AV_CODEC_ID_H264);
  }
  std::printf("ffmpeg_fuzz_corpus_test: direct memory decoder corpus passed (%zu inputs)\n",
              corpus.size());
}

void TestGraphFileReadAndOnErrorSkipRecovery(const TempDir& dir,
                                             const std::vector<uint8_t>& valid_wav,
                                             const std::vector<std::vector<uint8_t>>& corpus) {
  // Run AudioFileRead -> AudioDecode and VideoFileRead -> VideoDecode on hostile
  // files on disk; every malformed file must fail cleanly without crashing.
  const size_t file_cases = std::min<size_t>(corpus.size(), 16);
  for (size_t i = 0; i < file_cases; ++i) {
    const fs::path bad_audio = dir.path() / ("bad_" + std::to_string(i) + ".wav");
    WriteFile(bad_audio, corpus[i]);
    const std::string audio_yaml =
        "nodes:\n"
        "  - name: read\n"
        "    kernel: AudioFileRead\n"
        "    output_ports: [data]\n"
        "    options: { path: " + YamlQuote(bad_audio.string()) + " }\n"
        "  - name: decode\n"
        "    kernel: AudioDecode\n"
        "    input_ports: [data]\n"
        "    output_ports: [pcm]\n"
        "    options: { format: wav }\n";
    lmflow::Graph ag = lmflow::Graph::from_yaml(audio_yaml.c_str());
    if (ag.start().ok()) {
      (void)ag.finish();
    }

    const fs::path bad_video = dir.path() / ("bad_" + std::to_string(i) + ".mp4");
    WriteFile(bad_video, corpus[i]);
    const std::string video_yaml =
        "nodes:\n"
        "  - name: read\n"
        "    kernel: VideoFileRead\n"
        "    output_ports: [data]\n"
        "    options: { path: " + YamlQuote(bad_video.string()) + " }\n"
        "  - name: decode\n"
        "    kernel: VideoDecode\n"
        "    input_ports: [data]\n"
        "    output_ports: [rgb]\n"
        "    options: { format: mp4 }\n";
    lmflow::Graph vg = lmflow::Graph::from_yaml(video_yaml.c_str());
    if (vg.start().ok()) {
      (void)vg.finish();
    }
  }

  // Feed corrupted byte packets interleaved with valid WAV packets into an
  // AudioDecode node configured with on_error: skip and verify valid packets
  // still decode cleanly after malformed packets.
  const char* skip_yaml =
      "nodes:\n"
      "  - name: decode\n"
      "    kernel: AudioDecode\n"
      "    input_ports: [data]\n"
      "    output_ports: [pcm]\n"
      "    on_error: skip\n"
      "    options: { format: wav }\n"
      "input_ports: [data]\n"
      "output_ports: [pcm]\n";
  lmflow::Graph g = lmflow::Graph::from_yaml(skip_yaml);
  Require(g.valid(), std::string("failed to build on_error: skip AudioDecode graph: ") + g.last_error());
  lmflow::Poller poller = g.add_poller("pcm");
  lmflow::Input input = g.input("data");
  Require(g.start().ok(), std::string("failed to start on_error: skip graph: ") + g.last_error());

  const auto send_bytes = [&](const std::vector<uint8_t>& bytes, int64_t ts) {
    lmflow::Packet pkt = lmflow::Packet::FromBytes(
        bytes.empty() ? "" : reinterpret_cast<const char*>(bytes.data()),
        bytes.size());
    pkt.At(ts);
    Require(input.send(std::move(pkt)).ok(), std::string("input.send failed: ") + g.last_error());
  };

  // Bad, bad, valid, bad, valid (1s spacing > 100ms WAV duration).
  send_bytes({}, 1000000);
  send_bytes(corpus[2], 2000000);
  send_bytes(valid_wav, 3000000);
  send_bytes(corpus[3], 4000000);
  send_bytes(valid_wav, 5000000);
  g.close_all_inputs();

  int decoded_packets = 0;
  while (auto pkt = poller.next()) {
    LMFlowBuffer buf{};
    Require(pkt->AsBuffer(&buf) && buf.data != nullptr && buf.shape[0] > 0,
            "recovered AudioDecode packet had invalid PCM buffer");
    ++decoded_packets;
  }
  Require(g.finish().ok(), std::string("on_error: skip graph failed: ") + g.last_error());
  Require(decoded_packets >= 2,
          "AudioDecode on_error: skip did not recover valid WAV packets (got " +
              std::to_string(decoded_packets) + ")");
  std::printf("ffmpeg_fuzz_corpus_test: graph file + on_error:skip recovery passed (%d recovered packets)\n",
              decoded_packets);
}

}  // namespace

int main() {
  av_log_set_level(AV_LOG_QUIET);
  try {
    const TempDir dir;
    const std::vector<uint8_t> valid_wav = BuildValidWavBytes();
    const std::vector<uint8_t> valid_video = BuildValidVideoBytes();
    const auto corpus = BuildMalformedContainerCorpus(valid_wav, valid_video);
    TestMemoryDecoderFuzzCorpus(corpus);
    TestGraphFileReadAndOnErrorSkipRecovery(dir, valid_wav, corpus);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "ffmpeg_fuzz_corpus_test failed: %s\n", error.what());
    return 1;
  }
}
