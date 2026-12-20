#include "lmflow/flow.hpp"
#include "python/src/kernel_plugin.h"

#include <dlfcn.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;

void Require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

void* OpenLibrary(const std::string& path, int flags) {
  dlerror();
  void* handle = dlopen(path.c_str(), flags);
  const char* error = dlerror();
  Require(handle != nullptr,
          std::string("could not load ") + path + ": " +
              (error != nullptr ? error : "unknown dlopen error"));
  return handle;
}

void* ResolveSymbol(void* handle, const char* name) {
  dlerror();
  void* symbol = dlsym(handle, name);
  const char* error = dlerror();
  Require(symbol != nullptr && error == nullptr,
          std::string("could not resolve ") + name + ": " +
              (error != nullptr ? error : "symbol is null"));
  return symbol;
}

void* MaybeResolveDefaultSymbol(const char* name) {
  dlerror();
  void* symbol = dlsym(RTLD_DEFAULT, name);
  // A missing function symbol legitimately leaves an "undefined symbol" error.
  // Only the returned address matters for the before/after visibility check.
  (void)dlerror();
  return symbol;
}

class TempDir {
 public:
  TempDir() {
    std::random_device random;
    path_ = fs::temp_directory_path() /
            ("lmflow-ffmpeg-isolation-" + std::to_string(random()) + "-" +
             std::to_string(
                 std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(path_);
  }

  ~TempDir() {
    std::error_code ignored;
    fs::remove_all(path_, ignored);
  }

  const fs::path& path() const { return path_; }

 private:
  fs::path path_;
};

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

void WriteWav(const fs::path& path) {
  constexpr int kSampleRate = 8000;
  constexpr int kFrames = 2400;
  constexpr uint16_t kChannels = 1;
  constexpr uint16_t kBitsPerSample = 16;
  constexpr uint16_t kBlockAlign = kChannels * (kBitsPerSample / 8);
  const uint32_t data_size = kFrames * kBlockAlign;

  std::vector<int16_t> pcm(static_cast<size_t>(kFrames));
  for (int i = 0; i < kFrames; ++i) {
    const double phase = 2.0 * 3.14159265358979323846 * 440.0 * i / kSampleRate;
    pcm[static_cast<size_t>(i)] = static_cast<int16_t>(12000.0 * std::sin(phase));
  }

  std::vector<uint8_t> bytes;
  AppendTag(&bytes, "RIFF");
  AppendLe32(&bytes, 36 + data_size);
  AppendTag(&bytes, "WAVE");
  AppendTag(&bytes, "fmt ");
  AppendLe32(&bytes, 16);
  AppendLe16(&bytes, 1);  // PCM
  AppendLe16(&bytes, kChannels);
  AppendLe32(&bytes, kSampleRate);
  AppendLe32(&bytes, kSampleRate * kBlockAlign);
  AppendLe16(&bytes, kBlockAlign);
  AppendLe16(&bytes, kBitsPerSample);
  AppendTag(&bytes, "data");
  AppendLe32(&bytes, data_size);
  for (int16_t sample : pcm) AppendLe16(&bytes, static_cast<uint16_t>(sample));

  std::ofstream stream(path, std::ios::binary);
  stream.write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
  Require(stream.good(), "failed to write input WAV");
}

std::vector<uint8_t> ReadFile(const fs::path& path) {
  std::ifstream stream(path, std::ios::binary);
  Require(stream.good(), "failed to open graph output: " + path.string());
  stream.seekg(0, std::ios::end);
  const std::streamoff size = stream.tellg();
  Require(size > 0, "graph output is empty: " + path.string());
  stream.seekg(0, std::ios::beg);
  std::vector<uint8_t> bytes(static_cast<size_t>(size));
  stream.read(reinterpret_cast<char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
  Require(stream.good(), "failed to read graph output: " + path.string());
  return bytes;
}

std::string YamlQuote(const std::string& value) {
  std::string output = "\"";
  for (char c : value) {
    if (c == '\\' || c == '\"') output.push_back('\\');
    output.push_back(c);
  }
  output.push_back('\"');
  return output;
}

std::string AudioGraph(const fs::path& input, const std::string& decoder_format,
                       const std::string& encoder_format,
                       const fs::path& output) {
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

void RunGraph(const std::string& yaml, const std::string& name) {
  lmflow::Graph graph = lmflow::Graph::from_yaml(yaml.c_str());
  const lmflow::Status start = graph.start();
  Require(start.ok(), name + " start failed: " + graph.last_error());
  const lmflow::Status finish = graph.finish();
  Require(finish.ok(), name + " failed: " + graph.last_error());
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Require(argc == 4 ||
                (argc == 5 && std::string(argv[4]) == "--expect-load-failure"),
            "usage: ffmpeg_runtime_isolation_test <plugin-dir> <conflict-dso> "
            "<consumer-dso> [--expect-load-failure]");
    const std::string plugin_directory = argv[1];
    const bool expect_load_failure = argc == 5;

    void* conflict = OpenLibrary(argv[2], RTLD_NOW | RTLD_GLOBAL);
    void* consumer = OpenLibrary(argv[3], RTLD_LAZY | RTLD_LOCAL);

    auto frame_alloc_calls = reinterpret_cast<unsigned long (*)()>(
        ResolveSymbol(conflict, "lmflow_test_frame_alloc_calls"));
    auto av_malloc_calls = reinterpret_cast<unsigned long (*)()>(
        ResolveSymbol(conflict, "lmflow_test_av_malloc_calls"));
    auto consume_frame_alloc = reinterpret_cast<int (*)()>(
        ResolveSymbol(consumer, "lmflow_test_consume_av_frame_alloc"));

    void* host_frame_alloc = ResolveSymbol(RTLD_DEFAULT, "av_frame_alloc");
    void* host_av_malloc = ResolveSymbol(RTLD_DEFAULT, "av_malloc");
    void* host_avformat_version =
        MaybeResolveDefaultSymbol("avformat_version");
    Require(host_frame_alloc == ResolveSymbol(conflict, "av_frame_alloc"),
            "conflict fixture did not publish av_frame_alloc");
    Require(host_av_malloc == ResolveSymbol(conflict, "av_malloc"),
            "conflict fixture did not publish av_malloc");
    Require(frame_alloc_calls() == 0 && av_malloc_calls() == 0,
            "conflict fixture was called before LMFlow loaded FFmpeg");

    lmflow::LoadKernelPlugins(plugin_directory, true);
    if (expect_load_failure) {
      const std::string load_error = lmflow::FfmpegKernelLoadError();
      Require(!lmflow::HasFfmpegKernels(),
              "FFmpeg kernels loaded despite an unsafe host ABI conflict");
      Require(load_error.find("cannot safely disable RTLD_DEEPBIND") !=
                  std::string::npos,
              "missing actionable host ABI conflict diagnostic: " + load_error);
      Require(frame_alloc_calls() == 0 && av_malloc_calls() == 0,
              "FFmpeg called the conflicting host ABI before failing");
      Require(ResolveSymbol(RTLD_DEFAULT, "av_frame_alloc") == host_frame_alloc &&
                  ResolveSymbol(RTLD_DEFAULT, "av_malloc") == host_av_malloc,
              "failed FFmpeg load replaced process-wide symbols");
      dlclose(consumer);
      dlclose(conflict);
      std::cout << "ffmpeg_runtime_isolation_test: expected load failure\n";
      return 0;
    }
    Require(lmflow::HasFfmpegKernels(),
            "FFmpeg kernels did not load: " + lmflow::FfmpegKernelLoadError());
    Require(lmflow::FfmpegKernelLoadError().empty(),
            "unexpected FFmpeg load error: " + lmflow::FfmpegKernelLoadError());

    Require(frame_alloc_calls() == 0,
            "FFmpeg resolved av_frame_alloc through the preloaded host ABI");
    Require(av_malloc_calls() == 0,
            "FFmpeg resolved av_malloc through the preloaded host ABI");
    Require(ResolveSymbol(RTLD_DEFAULT, "av_frame_alloc") == host_frame_alloc,
            "LMFlow replaced the process-wide av_frame_alloc symbol");
    Require(ResolveSymbol(RTLD_DEFAULT, "av_malloc") == host_av_malloc,
            "LMFlow replaced the process-wide av_malloc symbol");
    Require(MaybeResolveDefaultSymbol("avformat_version") ==
                host_avformat_version,
            "LMFlow published FFmpeg symbols into the process-wide scope");

    // The consumer was already present but had not resolved its lazy PLT entry.
    // It must continue to bind to the host's symbol after LMFlow loads FFmpeg.
    Require(consume_frame_alloc() == 1,
            "pre-existing consumer no longer resolves the host av_frame_alloc");
    Require(frame_alloc_calls() == 1,
            "pre-existing consumer did not call the host av_frame_alloc");

    TempDir directory;
    const fs::path wav_input = directory.path() / "input.wav";
    const fs::path mp3_output = directory.path() / "output.mp3";
    const fs::path wav_output = directory.path() / "roundtrip.wav";
    WriteWav(wav_input);

    RunGraph(AudioGraph(wav_input, "wav", "mp3", mp3_output),
             "WAV to MP3 graph");
    const std::vector<uint8_t> mp3 = ReadFile(mp3_output);
    const bool mp3_header = mp3.size() >= 3 && mp3[0] == 'I' && mp3[1] == 'D' &&
                            mp3[2] == '3';
    const bool mp3_sync = mp3.size() >= 2 && mp3[0] == 0xFF &&
                          (mp3[1] & 0xE0) == 0xE0;
    Require(mp3_header || mp3_sync, "AudioEncode did not produce MP3 bytes");

    RunGraph(AudioGraph(mp3_output, "mp3", "wav", wav_output),
             "MP3 to WAV graph");
    const std::vector<uint8_t> wav = ReadFile(wav_output);
    Require(wav.size() > 44 && wav[0] == 'R' && wav[1] == 'I' &&
                wav[2] == 'F' && wav[3] == 'F' && wav[8] == 'W' &&
                wav[9] == 'A' && wav[10] == 'V' && wav[11] == 'E',
            "AudioEncode did not produce WAV bytes");

    Require(frame_alloc_calls() == 1 && av_malloc_calls() == 0,
            "FFmpeg interposed on host symbols while running media graphs");
    dlclose(consumer);
    dlclose(conflict);
    std::cout << "ffmpeg_runtime_isolation_test: passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "ffmpeg_runtime_isolation_test: " << error.what() << '\n';
    return 1;
  }
}
