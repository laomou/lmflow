#define LMFLOW_FFMPEG_RUNTIME_NO_ALIASES
#include "cpp/plugins/ffmpeg_runtime.hpp"

#include <dlfcn.h>

#include <cerrno>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void Require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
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

void* ResolveDefaultSymbol(const char* name) {
  return ResolveSymbol(RTLD_DEFAULT, name);
}

std::string CanonicalPath(const char* path) {
  char* resolved = ::realpath(path, nullptr);
  Require(resolved != nullptr, std::string("could not resolve path ") + path +
                                   ": " + std::strerror(errno));
  std::string result(resolved);
  std::free(resolved);
  return result;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Require(argc >= 2,
            "usage: ffmpeg_runtime_allocator_test "
            "<--check-allocator [expected-libavutil]|--asan|"
            "--expect-internal-conflict <dso>");
    const std::string mode = argv[1];
    Require(mode == "--check-allocator" || mode == "--asan" ||
                mode == "--expect-internal-conflict",
            "unknown allocator test mode: " + mode);

    if (mode == "--expect-internal-conflict") {
      Require(argc == 3, "--expect-internal-conflict requires a fixture DSO");
      int (*allocator_owns)(void*) = reinterpret_cast<int (*)(void*)>(
          ResolveDefaultSymbol("lmflow_test_allocator_owns"));

      dlerror();
      void* fixture = dlopen(argv[2], RTLD_NOW | RTLD_GLOBAL);
      const char* fixture_error = dlerror();
      Require(fixture != nullptr,
              std::string("could not preload internal-conflict fixture: ") +
                  (fixture_error != nullptr ? fixture_error : "unknown error"));
      int (*av_log_calls)() = reinterpret_cast<int (*)()>(
          ResolveDefaultSymbol("lmflow_test_av_log_calls"));
      void* host_av_log = ResolveDefaultSymbol("av_log");
      Require(host_av_log == ResolveSymbol(fixture, "av_log"),
              "internal-conflict fixture did not publish av_log globally");

      // The fixture must be rejected before any FFmpeg operation can call its
      // aborting av_log definition, even though LMFlow never resolves av_log
      // through its explicit API table.
      Require(!lmflow::ffmpeg_runtime::Load(),
              "FFmpeg runtime loaded despite a conflicting internal symbol");
      const std::string error = lmflow::ffmpeg_runtime::LastError();
      Require(error.find("host FFmpeg symbol 'av_log'") != std::string::npos,
              "load error did not identify av_log: " + error);
      Require(error.find("cannot safely disable RTLD_DEEPBIND") !=
                  std::string::npos,
              "load error did not explain the fallback conflict: " + error);
      Require(av_log_calls() == 0,
              "FFmpeg called the conflicting internal symbol before rejection");
      void* allocation = std::malloc(16);
      Require(allocation != nullptr && allocator_owns(allocation) == 1,
              "allocator interposition was not preserved on failure");
      std::free(allocation);

      std::cout << "ffmpeg_runtime_allocator_test: passed (" << mode << ")\n";
      return 0;
    }

    Require((mode == "--check-allocator" && (argc == 2 || argc == 3)) ||
                (mode == "--asan" && argc == 2),
            "unexpected allocator test arguments");
    int (*allocator_owns)(void*) = nullptr;
    if (mode == "--check-allocator") {
      allocator_owns = reinterpret_cast<int (*)(void*)>(
          ResolveDefaultSymbol("lmflow_test_allocator_owns"));
    } else {
      // Make accidental non-ASan execution fail instead of silently weakening
      // the regression that catches allocator/sanitizer interposition loss.
      (void)ResolveDefaultSymbol("__asan_init");
    }

    const bool loaded = lmflow::ffmpeg_runtime::Load();
    Require(loaded, std::string("FFmpeg runtime failed to load: ") +
                        lmflow::ffmpeg_runtime::LastError());

    if (argc == 3) {
      Dl_info provider{};
      Require(
          ::dladdr(reinterpret_cast<void*>(lmflow::ffmpeg_runtime::av_malloc),
                   &provider) != 0 &&
              provider.dli_fname != nullptr,
          "could not identify the loaded libavutil provider");
      const std::string expected = CanonicalPath(argv[2]);
      const std::string actual = CanonicalPath(provider.dli_fname);
      Require(actual == expected, "runtime loaded libavutil from " + actual +
                                      " instead of the loader-cache entry " +
                                      expected);
    }

    constexpr size_t kAllocationSize = 4096;
    void* host_allocation = std::malloc(kAllocationSize);
    Require(host_allocation != nullptr, "host malloc failed");
    if (allocator_owns != nullptr) {
      Require(allocator_owns(host_allocation) == 1,
              "host malloc did not use the preloaded allocator");
    }
    std::memset(host_allocation, 0x5a, kAllocationSize);

    // FFmpeg must release memory allocated by the host through the same
    // allocator. DEEPBIND routes av_free() to libc and either aborts here or
    // is reported by ASan as an invalid free.
    lmflow::ffmpeg_runtime::av_free(host_allocation);

    void* runtime_allocation =
        lmflow::ffmpeg_runtime::av_malloc(kAllocationSize);
    Require(runtime_allocation != nullptr, "runtime av_malloc failed");
    if (allocator_owns != nullptr) {
      Require(allocator_owns(runtime_allocation) == 1,
              "runtime av_malloc bypassed the preloaded allocator");
    }
    std::memset(runtime_allocation, 0xa5, kAllocationSize);

    // The reverse direction catches a runtime that allocates through one
    // allocator but cannot return memory to the host allocator.
    std::free(runtime_allocation);

    AVFrame* frame = lmflow::ffmpeg_runtime::av_frame_alloc();
    Require(frame != nullptr, "runtime av_frame_alloc failed");
    lmflow::ffmpeg_runtime::av_frame_free(&frame);
    Require(frame == nullptr, "runtime av_frame_free did not clear the frame");

    std::cout << "ffmpeg_runtime_allocator_test: passed (" << mode << ")\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "ffmpeg_runtime_allocator_test: " << error.what() << '\n';
    return 1;
  }
}
