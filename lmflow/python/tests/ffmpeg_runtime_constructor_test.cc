#define LMFLOW_FFMPEG_RUNTIME_NO_ALIASES
#include "cpp/plugins/ffmpeg_runtime.hpp"

#include <dlfcn.h>

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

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

const char* LastDynamicLoaderError() {
  const char* error = dlerror();
  return error != nullptr ? error : "unknown dynamic loader error";
}

class ScopedEnvironment {
 public:
  ScopedEnvironment(const char* name, const std::string& value) : name_(name) {
    if (const char* previous = std::getenv(name)) {
      previous_ = previous;
      had_previous_ = true;
    }
    Set(value);
  }

  ~ScopedEnvironment() {
    if (had_previous_) {
      Set(previous_);
    } else {
      ::unsetenv(name_);
    }
  }

  ScopedEnvironment(const ScopedEnvironment&) = delete;
  ScopedEnvironment& operator=(const ScopedEnvironment&) = delete;

 private:
  void Set(const std::string& value) {
    Require(::setenv(name_, value.c_str(), 1) == 0,
            std::string("could not set ") + name_);
  }

  const char* name_;
  std::string previous_;
  bool had_previous_ = false;
};

class ScopedDirectory {
 public:
  ScopedDirectory() {
    char pattern[] = "/tmp/lmflow-ffmpeg-constructor-XXXXXX";
    char* path = ::mkdtemp(pattern);
    Require(path != nullptr, "could not create temporary library directory");
    path_ = path;
  }

  ~ScopedDirectory() {
    std::error_code ignored;
    std::filesystem::remove_all(path_, ignored);
  }

  const std::string& path() const { return path_; }

  ScopedDirectory(const ScopedDirectory&) = delete;
  ScopedDirectory& operator=(const ScopedDirectory&) = delete;

 private:
  std::string path_;
};

}  // namespace

int main(int argc, char** argv) {
  try {
    Require(
        argc == 3,
        "usage: ffmpeg_runtime_constructor_test <host-dso> <candidate-dso>");
    const char* library_dir = std::getenv("LMFLOW_FFMPEG_LIBRARY_DIR");
    Require(
        library_dir != nullptr && library_dir[0] != '\0',
        "LMFLOW_FFMPEG_LIBRARY_DIR must identify the real FFmpeg libraries");

    void* host = dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL);
    Require(host != nullptr,
            std::string("could not preload constructor host fixture: ") +
                LastDynamicLoaderError());
    auto calls = reinterpret_cast<int (*)()>(
        ResolveSymbol(RTLD_DEFAULT, "lmflow_test_constructor_calls"));
    auto reset = reinterpret_cast<void (*)()>(
        ResolveSymbol(RTLD_DEFAULT, "lmflow_test_constructor_reset"));

    // Negative control: prove that the fixture really invokes the host symbol
    // from a constructor when no pre-load validation intervenes.
    void* candidate = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
    Require(candidate != nullptr,
            std::string("could not load constructor candidate fixture: ") +
                LastDynamicLoaderError());
    Require(calls() == 1,
            "constructor fixture did not call the host implementation");
    reset();
    dlclose(candidate);

    ScopedDirectory temporary;
    const std::filesystem::path source(library_dir);
    for (const auto& entry : std::filesystem::directory_iterator(source)) {
      std::filesystem::create_symlink(
          entry.path(),
          temporary.path() + "/" + entry.path().filename().string());
    }
    const std::string avutil_name =
        std::string("libavutil.so.") + std::to_string(LIBAVUTIL_VERSION_MAJOR);
    std::filesystem::remove(temporary.path() + "/" + avutil_name);
    std::filesystem::create_symlink(argv[2],
                                    temporary.path() + "/" + avutil_name);

    ScopedEnvironment selected_directory("LMFLOW_FFMPEG_LIBRARY_DIR",
                                         temporary.path());
    Require(!lmflow::ffmpeg_runtime::Load(),
            "FFmpeg runtime loaded a library with a constructor-time conflict");
    const std::string error = lmflow::ffmpeg_runtime::LastError();
    Require(error.find("host FFmpeg symbol 'lmflow_test_constructor_probe'") !=
                std::string::npos,
            "load error did not identify the constructor conflict: " + error);
    Require(calls() == 0,
            "candidate constructor ran before conflict rejection");

    std::cout << "ffmpeg_runtime_constructor_test: passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "ffmpeg_runtime_constructor_test: " << error.what() << '\n';
    return 1;
  }
}
