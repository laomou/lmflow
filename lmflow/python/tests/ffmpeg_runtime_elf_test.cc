#include "lmflow/cpp/plugins/ffmpeg_runtime_elf.h"

#include <dlfcn.h>

#include <cerrno>
#include <cstdlib>
#include <iostream>
#include <string>

namespace {

void* Open(const std::string& path, int flags) {
  dlerror();
  void* handle = ::dlopen(path.c_str(), flags);
  const char* error = ::dlerror();
  if (handle == nullptr) {
    std::cerr << "dlopen(" << path
              << ") failed: " << (error == nullptr ? "unknown error" : error)
              << "\n";
    std::exit(1);
  }
  return handle;
}

template <typename Function>
Function Symbol(void* handle, const char* name) {
  dlerror();
  Function result = reinterpret_cast<Function>(::dlsym(handle, name));
  const char* error = ::dlerror();
  if (error != nullptr) {
    std::cerr << "dlsym(" << name << ") failed: " << error << "\n";
    std::exit(1);
  }
  return result;
}

template <typename Function>
Function VersionedSymbol(void* handle, const char* name, const char* version) {
  dlerror();
  Function result = reinterpret_cast<Function>(
      version[0] == '\0' ? ::dlsym(handle, name)
                         : ::dlvsym(handle, name, version));
  const char* error = ::dlerror();
  if (error != nullptr) {
    std::cerr << "dlvsym(" << name << ", " << version << ") failed: " << error
              << "\n";
    std::exit(1);
  }
  return result;
}

bool Validate(const std::string& path, const std::string& soname,
              std::string* error) {
  return lmflow::ffmpeg_runtime::detail::ValidateElfLibrary(path, soname,
                                                            error);
}

int ValidateCommand(int argc, char** argv) {
  if (argc != 3 && argc != 4) {
    std::cerr << "usage: elf_test validate <library> [soname]\n";
    return 2;
  }
  std::string error;
  if (!Validate(argv[2], argc == 4 ? argv[3] : "", &error)) {
    std::cerr << error << "\n";
    return 1;
  }
  return 0;
}

int PreloadValidateCommand(int argc, char** argv) {
  if (argc != 5 && argc != 6) {
    std::cerr << "usage: elf_test preload <host> validate <library> [soname]\n";
    return 2;
  }
  Open(argv[2], RTLD_NOW | RTLD_GLOBAL);
  std::string error;
  if (!Validate(argv[4], argc == 6 ? argv[5] : "", &error)) {
    std::cerr << error << "\n";
    return 1;
  }
  return 0;
}

int RejectBeforeLoadCommand(int argc, char** argv) {
  if (argc != 5 && argc != 6) {
    std::cerr << "usage: elf_test reject-before-load <host> <candidate> "
                 "<symbol|*> [host-version]\n";
    return 2;
  }
  const char* host_version = argc == 6 ? argv[5] : "LMFLOW_ELF_A";
  void* host = Open(argv[2], RTLD_NOW | RTLD_GLOBAL);
  auto host_calls = VersionedSymbol<unsigned long (*)()>(
      host, "lmflow_elf_versioned_calls", host_version);
  auto reset_host_calls = VersionedSymbol<void (*)()>(
      host, "lmflow_elf_versioned_reset", host_version);
  reset_host_calls();
  const unsigned long before = host_calls();
  std::string error;
  if (Validate(argv[3], "", &error)) {
    std::cerr << "expected preflight rejection for " << argv[4] << "\n";
    return 1;
  }
  if (std::string(argv[4]) != "*" && error.find(argv[4]) == std::string::npos) {
    std::cerr << "unexpected preflight error: " << error << "\n";
    return 1;
  }
  if (host_calls() != before) {
    std::cerr << "candidate constructor ran before preflight rejection\n";
    return 1;
  }
  return 0;
}

int BindCommand(int argc, char** argv) {
  if (argc != 8) {
    std::cerr << "usage: elf_test bind <host> <candidate> "
                 "<host-version> <candidate-version> "
                 "<expected-host-calls> <expected-candidate-calls>\n";
    return 2;
  }
  void* host = Open(argv[2], RTLD_NOW | RTLD_GLOBAL);
  auto host_calls = VersionedSymbol<unsigned long (*)()>(
      host, "lmflow_elf_versioned_calls", argv[4]);
  auto reset_host_calls =
      VersionedSymbol<void (*)()>(host, "lmflow_elf_versioned_reset", argv[4]);
  reset_host_calls();
  void* candidate = Open(argv[3], RTLD_NOW | RTLD_LOCAL);
  auto candidate_calls = VersionedSymbol<unsigned long (*)()>(
      candidate, "lmflow_elf_versioned_calls", argv[5]);
  const auto expected_host = std::strtoul(argv[6], nullptr, 10);
  const auto expected_candidate = std::strtoul(argv[7], nullptr, 10);
  if (host_calls() != expected_host ||
      candidate_calls() != expected_candidate) {
    std::cerr << "versioned relocation bound host=" << host_calls()
              << " candidate=" << candidate_calls()
              << ", expected host=" << expected_host
              << " candidate=" << expected_candidate << "\n";
    return 1;
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 2 && std::string(argv[1]) == "validate") {
    return ValidateCommand(argc, argv);
  }
  if (argc >= 2 && std::string(argv[1]) == "preload" && argc >= 3 &&
      std::string(argv[3]) == "validate") {
    return PreloadValidateCommand(argc, argv);
  }
  if (argc >= 2 && std::string(argv[1]) == "reject-before-load") {
    return RejectBeforeLoadCommand(argc, argv);
  }
  if (argc >= 2 && std::string(argv[1]) == "bind") {
    return BindCommand(argc, argv);
  }
  std::cerr << "usage: elf_test validate|preload|reject-before-load|bind ...\n";
  return 2;
}
