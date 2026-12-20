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

int ProtectedConflictCommand(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "usage: elf_test protected-conflict <host> <candidate>\n";
    return 2;
  }
  void* host = Open(argv[2], RTLD_NOW | RTLD_GLOBAL);
  auto host_calls =
      Symbol<unsigned long (*)()>(host, "lmflow_elf_protected_host_calls");
  auto reset_host_calls =
      Symbol<void (*)()>(host, "lmflow_elf_protected_host_reset");
  reset_host_calls();

  std::string error;
  if (Validate(argv[3], "", &error)) {
    std::cerr << "expected preflight rejection for protected symbol\n";
    return 1;
  }
  if (error.find("lmflow_elf_protected_probe") == std::string::npos) {
    std::cerr << "unexpected preflight error: " << error << "\n";
    return 1;
  }
  if (host_calls() != 0) {
    std::cerr << "host protected-symbol implementation ran before rejection\n";
    return 1;
  }
  return 0;
}

int BindProtectedCommand(int argc, char** argv) {
  if (argc != 9) {
    std::cerr << "usage: elf_test bind-protected <host> <candidate> <consumer> "
                 "<host-after-candidate> <candidate-after-candidate> "
                 "<host-after-consumer> <candidate-after-consumer>\n";
    return 2;
  }
  void* host = Open(argv[2], RTLD_NOW | RTLD_GLOBAL);
  auto host_calls =
      Symbol<unsigned long (*)()>(host, "lmflow_elf_protected_host_calls");
  auto reset_host_calls =
      Symbol<void (*)()>(host, "lmflow_elf_protected_host_reset");
  reset_host_calls();

  void* candidate = Open(argv[3], RTLD_NOW | RTLD_LOCAL);
  auto candidate_calls = Symbol<unsigned long (*)()>(
      candidate, "lmflow_elf_protected_candidate_calls");
  auto check = [&](const char* stage, unsigned long actual_host,
                   unsigned long actual_candidate, unsigned long expected_host,
                   unsigned long expected_candidate) {
    if (actual_host == expected_host &&
        actual_candidate == expected_candidate) {
      return;
    }
    std::cerr << stage << " protected binding host=" << actual_host
              << " candidate=" << actual_candidate
              << ", expected host=" << expected_host
              << " candidate=" << expected_candidate << "\n";
    std::exit(1);
  };

  const auto candidate_host = std::strtoul(argv[5], nullptr, 10);
  const auto candidate_calls_expected = std::strtoul(argv[6], nullptr, 10);
  check("candidate", host_calls(), candidate_calls(), candidate_host,
        candidate_calls_expected);

  Open(argv[4], RTLD_NOW | RTLD_LOCAL);
  const auto consumer_host = std::strtoul(argv[7], nullptr, 10);
  const auto consumer_candidate = std::strtoul(argv[8], nullptr, 10);
  check("consumer", host_calls(), candidate_calls(), consumer_host,
        consumer_candidate);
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
  if (argc >= 2 && std::string(argv[1]) == "protected-conflict") {
    return ProtectedConflictCommand(argc, argv);
  }
  if (argc >= 2 && std::string(argv[1]) == "bind-protected") {
    return BindProtectedCommand(argc, argv);
  }
  if (argc >= 2 && std::string(argv[1]) == "bind") {
    return BindCommand(argc, argv);
  }
  std::cerr << "usage: elf_test validate|preload|reject-before-load|"
               "protected-conflict|bind-protected|bind ...\n";
  return 2;
}
