#include <atomic>

namespace {
std::atomic<unsigned long> calls{0};
}  // namespace

extern "C" {

__attribute__((visibility("default"))) void lmflow_elf_protected_probe() {
  ++calls;
}

__attribute__((visibility("default"))) unsigned long
lmflow_elf_protected_host_calls() {
  return calls.load();
}

__attribute__((visibility("default"))) void lmflow_elf_protected_host_reset() {
  calls = 0;
}

}  // extern "C"
