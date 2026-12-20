#include <atomic>

namespace {
std::atomic<unsigned long> calls{0};
}  // namespace

extern "C" {

__attribute__((visibility("protected"))) void lmflow_elf_protected_probe() {
  ++calls;
}

__attribute__((visibility("default"))) unsigned long
lmflow_elf_protected_candidate_calls() {
  return calls.load();
}

__attribute__((visibility("default"))) void
lmflow_elf_protected_candidate_reset() {
  calls = 0;
}

}  // extern "C"

__attribute__((constructor)) static void CallProtectedProbe() {
  lmflow_elf_protected_probe();
}
