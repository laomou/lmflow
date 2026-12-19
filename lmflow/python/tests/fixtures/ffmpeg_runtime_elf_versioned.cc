#include <atomic>

#ifndef LMFLOW_ELF_VERSION_NAME
#error LMFLOW_ELF_VERSION_NAME must name the fixture version
#endif

#define LMFLOW_ELF_STRINGIFY_INNER(value) #value
#define LMFLOW_ELF_STRINGIFY(value) LMFLOW_ELF_STRINGIFY_INNER(value)

namespace {
std::atomic<unsigned long> calls{0};
}  // namespace

extern "C" void lmflow_elf_versioned_probe();
__asm__(
    ".symver lmflow_elf_versioned_probe, "
    "lmflow_elf_versioned_probe@" LMFLOW_ELF_STRINGIFY(
        LMFLOW_ELF_VERSION_NAME));
extern "C" unsigned long lmflow_elf_versioned_calls();
extern "C" void lmflow_elf_versioned_reset();
__asm__(
    ".symver lmflow_elf_versioned_calls, "
    "lmflow_elf_versioned_calls@" LMFLOW_ELF_STRINGIFY(
        LMFLOW_ELF_VERSION_NAME));
__asm__(
    ".symver lmflow_elf_versioned_reset, "
    "lmflow_elf_versioned_reset@" LMFLOW_ELF_STRINGIFY(
        LMFLOW_ELF_VERSION_NAME));

__attribute__((constructor)) static void CallVersionedProbe() {
  lmflow_elf_versioned_probe();
}

extern "C" void lmflow_elf_versioned_probe() {
  calls.fetch_add(1, std::memory_order_relaxed);
}

extern "C" unsigned long lmflow_elf_versioned_calls() {
  return calls.load(std::memory_order_relaxed);
}

extern "C" void lmflow_elf_versioned_reset() {
  calls.store(0, std::memory_order_relaxed);
}
