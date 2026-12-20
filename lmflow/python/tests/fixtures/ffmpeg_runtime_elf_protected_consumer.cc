extern "C" void lmflow_elf_protected_probe();

__attribute__((constructor)) static void CallProtectedProbe() {
  lmflow_elf_protected_probe();
}
