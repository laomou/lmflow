// Test-only shared library with the ABI marker but without the registration entry point.
#if defined(_WIN32)
__declspec(dllexport)
#endif
extern "C" unsigned int lmflow_kernel_plugin_abi_version() { return 3; }
#if defined(_WIN32)
__declspec(dllexport)
#endif
extern "C" unsigned int lmflow_kernel_plugin_core_abi_version() {
  return 6;
}
