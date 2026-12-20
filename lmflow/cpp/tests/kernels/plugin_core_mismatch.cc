// Test-only plugin that keeps plugin ABI 3 but requires the removed core ABI v5.
// Registration deliberately succeeds without registering anything: reaching this callback would
// make the loader accept the incompatible plugin, so rejection proves the pre-registration check.
#include "lmflow/plugin.h"

extern "C" LMFLOW_PLUGIN_EXPORT uint32_t lmflow_kernel_plugin_abi_version(void) {
  return LMFLOW_KERNEL_PLUGIN_ABI_VERSION;
}

extern "C" LMFLOW_PLUGIN_EXPORT uint32_t lmflow_kernel_plugin_core_abi_version(void) {
  return 5u;
}

extern "C" LMFLOW_PLUGIN_EXPORT LMFlowStatus lmflow_kernel_plugin_register(
    const LMFlowKernelPluginApi *api) {
  (void)api;
  return LMFLOW_OK;
}
