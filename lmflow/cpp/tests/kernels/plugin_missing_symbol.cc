// Test-only shared library with the ABI marker but without the registration entry point.
extern "C" unsigned int lmflow_kernel_plugin_abi_version() { return 3; }
