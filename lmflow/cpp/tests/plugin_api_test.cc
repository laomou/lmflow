#include "lmflow/plugin.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

LMFlowStatus noop_register_kernel(const char *, const LMFlowKernelVTable *,
                                    void *, LMFlowKernelLanguage) {
  return LMFLOW_OK;
}
LMFlowStatus noop_register_type(uint64_t, const char *, size_t, size_t) {
  return LMFLOW_OK;
}

int g_errors = 0;
std::string g_last_error;
void capture_error(const char *message) {
  g_last_error = message ? message : "";
  ++g_errors;
}

uint32_t wrong_core_abi_version() { return LMFLOW_ABI_VERSION + 1; }
uint32_t matching_core_abi_version() { return LMFLOW_ABI_VERSION; }

} // namespace

int main() {
  try {
    // Only struct_size is guaranteed to exist in this allocation. The old code read
    // set_error unconditionally, which AddressSanitizer must flag as a stack-buffer-overflow.
    alignas(LMFlowKernelPluginApi) std::uint32_t tiny_size = 0;
    const auto *tiny = reinterpret_cast<const LMFlowKernelPluginApi *>(&tiny_size);
    require(lmflow::RegisterKernelPlugin(tiny) == LMFLOW_ERR_ABI,
            "a truncated plugin API without set_error must be rejected safely");

    // Full-size APIs still report ordinary ABI mismatches through set_error.
    LMFlowKernelPluginApi api{};
    api.struct_size = sizeof(api);
    api.abi_version = LMFLOW_KERNEL_PLUGIN_ABI_VERSION + 1;
    api.set_error = capture_error;
    require(lmflow::RegisterKernelPlugin(&api) == LMFLOW_ERR_ABI,
            "a full plugin API with a bad ABI version must be rejected");
    require(g_errors == 1, "the present set_error callback must be called exactly once");
    require(g_last_error == "LMFlow kernel plugin ABI version mismatch",
            "unexpected plugin ABI diagnostic");

    // Missing or mismatched core_abi_version must be rejected per plugin.h.
    api.abi_version = LMFLOW_KERNEL_PLUGIN_ABI_VERSION;
    api.register_kernel = noop_register_kernel;
    api.register_type = noop_register_type;
    api.core_abi_version = nullptr;
    require(lmflow::RegisterKernelPlugin(&api) == LMFLOW_ERR_ABI,
            "missing api->core_abi_version must be rejected");
    require(g_errors == 2 && g_last_error == "LMFlow engine ABI version mismatch",
            "missing core_abi_version must report engine ABI mismatch");

    api.core_abi_version = wrong_core_abi_version;
    require(lmflow::RegisterKernelPlugin(&api) == LMFLOW_ERR_ABI,
            "mismatched api->core_abi_version must be rejected");
    require(g_errors == 3 && g_last_error == "LMFlow engine ABI version mismatch",
            "mismatched core_abi_version must report engine ABI mismatch");

    // ABI v3 callbacks are valid only during the registration entry point.
    api.core_abi_version = matching_core_abi_version;
    require(lmflow::RegisterKernelPlugin(&api) == LMFLOW_OK,
            "a valid plugin API must be accepted");
    require(!lmflow::plugin_detail::ActiveApi().has_value(),
            "the copied host callbacks must be cleared when registration returns");
    require(lmflow::plugin_detail::RegistrationFinished().load(),
            "successful registration must enable lazy custom type registration");

    std::cout << "plugin_api_test passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "plugin_api_test failed: " << error.what() << '\n';
    return 1;
  }
}
