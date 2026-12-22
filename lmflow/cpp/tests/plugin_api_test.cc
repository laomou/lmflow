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

int g_registered_kernels = 0;
int g_registered_hooks = 0;
std::string g_hook_kernel_name;

LMFlowStatus counting_register_kernel(const char *, const LMFlowKernelVTable *,
                                      void *, LMFlowKernelLanguage) {
  ++g_registered_kernels;
  return LMFLOW_OK;
}

LMFlowStatus counting_register_hooks(const char *name,
                                     const LMFlowKernelHooks *hooks) {
  if (!name || !hooks || hooks->struct_size < sizeof(LMFlowKernelHooks) ||
      hooks->on_options_updated == nullptr) {
    return LMFLOW_ERR_INVALID_ARG;
  }
  ++g_registered_hooks;
  g_hook_kernel_name = name;
  return LMFLOW_OK;
}

class LegacyPluginKernel : public lmflow::Kernel {
public:
  lmflow::Status Process(lmflow::Context &) override {
    return lmflow::Status::Ok();
  }
};

class LiveOptionsPluginKernel : public lmflow::Kernel {
public:
  lmflow::Status OnOptionsUpdated(lmflow::Context &) override {
    return lmflow::Status::Ok();
  }
  lmflow::Status Process(lmflow::Context &) override {
    return lmflow::Status::Ok();
  }
};

lmflow::KernelRegistration<LegacyPluginKernel> g_reg_legacy("TestLegacyPluginKernel");
lmflow::KernelRegistration<LiveOptionsPluginKernel> g_reg_live("TestLiveOptionsPluginKernel");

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

    const auto saved_pending_kernels = lmflow::plugin_detail::PendingKernels();

    // Legacy v0.5–v0.7 Plugin ABI v3 host: struct ends right after core_abi_version
    // (LMFLOW_KERNEL_PLUGIN_API_V3_BASE_SIZE == 40 bytes, no register_kernel_hooks slot).
    // AddressSanitizer must see zero out-of-bounds reads beyond struct_size.
    struct LegacyV3PluginApi {
      uint32_t struct_size;
      uint32_t abi_version;
      decltype(LMFlowKernelPluginApi::register_kernel) register_kernel;
      decltype(LMFlowKernelPluginApi::register_type) register_type;
      decltype(LMFlowKernelPluginApi::set_error) set_error;
      decltype(LMFlowKernelPluginApi::core_abi_version) core_abi_version;
    };
    static_assert(sizeof(LegacyV3PluginApi) == LMFLOW_KERNEL_PLUGIN_API_V3_BASE_SIZE,
                  "legacy v3 plugin API base layout drifted");
    LegacyV3PluginApi legacy_api{};
    legacy_api.struct_size = sizeof(legacy_api);
    legacy_api.abi_version = LMFLOW_KERNEL_PLUGIN_ABI_VERSION;
    legacy_api.register_kernel = counting_register_kernel;
    legacy_api.register_type = noop_register_type;
    legacy_api.set_error = capture_error;
    legacy_api.core_abi_version = matching_core_abi_version;
    g_registered_kernels = 0;
    g_registered_hooks = 0;
    require(lmflow::RegisterKernelPlugin(
                reinterpret_cast<const LMFlowKernelPluginApi *>(&legacy_api)) == LMFLOW_OK,
            "a legacy v3 plugin API without register_kernel_hooks must be accepted");
    require(g_registered_kernels == 2,
            "both static test kernels must register against a legacy v3 host");
    require(g_registered_hooks == 0,
            "legacy v3 host has no register_kernel_hooks callback");
    // Re-registering the same plugin without reset must be rejected with LMFLOW_ERR_STATE.
    require(lmflow::RegisterKernelPlugin(
                reinterpret_cast<const LMFlowKernelPluginApi *>(&legacy_api)) == LMFLOW_ERR_STATE,
            "duplicate plugin registration must be rejected");

    // Reset process-local registration state to also verify full v0.8+ Plugin ABI v3 host.
    lmflow::plugin_detail::RegistrationFinished().store(false);
    lmflow::plugin_detail::PendingKernels() = saved_pending_kernels;

    // Full v0.8+ Plugin ABI v3 host: exposes register_kernel_hooks, which must be
    // invoked ONLY for kernels overriding OnOptionsUpdated.
    api.core_abi_version = matching_core_abi_version;
    api.register_kernel = counting_register_kernel;
    api.register_kernel_hooks = counting_register_hooks;
    g_registered_kernels = 0;
    g_registered_hooks = 0;
    g_hook_kernel_name.clear();
    require(lmflow::RegisterKernelPlugin(&api) == LMFLOW_OK,
            "a valid full plugin API must be accepted");
    require(g_registered_kernels == 2,
            "both static test kernels must register against a full v3 host");
    require(g_registered_hooks == 1 && g_hook_kernel_name == "TestLiveOptionsPluginKernel",
            "only kernels overriding OnOptionsUpdated must register hooks");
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
