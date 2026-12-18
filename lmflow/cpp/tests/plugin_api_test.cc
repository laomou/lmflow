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

int g_errors = 0;
std::string g_last_error;
int g_type_calls = 0;
int g_kernel_calls = 0;
int g_fail_on_kernel_call = 0;

void capture_error(const char *message) {
  g_last_error = message ? message : "";
  ++g_errors;
}

LMFlowStatus stub_register_type(uint64_t, const char *, size_t, size_t) {
  ++g_type_calls;
  return LMFLOW_OK;
}

LMFlowStatus stub_register_kernel(const char *, const LMFlowKernelVTable *,
                                  void *, LMFlowKernelLanguage) {
  ++g_kernel_calls;
  if (g_fail_on_kernel_call > 0 && g_kernel_calls == g_fail_on_kernel_call) {
    return LMFLOW_ERR_INVALID_ARG;
  }
  return LMFLOW_OK;
}

LMFlowStatus dummy_process(void *, LMFlowContext *) { return LMFLOW_OK; }

constexpr LMFlowKernelVTable kDummyVTable = {
    nullptr, nullptr, nullptr, dummy_process, nullptr, nullptr,
};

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

    // Duplicate queued kernel names are rejected locally before invoking any host callback.
    lmflow::plugin_detail::PendingKernels().clear();
    lmflow::plugin_detail::PendingTypes().clear();
    lmflow::plugin_detail::PendingKernels().push_back({"DupKernel", &kDummyVTable});
    lmflow::plugin_detail::PendingKernels().push_back({"DupKernel", &kDummyVTable});
    LMFlowKernelPluginApi valid_api{};
    valid_api.struct_size = sizeof(valid_api);
    valid_api.abi_version = LMFLOW_KERNEL_PLUGIN_ABI_VERSION;
    valid_api.register_kernel = stub_register_kernel;
    valid_api.register_type = stub_register_type;
    valid_api.set_error = capture_error;
    g_type_calls = 0;
    g_kernel_calls = 0;
    g_fail_on_kernel_call = 0;
    require(lmflow::RegisterKernelPlugin(&valid_api) == LMFLOW_ERR_INVALID_ARG,
            "duplicate queued kernels must be rejected locally");
    require(g_type_calls == 0 && g_kernel_calls == 0,
            "local pre-validation must reject duplicates before calling host callbacks");
    require(!lmflow::plugin_detail::ActiveApi().has_value(),
            "failed registration must not activate plugin_detail::ActiveApi()");

    // If the host rejects a later kernel, ActiveApi stays unset and queues stay intact for retry.
    lmflow::plugin_detail::PendingKernels().clear();
    lmflow::plugin_detail::PendingKernels().push_back({"FirstKernel", &kDummyVTable});
    lmflow::plugin_detail::PendingKernels().push_back({"SecondKernel", &kDummyVTable});
    g_kernel_calls = 0;
    g_fail_on_kernel_call = 2;
    require(lmflow::RegisterKernelPlugin(&valid_api) == LMFLOW_ERR_INVALID_ARG,
            "second kernel host rejection must propagate");
    require(!lmflow::plugin_detail::ActiveApi().has_value(),
            "ActiveApi must remain unset when host registration fails partway");
    require(lmflow::plugin_detail::PendingKernels().size() == 2,
            "pending kernels must remain intact after failed registration");

    g_kernel_calls = 0;
    g_fail_on_kernel_call = 0;
    require(lmflow::RegisterKernelPlugin(&valid_api) == LMFLOW_OK,
            "subsequent valid registration must succeed");
    require(g_kernel_calls == 2, "all queued kernels must be registered on retry");
    require(lmflow::plugin_detail::ActiveApi().has_value() &&
                lmflow::plugin_detail::ActiveApi()->register_kernel == stub_register_kernel,
            "ActiveApi must be installed after registration succeeds");
    require(lmflow::plugin_detail::PendingKernels().empty(),
            "pending queues must be cleared after successful registration");

    std::cout << "plugin_api_test passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "plugin_api_test failed: " << error.what() << '\n';
    return 1;
  }
}
