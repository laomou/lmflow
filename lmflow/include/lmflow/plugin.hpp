/*
 * plugin.hpp — C++ convenience layer for out-of-tree LMFlow kernel plugins.
 *
 * Include this header instead of flow.hpp in plugin translation units. It
 * enables deferred static registration, validates the host API, and flushes
 * all queued kernels/types from LMFLOW_REGISTER_KERNEL after the ABI check.
 */
#ifndef LMFLOW_PLUGIN_HPP_
#define LMFLOW_PLUGIN_HPP_

#include "plugin.h"

#include <algorithm>
#include <cstddef>
#include <cstring>

#ifndef LMFLOW_KERNEL_PLUGIN
#define LMFLOW_KERNEL_PLUGIN 1
#endif
#include "flow.hpp"

namespace lmflow {

inline LMFlowStatus RegisterKernelPlugin(const LMFlowKernelPluginApi* api) {
  if (!api) return LMFLOW_ERR_INVALID_ARG;
  constexpr size_t kBaseSize = LMFLOW_KERNEL_PLUGIN_API_V3_BASE_SIZE;
  if (api->struct_size < kBaseSize) {
    constexpr size_t set_error_end =
        offsetof(LMFlowKernelPluginApi, set_error) + sizeof(LMFlowKernelPluginApi::set_error);
    if (api->struct_size >= set_error_end && api->set_error)
      api->set_error("LMFlow kernel plugin API struct is too small");
    return LMFLOW_ERR_ABI;
  }
  LMFlowKernelPluginApi copied{};
  std::memcpy(&copied, api, std::min<size_t>(api->struct_size, sizeof(copied)));
  if (copied.abi_version != LMFLOW_KERNEL_PLUGIN_ABI_VERSION) {
    if (copied.set_error) copied.set_error("LMFlow kernel plugin ABI version mismatch");
    return LMFLOW_ERR_ABI;
  }
  if (!copied.register_kernel || !copied.register_type) {
    if (copied.set_error) copied.set_error("LMFlow kernel plugin API callbacks are missing");
    return LMFLOW_ERR_INVALID_ARG;
  }
  if (plugin_detail::ActiveApi() ||
      plugin_detail::RegistrationFinished().load(std::memory_order_acquire)) {
    if (copied.set_error) copied.set_error("LMFlow kernel plugin registered more than once");
    return LMFLOW_ERR_STATE;
  }
  if (!copied.core_abi_version || copied.core_abi_version() != LMFLOW_ABI_VERSION ||
      lmflow_abi_version() != LMFLOW_ABI_VERSION) {
    if (copied.set_error) copied.set_error("LMFlow engine ABI version mismatch");
    return LMFLOW_ERR_ABI;
  }
  if (!plugin_detail::PendingError().empty()) {
    if (copied.set_error) copied.set_error(plugin_detail::PendingError().c_str());
    return LMFLOW_ERR_PANIC;
  }

  plugin_detail::ActiveApi() = copied;
  struct ActiveApiReset {
    ~ActiveApiReset() { plugin_detail::ActiveApi().reset(); }
  };
  [[maybe_unused]] ActiveApiReset active_api_reset;

  for (const auto& type : plugin_detail::PendingTypes()) {
    const LMFlowStatus status = copied.register_type(type.id, type.name, type.size, type.align);
    if (status != LMFLOW_OK) {
      if (copied.set_error && !plugin_detail::PendingError().empty()) {
        copied.set_error(plugin_detail::PendingError().c_str());
      }
      return status;
    }
  }
  for (const auto& kernel : plugin_detail::PendingKernels()) {
    const LMFlowStatus status = copied.register_kernel(
        kernel.name, kernel.vtable, nullptr, LMFLOW_KERNEL_LANGUAGE_CPP);
    if (status != LMFLOW_OK) return status;
    if (kernel.hooks && copied.register_kernel_hooks) {
      const LMFlowStatus hook_status = copied.register_kernel_hooks(kernel.name, kernel.hooks);
      if (hook_status != LMFLOW_OK) return hook_status;
    }
  }
  plugin_detail::PendingTypes().clear();
  plugin_detail::PendingKernels().clear();
  plugin_detail::RegistrationFinished().store(true, std::memory_order_release);
  return LMFLOW_OK;
}

}  // namespace lmflow

/* Emit the three required C entry points exactly once per plugin. */
#define LMFLOW_DEFINE_KERNEL_PLUGIN()                                                     \
  extern "C" LMFLOW_PLUGIN_EXPORT uint32_t lmflow_kernel_plugin_abi_version(void) {       \
    return LMFLOW_KERNEL_PLUGIN_ABI_VERSION;                                              \
  }                                                                                       \
  extern "C" LMFLOW_PLUGIN_EXPORT uint32_t lmflow_kernel_plugin_core_abi_version(void) {  \
    return LMFLOW_ABI_VERSION;                                                             \
  }                                                                                       \
  extern "C" LMFLOW_PLUGIN_EXPORT LMFlowStatus lmflow_kernel_plugin_register(             \
      const LMFlowKernelPluginApi* api) {                                                 \
    return lmflow::RegisterKernelPlugin(api);                                            \
  }

#endif /* LMFLOW_PLUGIN_HPP_ */
