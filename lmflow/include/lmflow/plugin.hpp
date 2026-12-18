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

#include <cstddef>
#include <cstring>

#ifndef LMFLOW_KERNEL_PLUGIN
#define LMFLOW_KERNEL_PLUGIN 1
#endif
#include "flow.hpp"

namespace lmflow {

inline LMFlowStatus RegisterKernelPlugin(const LMFlowKernelPluginApi* api) {
  if (!api) return LMFLOW_ERR_INVALID_ARG;
  if (api->struct_size < sizeof(LMFlowKernelPluginApi)) {
    constexpr size_t set_error_end =
        offsetof(LMFlowKernelPluginApi, set_error) + sizeof(LMFlowKernelPluginApi::set_error);
    if (api->struct_size >= set_error_end && api->set_error)
      api->set_error("LMFlow kernel plugin API struct is too small");
    return LMFLOW_ERR_ABI;
  }
  if (api->abi_version != LMFLOW_KERNEL_PLUGIN_ABI_VERSION) {
    if (api->set_error) api->set_error("LMFlow kernel plugin ABI version mismatch");
    return LMFLOW_ERR_ABI;
  }
  if (!api->register_kernel || !api->register_type) {
    if (api->set_error) api->set_error("LMFlow kernel plugin API callbacks are missing");
    return LMFLOW_ERR_INVALID_ARG;
  }
  if (plugin_detail::ActiveApi()) {
    if (api->set_error) api->set_error("LMFlow kernel plugin registered more than once");
    return LMFLOW_ERR_STATE;
  }
  if (lmflow_abi_version() != LMFLOW_ABI_VERSION) {
    if (api->set_error) api->set_error("LMFlow engine ABI version mismatch");
    return LMFLOW_ERR_ABI;
  }
  if (!plugin_detail::PendingError().empty()) {
    if (api->set_error) api->set_error(plugin_detail::PendingError().c_str());
    return LMFLOW_ERR_PANIC;
  }

  const auto& pending_types = plugin_detail::PendingTypes();
  for (size_t i = 0; i < pending_types.size(); ++i) {
    const auto& type = pending_types[i];
    if (!type.name || type.name[0] == '\0' || type.id < 16 || type.size == 0 ||
        type.align == 0 || (type.align & (type.align - 1)) != 0) {
      if (api->set_error) api->set_error("LMFlow kernel plugin queued an invalid custom type");
      return LMFLOW_ERR_INVALID_ARG;
    }
    for (size_t j = 0; j < i; ++j) {
      const auto& prev = pending_types[j];
      const bool same_id = prev.id == type.id;
      const bool same_name = std::strcmp(prev.name, type.name) == 0;
      if (same_id || same_name) {
        if (!(same_id && same_name && prev.size == type.size && prev.align == type.align)) {
          if (api->set_error) {
            api->set_error("LMFlow kernel plugin queued conflicting custom type descriptors");
          }
          return LMFLOW_ERR_INVALID_ARG;
        }
      }
    }
  }

  const auto& pending_kernels = plugin_detail::PendingKernels();
  for (size_t i = 0; i < pending_kernels.size(); ++i) {
    const auto& kernel = pending_kernels[i];
    if (!kernel.name || kernel.name[0] == '\0' || !kernel.vtable || !kernel.vtable->process) {
      if (api->set_error) {
        api->set_error("LMFlow kernel plugin queued an invalid kernel descriptor");
      }
      return LMFLOW_ERR_INVALID_ARG;
    }
    for (size_t j = 0; j < i; ++j) {
      if (std::strcmp(pending_kernels[j].name, kernel.name) == 0) {
        if (api->set_error) api->set_error("LMFlow kernel plugin queued duplicate kernel names");
        return LMFLOW_ERR_INVALID_ARG;
      }
    }
  }

  for (const auto& type : pending_types) {
    const LMFlowStatus status = api->register_type(type.id, type.name, type.size, type.align);
    if (status != LMFLOW_OK) {
      if (api->set_error && !plugin_detail::PendingError().empty()) {
        api->set_error(plugin_detail::PendingError().c_str());
      }
      return status;
    }
  }
  for (const auto& kernel : pending_kernels) {
    const LMFlowStatus status = api->register_kernel(
        kernel.name, kernel.vtable, nullptr, LMFLOW_KERNEL_LANGUAGE_CPP);
    if (status != LMFLOW_OK) return status;
  }
  plugin_detail::ActiveApi() = *api;
  plugin_detail::PendingTypes().clear();
  plugin_detail::PendingKernels().clear();
  return LMFLOW_OK;
}

}  // namespace lmflow

/* Emit the two required C entry points exactly once per plugin. */
#define LMFLOW_DEFINE_KERNEL_PLUGIN()                                                     \
  extern "C" LMFLOW_PLUGIN_EXPORT uint32_t lmflow_kernel_plugin_abi_version(void) {       \
    return LMFLOW_KERNEL_PLUGIN_ABI_VERSION;                                              \
  }                                                                                       \
  extern "C" LMFLOW_PLUGIN_EXPORT LMFlowStatus lmflow_kernel_plugin_register(             \
      const LMFlowKernelPluginApi* api) {                                                 \
    return lmflow::RegisterKernelPlugin(api);                                            \
  }

#endif /* LMFLOW_PLUGIN_HPP_ */
