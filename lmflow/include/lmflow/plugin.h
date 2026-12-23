/*
 * plugin.h — versioned C ABI for out-of-tree LMFlow kernel plugins.
 *
 * A plugin is a shared library loaded by the lmflow CLI. It exports:
 *   uint32_t lmflow_kernel_plugin_abi_version(void);
 *   uint32_t lmflow_kernel_plugin_core_abi_version(void);
 *   LMFlowStatus lmflow_kernel_plugin_register(const LMFlowKernelPluginApi* api);
 *
 * The host validates both ABI versions before calling register. Registration callbacks are
 * valid only during that call on the calling thread: the plugin must submit every kernel/type
 * registration synchronously before returning. The host stages and atomically publishes the batch.
 */
#ifndef LMFLOW_PLUGIN_H_
#define LMFLOW_PLUGIN_H_

#include "flow.h"

#ifndef LMFLOW_PLUGIN_EXPORT
#if defined(_WIN32)
#define LMFLOW_PLUGIN_EXPORT __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#define LMFLOW_PLUGIN_EXPORT __attribute__((visibility("default")))
#else
#define LMFLOW_PLUGIN_EXPORT
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define LMFLOW_KERNEL_PLUGIN_ABI_VERSION 3u

/* Plugin ABI and core ABI versions are independent. The host calls the plugin's
 * lmflow_kernel_plugin_core_abi_version() export and requires LMFLOW_ABI_VERSION before
 * resolving or calling register. The api->core_abi_version field remains a host-owned marker
 * function that plugins must also call and require to equal LMFLOW_ABI_VERSION. */
typedef struct LMFlowKernelPluginApi {
  /* Size of this struct in bytes. Must be at least LMFLOW_KERNEL_PLUGIN_API_V3_BASE_SIZE. */
  uint32_t struct_size;
  uint32_t abi_version;
  LMFlowStatus (*register_kernel)(
      const char* name, const LMFlowKernelVTable* vt, void* factory,
      LMFlowKernelLanguage language);
  LMFlowStatus (*register_type)(
      uint64_t type_id, const char* name, size_t size, size_t align);
  /* Optional diagnostic callback. The host copies the message during the call. */
  void (*set_error)(const char* message);
  uint32_t (*core_abi_version)(void);
  /* Additive Plugin ABI v3 extension (v0.8.x): attach optional kernel hooks such as
   * on_options_updated to a kernel staged in this registration batch. Present when
   * struct_size >= sizeof(LMFlowKernelPluginApi) and non-NULL. */
  LMFlowStatus (*register_kernel_hooks)(
      const char* name, const LMFlowKernelHooks* hooks);
} LMFlowKernelPluginApi;

#define LMFLOW_KERNEL_PLUGIN_API_V3_BASE_SIZE                                               (offsetof(LMFlowKernelPluginApi, core_abi_version) +                                       sizeof(((const LMFlowKernelPluginApi*)0)->core_abi_version))

LMFLOW_PLUGIN_EXPORT uint32_t lmflow_kernel_plugin_abi_version(void);
/* Core ABI required by this plugin. Loaders reject missing or incompatible exports before
 * resolving or invoking lmflow_kernel_plugin_register. */
LMFLOW_PLUGIN_EXPORT uint32_t lmflow_kernel_plugin_core_abi_version(void);
LMFLOW_PLUGIN_EXPORT LMFlowStatus lmflow_kernel_plugin_register(
    const LMFlowKernelPluginApi* api);

#ifdef __cplusplus
}
#endif

#endif /* LMFLOW_PLUGIN_H_ */
