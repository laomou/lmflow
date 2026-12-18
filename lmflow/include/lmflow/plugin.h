/*
 * plugin.h — versioned C ABI for out-of-tree LMFlow kernel plugins.
 *
 * A plugin is a shared library loaded by the lmflow CLI. It exports:
 *   uint32_t lmflow_kernel_plugin_abi_version(void);
 *   LMFlowStatus lmflow_kernel_plugin_register(const LMFlowKernelPluginApi* api);
 *
 * The host validates the plugin ABI version before calling register. Registration callbacks are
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

#define LMFLOW_KERNEL_PLUGIN_ABI_VERSION 2u

typedef struct LMFlowKernelPluginApi {
  /* Size of this struct in bytes. Must be at least sizeof(LMFlowKernelPluginApi). */
  uint32_t struct_size;
  uint32_t abi_version;
  LMFlowStatus (*register_kernel)(
      const char* name, const LMFlowKernelVTable* vt, void* factory,
      LMFlowKernelLanguage language);
  LMFlowStatus (*register_type)(
      uint64_t type_id, const char* name, size_t size, size_t align);
  /* Optional diagnostic callback. The host copies the message during the call. */
  void (*set_error)(const char* message);
} LMFlowKernelPluginApi;

/* ABI 3 adds v5 registration without changing the v2 prefix or any v4 core layout.
 * A v3 plugin must reject struct_size smaller than this type and abi_version != 3 before using
 * the appended callbacks. core_abi_v5 is a host-owned marker function, not a plugin export;
 * plugins must call it and require LMFLOW_KERNEL_ABI_VERSION_V5. Registrations are staged and
 * published atomically. */
#define LMFLOW_KERNEL_PLUGIN_ABI_VERSION_V5 3u

typedef struct LMFlowKernelPluginApiV3 {
  uint32_t struct_size;
  uint32_t abi_version;
  LMFlowStatus (*register_kernel)(
      const char* name, const LMFlowKernelVTable* vt, void* factory,
      LMFlowKernelLanguage language);
  LMFlowStatus (*register_type)(
      uint64_t type_id, const char* name, size_t size, size_t align);
  void (*set_error)(const char* message);
  LMFlowStatus (*register_kernel_v5)(
      const char* name, const LMFlowKernelV5Table* vt, void* factory,
      LMFlowKernelLanguage language);
  uint32_t (*core_abi_v5)(void);
} LMFlowKernelPluginApiV3;

LMFLOW_PLUGIN_EXPORT uint32_t lmflow_kernel_plugin_abi_version(void);
LMFLOW_PLUGIN_EXPORT LMFlowStatus lmflow_kernel_plugin_register(
    const LMFlowKernelPluginApi* api);

#ifdef __cplusplus
}
#endif

#endif /* LMFLOW_PLUGIN_H_ */
