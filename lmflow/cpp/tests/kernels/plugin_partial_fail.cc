#include "lmflow/plugin.h"

#include <cstdint>

namespace {

constexpr uint64_t Fnv1aTypeId(const char *name) {
  uint64_t h = 14695981039346656037ULL;
  for (const char *p = name; *p != '\0'; ++p) {
    h ^= static_cast<uint64_t>(static_cast<unsigned char>(*p));
    h *= 1099511628211ULL;
  }
  return h < 16 ? h + 16 : h;
}

constexpr const char *kPartialTypeName = "lmflow.test.plugin.partial_type";
constexpr uint64_t kPartialTypeId = Fnv1aTypeId(kPartialTypeName);

void *PartialCreate(void * /*factory*/) { return new int32_t(0x50415254); }

LMFlowStatus PartialProcess(void *self, LMFlowContext * /*ctx*/) {
  auto *marker = static_cast<int32_t *>(self);
  return (marker && *marker == 0x50415254) ? LMFLOW_OK : LMFLOW_ERR_KERNEL;
}

void PartialDestroy(void *self) { delete static_cast<int32_t *>(self); }

constexpr LMFlowKernelVTable kPartialVTable = {
    PartialCreate, nullptr, nullptr, nullptr, PartialProcess, nullptr, nullptr,
    PartialDestroy};

} // namespace

extern "C" {

LMFLOW_PLUGIN_EXPORT uint32_t lmflow_kernel_plugin_abi_version(void) {
  return LMFLOW_KERNEL_PLUGIN_ABI_VERSION;
}

LMFLOW_PLUGIN_EXPORT uint32_t lmflow_kernel_plugin_core_abi_version(void) {
  return LMFLOW_ABI_VERSION;
}

LMFLOW_PLUGIN_EXPORT LMFlowStatus
lmflow_kernel_plugin_register(const LMFlowKernelPluginApi *api) {
  if (!api || api->struct_size < sizeof(LMFlowKernelPluginApi) ||
      api->abi_version != LMFLOW_KERNEL_PLUGIN_ABI_VERSION ||
      !api->register_kernel || !api->register_type) {
    return LMFLOW_ERR_ABI;
  }

  LMFlowStatus status =
      api->register_type(kPartialTypeId, kPartialTypeName, 8, 8);
  if (status != LMFLOW_OK)
    return status;

  status = api->register_kernel("PluginPartialFirst", &kPartialVTable, nullptr,
                                LMFLOW_KERNEL_LANGUAGE_CPP);
  if (status != LMFLOW_OK)
    return status;

  // The host stages both callbacks successfully; atomic batch validation must
  // reject the duplicate name and roll back the custom type and both kernel
  // entries.
  return api->register_kernel("PluginPartialFirst", &kPartialVTable, nullptr,
                              LMFLOW_KERNEL_LANGUAGE_CPP);
}

} // extern "C"
