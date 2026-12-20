#include "lmflow/plugin.h"

#include <cstdint>

#ifndef LMFLOW_TX_PLUGIN_KERNEL_NAME
#define LMFLOW_TX_PLUGIN_KERNEL_NAME "PluginTxValid"
#endif

#ifndef LMFLOW_TX_PLUGIN_TYPE_NAME
#define LMFLOW_TX_PLUGIN_TYPE_NAME "lmflow.test.plugin.tx_valid_type"
#endif

namespace {

constexpr uint64_t Fnv1aTypeId(const char *name) {
  uint64_t h = 14695981039346656037ULL;
  for (const char *p = name; *p != '\0'; ++p) {
    h ^= static_cast<uint64_t>(static_cast<unsigned char>(*p));
    h *= 1099511628211ULL;
  }
  return h < 16 ? h + 16 : h;
}

struct TxValidState {
  uint32_t magic = 0x54585641u;
  int32_t calls = 0;
};

void *TxValidCreate(void * /*factory*/) { return new TxValidState(); }

LMFlowStatus TxValidInitialize(void *self, LMFlowContext * /*ctx*/) {
  auto *state = static_cast<TxValidState *>(self);
  return (state && state->magic == 0x54585641u) ? LMFLOW_OK : LMFLOW_ERR_KERNEL;
}

LMFlowStatus TxValidProcess(void *self, LMFlowContext * /*ctx*/) {
  auto *state = static_cast<TxValidState *>(self);
  if (!state || state->magic != 0x54585641u)
    return LMFLOW_ERR_KERNEL;
  ++state->calls;
  return LMFLOW_OK;
}

LMFlowStatus TxValidEndRun(void *self, LMFlowContext * /*ctx*/, uint32_t, const char *) {
  auto *state = static_cast<TxValidState *>(self);
  return (state && state->magic == 0x54585641u && state->calls > 0)
             ? LMFLOW_OK
             : LMFLOW_ERR_KERNEL;
}

void TxValidDestroy(void *self) { delete static_cast<TxValidState *>(self); }

constexpr LMFlowKernelVTable kTxValidVTable = {
    TxValidCreate, nullptr, TxValidInitialize, nullptr,
    TxValidProcess, TxValidEndRun, nullptr, TxValidDestroy};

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

  constexpr uint64_t kTypeId = Fnv1aTypeId(LMFLOW_TX_PLUGIN_TYPE_NAME);
  LMFlowStatus status =
      api->register_type(kTypeId, LMFLOW_TX_PLUGIN_TYPE_NAME, 16, 8);
  if (status != LMFLOW_OK)
    return status;

  return api->register_kernel(LMFLOW_TX_PLUGIN_KERNEL_NAME, &kTxValidVTable,
                              nullptr, LMFLOW_KERNEL_LANGUAGE_CPP);
}

} // extern "C"
