#include "lmflow/flow.h"
#include "lmflow/plugin.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

extern "C" {
LMFlowStatus lmflow_internal_plugin_tx_begin(void);
LMFlowStatus lmflow_internal_plugin_tx_commit(uint64_t* out_owner_id);
void lmflow_internal_plugin_tx_abort(void);
size_t lmflow_internal_unregister_kernel_owner(uint64_t owner_id);
}

namespace {

using AbiVersionFn = uint32_t (*)(void);
using RegisterFn = LMFlowStatus (*)(const LMFlowKernelPluginApi*);

void Require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

void* OpenPlugin(const std::string& path) {
#if defined(_WIN32)
  HMODULE handle = LoadLibraryA(path.c_str());
  Require(handle != nullptr, "LoadLibraryA failed for " + path);
  return reinterpret_cast<void*>(handle);
#else
  void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    // dlerror() returns and clears the pending error; read it exactly once.
    const char* error = dlerror();
    throw std::runtime_error("dlopen failed for " + path + ": " +
                             (error != nullptr ? error : "unknown error"));
  }
  return handle;
#endif
}

void* FindSymbol(void* handle, const char* name) {
#if defined(_WIN32)
  return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(handle), name));
#else
  return dlsym(handle, name);
#endif
}

void ClosePlugin(void* handle) {
  if (!handle) return;
#if defined(_WIN32)
  FreeLibrary(reinterpret_cast<HMODULE>(handle));
#else
  dlclose(handle);
#endif
}

std::string g_plugin_error;

void CapturePluginError(const char* message) {
  if (message) g_plugin_error = message;
}

LMFlowStatus RegisterKernelCallback(const char* name, const LMFlowKernelVTable* vt, void* factory,
                                    LMFlowKernelLanguage language) {
  return lmflow_register_kernel_with_language(name, vt, factory, language);
}

LMFlowStatus RegisterTypeCallback(uint64_t type_id, const char* name, size_t size, size_t align) {
  return lmflow_register_type_descriptor(type_id, name, size, align);
}

struct LoadedBatch {
  uint64_t owner_id = 0;
  std::vector<void*> handles;

  void Unload() {
    if (owner_id != 0) {
      lmflow_internal_unregister_kernel_owner(owner_id);
      owner_id = 0;
    }
    while (!handles.empty()) {
      ClosePlugin(handles.back());
      handles.pop_back();
    }
  }

  ~LoadedBatch() { Unload(); }
};

bool LoadPluginBatch(const std::vector<std::string>& paths, LoadedBatch* out, std::string* err) {
  Require(lmflow_internal_plugin_tx_begin() == LMFLOW_OK, "tx_begin must succeed");
  std::vector<void*> handles;
  auto abort_and_unload = [&](const std::string& reason) {
    lmflow_internal_plugin_tx_abort();
    while (!handles.empty()) {
      ClosePlugin(handles.back());
      handles.pop_back();
    }
    if (err) *err = reason;
    return false;
  };

  for (const auto& path : paths) {
    void* handle = OpenPlugin(path);
    handles.push_back(handle);
    auto abi_version =
        reinterpret_cast<AbiVersionFn>(FindSymbol(handle, "lmflow_kernel_plugin_abi_version"));
    auto register_fn =
        reinterpret_cast<RegisterFn>(FindSymbol(handle, "lmflow_kernel_plugin_register"));
    if (!abi_version || !register_fn) {
      return abort_and_unload("missing plugin entry points in " + path);
    }
    if (abi_version() != LMFLOW_KERNEL_PLUGIN_ABI_VERSION) {
      return abort_and_unload("ABI mismatch in " + path);
    }
    g_plugin_error.clear();
    LMFlowKernelPluginApi api{};
    api.struct_size = sizeof(api);
    api.abi_version = LMFLOW_KERNEL_PLUGIN_ABI_VERSION;
    api.register_kernel = RegisterKernelCallback;
    api.register_type = RegisterTypeCallback;
    api.set_error = CapturePluginError;
    const LMFlowStatus status = register_fn(&api);
    if (status != LMFLOW_OK) {
      return abort_and_unload(!g_plugin_error.empty() ? g_plugin_error : lmflow_last_error());
    }
  }

  uint64_t owner_id = 0;
  const LMFlowStatus commit_status = lmflow_internal_plugin_tx_commit(&owner_id);
  if (commit_status != LMFLOW_OK) {
    while (!handles.empty()) {
      ClosePlugin(handles.back());
      handles.pop_back();
    }
    if (err) *err = lmflow_last_error();
    return false;
  }

  out->owner_id = owner_id;
  out->handles = std::move(handles);
  return true;
}

LMFlowStatus RunSingleNodeGraph(const std::string& kernel_name) {
  const std::string yaml =
      "input_ports: [in]\n"
      "nodes:\n"
      "  - name: n\n"
      "    kernel: " +
      kernel_name +
      "\n"
      "    input_ports: [in]\n";
  LMFlowGraph* g = lmflow_graph_new();
  Require(g != nullptr, "lmflow_graph_new failed");
  LMFlowStatus status = lmflow_graph_init_from_yaml(g, yaml.c_str());
  if (status != LMFLOW_OK) {
    lmflow_graph_free(g);
    return status;
  }
  status = lmflow_graph_start(g);
  if (status != LMFLOW_OK) {
    lmflow_graph_free(g);
    return status;
  }
  status = lmflow_graph_add_packet(g, "in", lmflow_packet_from_i64(42, 0));
  lmflow_graph_close_all_inputs(g);
  const LMFlowStatus wait_status = lmflow_graph_wait_done(g);
  lmflow_graph_free(g);
  return status == LMFLOW_OK ? wait_status : status;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Require(argc == 4, "usage: plugin_transaction_test <tx_valid> <tx_valid_b> <partial_fail>");
    const std::string tx_valid = argv[1];
    const std::string tx_valid_b = argv[2];
    const std::string partial_fail = argv[3];

    const uint64_t partial_type_id = lmflow_type_id("lmflow.test.plugin.partial_type");
    const uint64_t valid_type_id = lmflow_type_id("lmflow.test.plugin.tx_valid_type");
    const uint64_t valid_b_type_id = lmflow_type_id("lmflow.test.plugin.tx_valid_b_type");

    // Trigger A: single plugin registers a custom type and 1st kernel, then fails on 2nd kernel.
    {
      LoadedBatch batch;
      std::string err;
      Require(!LoadPluginBatch({partial_fail}, &batch, &err),
              "Trigger A plugin must fail registration");
      Require(lmflow_type_size(partial_type_id) == 0,
              "Trigger A custom type must not remain registered after rollback");
      Require(RunSingleNodeGraph("PluginPartialFirst") != LMFLOW_OK,
              "Trigger A first kernel must not remain in registry after library unload");
    }

    // Trigger B (within a single batch): earlier valid plugin succeeded before later plugin failed.
    {
      LoadedBatch batch;
      std::string err;
      Require(!LoadPluginBatch({tx_valid, partial_fail}, &batch, &err),
              "Trigger B batch must fail when second plugin fails");
      Require(lmflow_type_size(valid_type_id) == 0,
              "Trigger B earlier plugin type must be rolled back on batch failure");
      Require(RunSingleNodeGraph("PluginTxValid") != LMFLOW_OK,
              "Trigger B earlier plugin kernel must not remain in registry after unload");
    }

    // Trigger B (across loads): previously committed plugin survives a later failed load,
    // and a subsequent valid plugin load recovers cleanly.
    {
      LoadedBatch first;
      std::string err;
      Require(LoadPluginBatch({tx_valid}, &first, &err),
              "initial valid plugin load failed: " + err);
      Require(lmflow_type_size(valid_type_id) == 16,
              "valid plugin custom type must be published on commit");
      Require(RunSingleNodeGraph("PluginTxValid") == LMFLOW_OK,
              "initial valid plugin kernel must execute");

      // Failed second load must not invalidate `first` or leak any partial registrations.
      LoadedBatch failed_second;
      Require(!LoadPluginBatch({tx_valid_b, partial_fail}, &failed_second, &err),
              "later failing batch must return error");
      Require(lmflow_type_size(valid_b_type_id) == 0,
              "failed later batch must not publish custom types");
      Require(RunSingleNodeGraph("PluginTxValidB") != LMFLOW_OK,
              "failed later batch must not publish kernels");
      Require(RunSingleNodeGraph("PluginPartialFirst") != LMFLOW_OK,
              "failed later plugin must not publish partial kernels");

      // Previously loaded plugin remains valid and runnable (no unloaded vtables).
      Require(RunSingleNodeGraph("PluginTxValid") == LMFLOW_OK,
              "previously committed plugin must remain valid after later failed load");

      // Subsequent valid load succeeds cleanly and runs alongside the first plugin.
      LoadedBatch recovered;
      Require(LoadPluginBatch({tx_valid_b}, &recovered, &err),
              "subsequent valid plugin load after failure must succeed: " + err);
      Require(lmflow_type_size(valid_b_type_id) == 16,
              "recovered plugin custom type must be registered");
      Require(RunSingleNodeGraph("PluginTxValidB") == LMFLOW_OK,
              "recovered plugin kernel must execute");
      Require(RunSingleNodeGraph("PluginTxValid") == LMFLOW_OK,
              "previously loaded plugin must still execute after recovery load");

      // Unregistering and unloading `recovered` removes only its kernel.
      recovered.Unload();
      Require(RunSingleNodeGraph("PluginTxValidB") != LMFLOW_OK,
              "unloaded plugin kernel must be unregistered");
      Require(RunSingleNodeGraph("PluginTxValid") == LMFLOW_OK,
              "remaining plugin kernel must still execute");

      first.Unload();
      Require(RunSingleNodeGraph("PluginTxValid") != LMFLOW_OK,
              "first plugin kernel must be unregistered after unload");
    }

    std::cout << "plugin_transaction_test passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "plugin_transaction_test failed: " << error.what() << '\n';
    return 1;
  }
}
