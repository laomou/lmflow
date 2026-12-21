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

namespace {

using AbiVersionFn = uint32_t (*)(void);
using RegisterFn = LMFlowStatus (*)(const LMFlowKernelPluginApi *);

void Require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

void *OpenPlugin(const std::string &path) {
#if defined(_WIN32)
  HMODULE handle = LoadLibraryA(path.c_str());
  Require(handle != nullptr, "LoadLibraryA failed for " + path);
  return reinterpret_cast<void *>(handle);
#else
  void *handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    const char *error = dlerror();
    throw std::runtime_error("dlopen failed for " + path + ": " +
                             (error != nullptr ? error : "unknown error"));
  }
  return handle;
#endif
}

void *FindSymbol(void *handle, const char *name) {
#if defined(_WIN32)
  return reinterpret_cast<void *>(
      GetProcAddress(reinterpret_cast<HMODULE>(handle), name));
#else
  return dlsym(handle, name);
#endif
}

// This deliberately mirrors the production process-lifetime manager: successful
// and failed handles stay resident, so no registry entry can ever retain a
// pointer into an unloaded DSO.
std::vector<void *> &RetainedLibraries() {
  static std::vector<void *> libraries;
  return libraries;
}

std::string g_plugin_error;

void CapturePluginError(const char *message) {
  if (message)
    g_plugin_error = message;
}

struct StagedKernel {
  std::string name;
  const LMFlowKernelVTable *vtable;
  void *factory;
  LMFlowKernelLanguage language;
};

struct StagedType {
  uint64_t id;
  std::string name;
  size_t size;
  size_t align;
};

struct Staging {
  std::vector<StagedKernel> kernels;
  std::vector<StagedType> types;
};

thread_local Staging *g_active_staging = nullptr;

LMFlowStatus RegisterKernelCallback(const char *name,
                                    const LMFlowKernelVTable *vtable,
                                    void *factory,
                                    LMFlowKernelLanguage language) {
  auto *staging = g_active_staging;
  if (!staging || !name || !vtable)
    return LMFLOW_ERR_INVALID_ARG;
  staging->kernels.push_back({name, vtable, factory, language});
  return LMFLOW_OK;
}

LMFlowStatus RegisterTypeCallback(uint64_t id, const char *name, size_t size,
                                  size_t align) {
  auto *staging = g_active_staging;
  if (!staging || !name)
    return LMFLOW_ERR_INVALID_ARG;
  staging->types.push_back({id, name, size, align});
  return LMFLOW_OK;
}

void RetainLibrary(const std::string &path, Staging *staging) {
  g_active_staging = staging;
  void *handle = OpenPlugin(path);
  RetainedLibraries().push_back(
      handle); // retained before symbol/ABI checks or registration

  auto abi_version = reinterpret_cast<AbiVersionFn>(
      FindSymbol(handle, "lmflow_kernel_plugin_abi_version"));
  Require(abi_version, "missing plugin ABI entry point in " + path);
  Require(abi_version() == LMFLOW_KERNEL_PLUGIN_ABI_VERSION,
          "ABI mismatch in " + path);
  auto core_abi_version = reinterpret_cast<AbiVersionFn>(
      FindSymbol(handle, "lmflow_kernel_plugin_core_abi_version"));
  Require(core_abi_version, "missing plugin core ABI entry point in " + path);
  Require(core_abi_version() == LMFLOW_ABI_VERSION,
          "core ABI mismatch in " + path);
  auto register_fn = reinterpret_cast<RegisterFn>(
      FindSymbol(handle, "lmflow_kernel_plugin_register"));
  Require(register_fn, "missing plugin register entry point in " + path);

  g_plugin_error.clear();
  LMFlowKernelPluginApi api{};
  api.struct_size = sizeof(api);
  api.abi_version = LMFLOW_KERNEL_PLUGIN_ABI_VERSION;
  api.register_kernel = RegisterKernelCallback;
  api.register_type = RegisterTypeCallback;
  api.set_error = CapturePluginError;
  api.core_abi_version = &lmflow_abi_version;
  const LMFlowStatus status = register_fn(&api);
  g_active_staging = nullptr;
  Require(status == LMFLOW_OK,
          "registration callback failed for " + path + ": " +
              (g_plugin_error.empty() ? lmflow_last_error() : g_plugin_error));
}

bool LoadPluginBatch(const std::vector<std::string> &paths,
                     std::string *error) {
  Staging staging;
  try {
    for (const auto &path : paths)
      RetainLibrary(path, &staging);
  } catch (const std::exception &exception) {
    if (error)
      *error = exception.what();
    return false;
  }

  std::vector<LMFlowKernelRegistration> kernels;
  kernels.reserve(staging.kernels.size());
  for (const auto &staged : staging.kernels) {
    kernels.push_back({staged.name.c_str(), staged.vtable, staged.factory,
                       static_cast<uint32_t>(staged.language)});
  }
  std::vector<LMFlowTypeRegistration> types;
  types.reserve(staging.types.size());
  for (const auto &staged : staging.types) {
    types.push_back(
        {staged.id, staged.name.c_str(), staged.size, staged.align});
  }

  const LMFlowStatus status = lmflow_register_plugin_batch(
      kernels.data(), static_cast<size_t>(kernels.size()), types.data(),
      static_cast<size_t>(types.size()));
  if (status != LMFLOW_OK && error)
    *error = lmflow_last_error();
  return status == LMFLOW_OK;
}

void ExpectAbsent(const char *type_name, const char *kernel_name) {
  const uint64_t type_id = lmflow_type_id(type_name);
  Require(lmflow_type_size(type_id) == 0,
          std::string(type_name) + " must have no layout");
  Require(lmflow_kernel_runner_new(kernel_name, 1, 0) == nullptr,
          std::string(kernel_name) + " must not be published");
}

LMFlowStatus RunSingleNodeGraph(const std::string &kernel_name) {
  const std::string yaml = "input_ports: [in]\n"
                           "nodes:\n"
                           "  - name: n\n"
                           "    kernel: " +
                           kernel_name +
                           "\n"
                           "    input_ports: [in]\n";
  LMFlowGraph *graph = lmflow_graph_new();
  Require(graph != nullptr, "lmflow_graph_new failed");
  LMFlowStatus status = lmflow_graph_init_from_yaml(graph, yaml.c_str());
  if (status == LMFLOW_OK)
    status = lmflow_graph_start(graph);
  if (status == LMFLOW_OK) {
    status =
        lmflow_graph_add_packet(graph, "in", lmflow_packet_from_i64(42, 0));
  }
  lmflow_graph_close_all_inputs(graph);
  const LMFlowStatus wait_status = lmflow_graph_wait_done(graph);
  lmflow_graph_free(graph);
  return status == LMFLOW_OK ? wait_status : status;
}

void ExpectRuns(const char *kernel_name) {
  const LMFlowStatus status = RunSingleNodeGraph(kernel_name);
  Require(status == LMFLOW_OK,
          std::string(kernel_name) + " must execute: " + lmflow_last_error());
}

} // namespace

int main(int argc, char **argv) {
  try {
    Require(argc == 5,
            "usage: plugin_batch_test <tx_valid> <tx_valid_b> <partial_fail> "
            "<core_mismatch>");
    const std::string tx_valid = argv[1];
    const std::string tx_valid_b = argv[2];
    const std::string partial_fail = argv[3];
    const std::string core_mismatch = argv[4];
    std::string error;

    // Plugin ABI 3 is shared by core ABI v5 and v6. The loader must reject the
    // legacy core requirement before register (which deliberately returns OK).
    Require(!LoadPluginBatch({core_mismatch}, &error),
            "core ABI v5 plugin must be rejected before registration");
    Require(error.find("core ABI mismatch") != std::string::npos,
            "unexpected core ABI diagnostic: " + error);

    // A callback-level duplicate forces atomic batch validation to fail after
    // callbacks staged a type and two same-named kernels. Nothing may leak from
    // the failed DSO.
    Require(!LoadPluginBatch({partial_fail}, &error),
            "duplicate-kernel batch must fail validation: " + error);
    ExpectAbsent("lmflow.test.plugin.partial_type", "PluginPartialFirst");

    // Trigger B: the first plugin stages valid registrations, then the second
    // plugin fails. The whole batch must be rolled back, including
    // registrations staged by the earlier plugin.
    Require(!LoadPluginBatch({tx_valid, partial_fail}, &error),
            "batch containing a later duplicate must fail");
    ExpectAbsent("lmflow.test.plugin.tx_valid_type", "PluginTxValid");
    ExpectAbsent("lmflow.test.plugin.partial_type", "PluginPartialFirst");

    // Recovery: a valid load after failed batches publishes normally and
    // executes real DSO code.
    Require(LoadPluginBatch({tx_valid}, &error),
            "valid recovery batch failed: " + error);
    Require(lmflow_type_size(
                lmflow_type_id("lmflow.test.plugin.tx_valid_type")) == 16,
            "recovery custom type must be published");
    ExpectRuns("PluginTxValid");

    // A later failed batch must not disturb an already committed plugin. The
    // later valid plugin recovers and both remain runnable, proving resident
    // vtables survive subsequent failures.
    Require(!LoadPluginBatch({tx_valid_b, partial_fail}, &error),
            "later failing batch must fail");
    ExpectAbsent("lmflow.test.plugin.tx_valid_b_type", "PluginTxValidB");
    ExpectAbsent("lmflow.test.plugin.partial_type", "PluginPartialFirst");
    ExpectRuns("PluginTxValid");

    Require(LoadPluginBatch({tx_valid_b}, &error),
            "later recovery batch failed: " + error);
    Require(lmflow_type_size(
                lmflow_type_id("lmflow.test.plugin.tx_valid_b_type")) == 16,
            "later recovery custom type must be published");
    ExpectRuns("PluginTxValid");
    ExpectRuns("PluginTxValidB");

    std::cout << "plugin batch rollback/recovery/lifetime test passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "plugin_batch_test: " << error.what() << '\n';
    return 1;
  }
}
