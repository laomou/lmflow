#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "kernel_plugin.h"

#include "lmflow/plugin.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace lmflow {
namespace {

struct PluginSpec {
  const char* filename;
  bool optional;
};

#if defined(_WIN32)
constexpr PluginSpec kPlugins[] = {
    {"lmflow_cpp_plugin.dll", false},
    {"lmflow_ffmpeg_audio_plugin.dll", true},
    {"lmflow_ffmpeg_video_plugin.dll", true},
};
#elif defined(__APPLE__)
constexpr PluginSpec kPlugins[] = {
    {"liblmflow_cpp_plugin.dylib", false},
    {"liblmflow_ffmpeg_audio_plugin.dylib", true},
    {"liblmflow_ffmpeg_video_plugin.dylib", true},
};
#else
constexpr PluginSpec kPlugins[] = {
    {"liblmflow_cpp_plugin.so", false},
    {"liblmflow_ffmpeg_audio_plugin.so", true},
    {"liblmflow_ffmpeg_video_plugin.so", true},
};
#endif
constexpr size_t kPluginCount = sizeof(kPlugins) / sizeof(kPlugins[0]);

// Owns plugin DSOs for the lifetime of the process. The core registry stores raw
// callbacks/factory pointers, so handles are retained immediately after dlopen succeeds.
class PluginManager {
 public:
  void Retain(void* handle) {
    if (handle != nullptr) handles_.push_back(handle);
  }

 private:
  // Intentionally no dlclose/FreeLibrary in the destructor: process teardown reclaims
  // mappings after no further graph execution is possible.
  std::vector<void*> handles_;
};

std::mutex g_mutex;
PluginManager g_plugin_manager;
bool g_attempted = false;
bool g_base_loaded = false;
bool g_plugin_loaded[kPluginCount] = {};
std::string g_base_error;
std::string g_ffmpeg_error;
std::unordered_set<std::string> g_loaded_canonical_paths;
thread_local std::string tls_plugin_error;

void SetErrorCallback(const char* message);

struct StagedKernel {
  std::string name;
  LMFlowKernelVTable vtable;
  void* factory;
  uint32_t language;
};

struct StagedType {
  uint64_t type_id;
  std::string name;
  size_t size;
  size_t align;
};

struct StagedHooks {
  std::string name;
  LMFlowKernelHooks hooks;
};

thread_local std::vector<StagedKernel>* tls_staged_kernels = nullptr;
thread_local std::vector<StagedType>* tls_staged_types = nullptr;
thread_local std::vector<StagedHooks>* tls_staged_hooks = nullptr;

struct StagingScope {
  ~StagingScope() {
    tls_staged_kernels = nullptr;
    tls_staged_types = nullptr;
    tls_staged_hooks = nullptr;
  }
};

LMFlowStatus RegisterKernelCallback(const char* name,
                                    const LMFlowKernelVTable* vt,
                                    void* factory,
                                    LMFlowKernelLanguage language) {
  if (name == nullptr || vt == nullptr || tls_staged_kernels == nullptr) {
    SetErrorCallback("kernel registration called outside an active plugin load or received null");
    return LMFLOW_ERR_INVALID_ARG;
  }
  try {
    tls_staged_kernels->push_back(
        StagedKernel{name, *vt, factory, static_cast<uint32_t>(language)});
    return LMFLOW_OK;
  } catch (const std::exception& error) {
    SetErrorCallback(error.what());
    return LMFLOW_ERR_INVALID_ARG;
  } catch (...) {
    SetErrorCallback("failed to stage kernel registration");
    return LMFLOW_ERR_INVALID_ARG;
  }
}

LMFlowStatus RegisterTypeCallback(uint64_t type_id, const char* name,
                                  size_t size, size_t align) {
  if (name == nullptr || tls_staged_types == nullptr) {
    SetErrorCallback("type registration called outside an active plugin load or received null");
    return LMFLOW_ERR_INVALID_ARG;
  }
  try {
    tls_staged_types->push_back(StagedType{type_id, name, size, align});
    return LMFLOW_OK;
  } catch (const std::exception& error) {
    SetErrorCallback(error.what());
    return LMFLOW_ERR_INVALID_ARG;
  } catch (...) {
    SetErrorCallback("failed to stage type registration");
    return LMFLOW_ERR_INVALID_ARG;
  }
}

LMFlowStatus RegisterKernelHooksCallback(const char* name,
                                         const LMFlowKernelHooks* hooks) {
  if (name == nullptr || name[0] == '\0' || hooks == nullptr || tls_staged_hooks == nullptr) {
    SetErrorCallback(
        "kernel hooks registration called outside an active plugin load or received null/empty name");
    return LMFLOW_ERR_INVALID_ARG;
  }
  constexpr size_t kMinSize =
      offsetof(LMFlowKernelHooks, on_options_updated) +
      sizeof(LMFlowKernelHooks::on_options_updated);
  if (hooks->struct_size < kMinSize) {
    SetErrorCallback("LMFlowKernelHooks.struct_size is too small");
    return LMFLOW_ERR_ABI;
  }
  const size_t copy_len = std::min<size_t>(hooks->struct_size, sizeof(LMFlowKernelHooks));
  LMFlowKernelHooks copied{};
  std::memcpy(&copied, hooks, copy_len);
  copied.struct_size = static_cast<uint32_t>(copy_len);
  try {
    tls_staged_hooks->push_back(StagedHooks{name, copied});
    return LMFLOW_OK;
  } catch (const std::exception& error) {
    SetErrorCallback(error.what());
    return LMFLOW_ERR_INVALID_ARG;
  } catch (...) {
    SetErrorCallback("failed to stage kernel hooks registration");
    return LMFLOW_ERR_INVALID_ARG;
  }
}

void SetErrorCallback(const char* message) {
  tls_plugin_error = message == nullptr ? "" : message;
}

#ifdef _WIN32
bool Utf8ToWide(const std::string& input, std::wstring* output) {
  const int wide_length = MultiByteToWideChar(
      CP_UTF8, 0, input.c_str(), -1, nullptr, 0);
  if (wide_length <= 0) return false;
  std::wstring wide(static_cast<size_t>(wide_length), L'\0');
  if (MultiByteToWideChar(CP_UTF8, 0, input.c_str(), -1, wide.data(),
                          wide_length) == 0) {
    return false;
  }
  if (!wide.empty() && wide.back() == L'\0') wide.pop_back();
  *output = std::move(wide);
  return true;
}

bool WideToUtf8(const std::wstring& input, std::string* output) {
  if (input.empty()) {
    output->clear();
    return true;
  }
  const int utf8_length = WideCharToMultiByte(
      CP_UTF8, 0, input.c_str(), static_cast<int>(input.size()), nullptr, 0,
      nullptr, nullptr);
  if (utf8_length <= 0) return false;
  std::string utf8(static_cast<size_t>(utf8_length), '\0');
  if (WideCharToMultiByte(CP_UTF8, 0, input.c_str(),
                          static_cast<int>(input.size()), utf8.data(),
                          utf8_length, nullptr, nullptr) == 0) {
    return false;
  }
  *output = std::move(utf8);
  return true;
}
#endif

bool TryCanonicalPath(const std::string& path, std::string* canonical_out,
                      std::string* error_out) {
  std::filesystem::path fs_path;
#ifdef _WIN32
  std::wstring wide;
  if (!Utf8ToWide(path, &wide)) {
    if (error_out != nullptr) {
      *error_out = "could not convert plugin path to UTF-16: " + path;
    }
    return false;
  }
  fs_path = std::filesystem::path(wide);
#else
  fs_path = std::filesystem::path(path);
#endif
  std::error_code ec;
  const std::filesystem::path canonical = std::filesystem::canonical(fs_path, ec);
  if (ec) {
    if (error_out != nullptr) {
      *error_out = "cannot resolve kernel plugin " + path + ": " + ec.message();
    }
    return false;
  }
#ifdef _WIN32
  if (!WideToUtf8(canonical.wstring(), canonical_out)) {
    if (error_out != nullptr) {
      *error_out = "could not convert canonical plugin path to UTF-8: " + path;
    }
    return false;
  }
#else
  *canonical_out = canonical.string();
#endif
  return true;
}

#ifndef _WIN32
void PromoteCoreSymbolsToGlobalUnlocked() {
  static bool promoted = false;
  if (promoted) return;
  Dl_info info{};
  if (dladdr(reinterpret_cast<const void*>(&lmflow_abi_version), &info) != 0 &&
      info.dli_fname != nullptr && info.dli_fname[0] != '\0') {
    dlerror();
    // Promote the already-mapped host core DSO without loading a new library so
    // out-of-tree plugins built with lmflow::plugin (unresolved lmflow_* symbols)
    // resolve C ABI entry points identically under Python and the CLI. Retain the
    // handle for process lifetime so RTLD_GLOBAL is never demoted.
    void* core = dlopen(info.dli_fname, RTLD_NOW | RTLD_GLOBAL | RTLD_NOLOAD);
    if (core != nullptr) {
      g_plugin_manager.Retain(core);
      promoted = true;
    } else {
      dlerror();
    }
  }
}
#endif

void* OpenPlugin(const std::string& path, bool use_plugin_dir_search,
                 std::string* error) {
#ifdef _WIN32
  std::wstring wide_path;
  if (!Utf8ToWide(path, &wide_path)) {
    *error = "could not convert plugin path to UTF-16: " + path;
    return nullptr;
  }
  HMODULE handle =
      use_plugin_dir_search
          ? LoadLibraryExW(
                wide_path.c_str(), nullptr,
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)
          : LoadLibraryW(wide_path.c_str());
  if (handle == nullptr) {
    *error = "could not load " + path + " (Windows error " +
             std::to_string(GetLastError()) + ")";
    return nullptr;
  }
  return static_cast<void*>(handle);
#else
  (void)use_plugin_dir_search;
  dlerror();
  void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    const char* dl_error = dlerror();
    *error = "could not load " + path;
    if (dl_error != nullptr) {
      *error += ": ";
      *error += dl_error;
    }
  }
  return handle;
#endif
}

template <typename Function>
Function ResolvePluginSymbol(void* handle, const char* name,
                             const std::string& path, std::string* error) {
#ifdef _WIN32
  FARPROC symbol = GetProcAddress(static_cast<HMODULE>(handle), name);
  if (symbol == nullptr) {
    *error = path + " is missing required symbol " + name +
             " (Windows error " + std::to_string(GetLastError()) + ")";
    return nullptr;
  }
  return reinterpret_cast<Function>(symbol);
#else
  dlerror();
  void* symbol = dlsym(handle, name);
  const char* dl_error = dlerror();
  if (dl_error != nullptr || symbol == nullptr) {
    *error = path + " is missing required symbol " + name;
    if (dl_error != nullptr) {
      *error += ": ";
      *error += dl_error;
    }
    return nullptr;
  }
  return reinterpret_cast<Function>(symbol);
#endif
}

void AppendFfmpegError(const std::string& plugin_error) {
  if (!g_ffmpeg_error.empty()) g_ffmpeg_error += "; ";
  g_ffmpeg_error += plugin_error;
}

std::string RegistrationError(const std::string& path, LMFlowStatus status) {
  std::string message = path + " failed to register kernel plugin";
  if (!tls_plugin_error.empty()) {
    message += ": " + tls_plugin_error;
  } else {
    const char* core_error = lmflow_last_error();
    if (core_error != nullptr && core_error[0] != '\0') {
      message += ": ";
      message += core_error;
    } else {
      message += " (status " + std::to_string(status) + ")";
    }
  }
  return message;
}

LMFlowKernelPluginApi MakePluginApi() {
  LMFlowKernelPluginApi api{};
  api.struct_size = sizeof(api);
  api.abi_version = LMFLOW_KERNEL_PLUGIN_ABI_VERSION;
  api.register_kernel = &RegisterKernelCallback;
  api.register_type = &RegisterTypeCallback;
  api.set_error = &SetErrorCallback;
  api.core_abi_version = &lmflow_kernel_abi_version;
  api.register_kernel_hooks = &RegisterKernelHooksCallback;
  return api;
}

bool LoadAndRegisterPluginUnlocked(const std::string& path,
                                   const LMFlowKernelPluginApi& api,
                                   bool use_plugin_dir_search,
                                   std::string* plugin_error) {
  void* handle = OpenPlugin(path, use_plugin_dir_search, plugin_error);
  if (handle == nullptr) return false;
  // dlopen runs static constructors. Retain the DSO immediately so no constructor or ABI
  // probe can leave registry pointers into a library that a later error path unloads.
  g_plugin_manager.Retain(handle);

  using AbiFunction = uint32_t (*)();
  using RegisterFunction = LMFlowStatus (*)(const LMFlowKernelPluginApi*);
  AbiFunction abi_version = ResolvePluginSymbol<AbiFunction>(
      handle, "lmflow_kernel_plugin_abi_version", path, plugin_error);
  if (abi_version == nullptr) return false;
  if (abi_version() != LMFLOW_KERNEL_PLUGIN_ABI_VERSION) {
    *plugin_error = path + " has an incompatible LMFlow plugin ABI version";
    return false;
  }

  // Plugin ABI 3 is unchanged by the core ABI v6 break. Check the plugin's independent core
  // ABI declaration before resolving register so a v5 plugin cannot run registration or any
  // kernel callback in a v6 host.
  AbiFunction core_abi_version = ResolvePluginSymbol<AbiFunction>(
      handle, "lmflow_kernel_plugin_core_abi_version", path, plugin_error);
  if (core_abi_version == nullptr) return false;
  const uint32_t plugin_core_abi = core_abi_version();
  if (plugin_core_abi != LMFLOW_ABI_VERSION) {
    *plugin_error = path + " requires core ABI version " +
                    std::to_string(plugin_core_abi) +
                    ", incompatible with host core ABI version " +
                    std::to_string(LMFLOW_ABI_VERSION);
    return false;
  }

  RegisterFunction register_plugin = ResolvePluginSymbol<RegisterFunction>(
      handle, "lmflow_kernel_plugin_register", path, plugin_error);
  if (register_plugin == nullptr) return false;

  std::vector<StagedKernel> staged_kernels;
  std::vector<StagedType> staged_types;
  std::vector<StagedHooks> staged_hooks;
  tls_staged_kernels = &staged_kernels;
  tls_staged_types = &staged_types;
  tls_staged_hooks = &staged_hooks;
  tls_plugin_error.clear();
  LMFlowStatus register_status = LMFLOW_OK;
  {
    [[maybe_unused]] StagingScope staging_scope;
    try {
      register_status = register_plugin(&api);
    } catch (const std::exception& error) {
      SetErrorCallback(error.what());
      register_status = LMFLOW_ERR_KERNEL;
    } catch (...) {
      SetErrorCallback("plugin registration threw an unknown exception");
      register_status = LMFLOW_ERR_KERNEL;
    }
  }
  if (register_status != LMFLOW_OK) {
    *plugin_error = RegistrationError(path, register_status);
    // No registry mutation has happened yet. Keep the DSO resident conservatively in case
    // plugin registration code violated the callback-only contract.
    return false;
  }

  std::vector<LMFlowKernelRegistration> kernel_entries;
  kernel_entries.reserve(staged_kernels.size());
  for (const auto& entry : staged_kernels) {
    kernel_entries.push_back(LMFlowKernelRegistration{
        entry.name.c_str(), &entry.vtable, entry.factory, entry.language});
  }
  std::vector<LMFlowTypeRegistration> type_entries;
  type_entries.reserve(staged_types.size());
  for (const auto& entry : staged_types) {
    type_entries.push_back(
        LMFlowTypeRegistration{entry.type_id, entry.name.c_str(), entry.size, entry.align});
  }

  // Clear any plugin error text recorded during registration before committing the batch
  // so a batch failure reports lmflow_last_error() instead of a stale plugin message.
  tls_plugin_error.clear();
  std::vector<LMFlowKernelHooksRegistration> hook_entries;
  hook_entries.reserve(staged_hooks.size());
  for (const auto& entry : staged_hooks) {
    hook_entries.push_back(LMFlowKernelHooksRegistration{entry.name.c_str(), &entry.hooks});
  }

  // The process-wide PluginManager already owns this DSO before publication exposes callbacks.
  const LMFlowStatus batch_status = lmflow_register_plugin_batch_with_hooks(
      kernel_entries.data(), kernel_entries.size(), type_entries.data(), type_entries.size(),
      hook_entries.data(), hook_entries.size());
  if (batch_status != LMFLOW_OK) {
    *plugin_error = RegistrationError(path, batch_status);
    return false;
  }

  return true;
}

}  // namespace

void LoadKernelPlugins(const std::string& directory, bool load_ffmpeg) {
  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_attempted) {
    if (!g_base_loaded) throw std::runtime_error(g_base_error);
    return;
  }
  g_attempted = true;
  g_base_error.clear();
  g_ffmpeg_error.clear();

  const LMFlowKernelPluginApi api = MakePluginApi();

  for (size_t i = 0; i < kPluginCount; ++i) {
    const PluginSpec& spec = kPlugins[i];
    if (spec.optional && !load_ffmpeg) continue;

    const std::string plugin_directory =
        spec.optional ? directory + "/kernels" : directory;
    const std::string path = plugin_directory + "/" + spec.filename;
    std::string plugin_error;
    if (!LoadAndRegisterPluginUnlocked(path, api, /*use_plugin_dir_search=*/false,
                                       &plugin_error)) {
      if (spec.optional) {
        AppendFfmpegError(plugin_error);
        continue;
      }
      g_base_error = plugin_error;
      throw std::runtime_error(g_base_error);
    }

    std::string canonical;
    if (TryCanonicalPath(path, &canonical, nullptr)) {
      g_loaded_canonical_paths.insert(std::move(canonical));
    }
    g_plugin_loaded[i] = true;
    if (!spec.optional) g_base_loaded = true;
  }
}

void LoadPlugin(const std::string& path) {
  if (path.empty()) {
    throw std::runtime_error("kernel plugin path must not be empty");
  }

  std::filesystem::path fs_path;
#ifdef _WIN32
  std::wstring wide;
  if (!Utf8ToWide(path, &wide)) {
    throw std::runtime_error("could not convert plugin path to UTF-16: " + path);
  }
  fs_path = std::filesystem::path(wide);
#else
  fs_path = std::filesystem::path(path);
#endif

  std::error_code ec;
  if (!std::filesystem::exists(fs_path, ec)) {
    throw std::runtime_error("kernel plugin does not exist: " + path);
  }
  if (!std::filesystem::is_regular_file(fs_path, ec)) {
    throw std::runtime_error("kernel plugin path is not a regular file: " + path);
  }

  std::string canonical_path;
  std::string resolve_error;
  if (!TryCanonicalPath(path, &canonical_path, &resolve_error)) {
    throw std::runtime_error(resolve_error);
  }

  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_loaded_canonical_paths.find(canonical_path) != g_loaded_canonical_paths.end()) {
    return;
  }

#ifndef _WIN32
  PromoteCoreSymbolsToGlobalUnlocked();
#endif

  const LMFlowKernelPluginApi api = MakePluginApi();
  std::string plugin_error;
  if (!LoadAndRegisterPluginUnlocked(canonical_path, api,
                                     /*use_plugin_dir_search=*/true,
                                     &plugin_error)) {
    throw std::runtime_error(plugin_error);
  }

  g_loaded_canonical_paths.insert(std::move(canonical_path));
}

bool HasFfmpegKernels() {
  std::lock_guard<std::mutex> lock(g_mutex);
  for (size_t i = 0; i < kPluginCount; ++i) {
    if (kPlugins[i].optional && g_plugin_loaded[i]) return true;
  }
  return false;
}

std::string FfmpegKernelLoadError() {
  std::lock_guard<std::mutex> lock(g_mutex);
  return g_ffmpeg_error;
}

}  // namespace lmflow
