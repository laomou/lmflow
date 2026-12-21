#include "kernel_plugin.h"

#include "lmflow/plugin.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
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

thread_local std::vector<StagedKernel>* tls_staged_kernels = nullptr;
thread_local std::vector<StagedType>* tls_staged_types = nullptr;

struct StagingScope {
  ~StagingScope() {
    tls_staged_kernels = nullptr;
    tls_staged_types = nullptr;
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

void SetErrorCallback(const char* message) {
  tls_plugin_error = message == nullptr ? "" : message;
}

void* OpenPlugin(const std::string& path, std::string* error) {
#ifdef _WIN32
  const int wide_length = MultiByteToWideChar(
      CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
  if (wide_length <= 0) {
    *error = "could not convert plugin path to UTF-16: " + path;
    return nullptr;
  }
  std::vector<wchar_t> wide_path(static_cast<size_t>(wide_length));
  if (MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wide_path.data(),
                          wide_length) == 0) {
    *error = "could not convert plugin path to UTF-16: " + path;
    return nullptr;
  }
  HMODULE handle = LoadLibraryW(wide_path.data());
  if (handle == nullptr) {
    *error = "could not load " + path + " (Windows error " +
             std::to_string(GetLastError()) + ")";
    return nullptr;
  }
  return static_cast<void*>(handle);
#else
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

  LMFlowKernelPluginApi api{};
  api.struct_size = sizeof(api);
  api.abi_version = LMFLOW_KERNEL_PLUGIN_ABI_VERSION;
  api.register_kernel = &RegisterKernelCallback;
  api.register_type = &RegisterTypeCallback;
  api.set_error = &SetErrorCallback;
  api.core_abi_version = &lmflow_kernel_abi_version;

  for (size_t i = 0; i < kPluginCount; ++i) {
    const PluginSpec& spec = kPlugins[i];
    if (spec.optional && !load_ffmpeg) continue;

    const std::string plugin_directory =
        spec.optional ? directory + "/kernels" : directory;
    const std::string path = plugin_directory + "/" + spec.filename;
    std::string plugin_error;
    void* handle = OpenPlugin(path, &plugin_error);
    if (handle == nullptr) {
      if (spec.optional) {
        AppendFfmpegError(plugin_error);
        continue;
      }
      g_base_error = plugin_error;
      throw std::runtime_error(g_base_error);
    }
    // dlopen runs static constructors. Retain the DSO immediately so no constructor or ABI
    // probe can leave registry pointers into a library that a later error path unloads.
    g_plugin_manager.Retain(handle);

    using AbiFunction = uint32_t (*)();
    using RegisterFunction = LMFlowStatus (*)(const LMFlowKernelPluginApi*);
    AbiFunction abi_version = ResolvePluginSymbol<AbiFunction>(
        handle, "lmflow_kernel_plugin_abi_version", path, &plugin_error);
    if (abi_version == nullptr) {
      if (spec.optional) {
        AppendFfmpegError(plugin_error);
      } else {
        g_base_error = plugin_error;
      }
      if (!spec.optional) throw std::runtime_error(g_base_error);
      continue;
    }
    if (abi_version() != LMFLOW_KERNEL_PLUGIN_ABI_VERSION) {
      plugin_error = path + " has an incompatible LMFlow plugin ABI version";
      if (spec.optional) {
        AppendFfmpegError(plugin_error);
      } else {
        g_base_error = plugin_error;
      }

      if (!spec.optional) throw std::runtime_error(g_base_error);
      continue;
    }

    // Plugin ABI 3 is unchanged by the core ABI v6 break. Check the plugin's independent core
    // ABI declaration before resolving register so a v5 plugin cannot run registration or any
    // kernel callback in a v6 host.
    AbiFunction core_abi_version = ResolvePluginSymbol<AbiFunction>(
        handle, "lmflow_kernel_plugin_core_abi_version", path, &plugin_error);
    if (core_abi_version == nullptr) {
      if (spec.optional) {
        AppendFfmpegError(plugin_error);
      } else {
        g_base_error = plugin_error;
      }
      if (!spec.optional) throw std::runtime_error(g_base_error);
      continue;
    }
    const uint32_t plugin_core_abi = core_abi_version();
    if (plugin_core_abi != LMFLOW_ABI_VERSION) {
      plugin_error = path + " requires core ABI version " +
                     std::to_string(plugin_core_abi) +
                     ", incompatible with host core ABI version " +
                     std::to_string(LMFLOW_ABI_VERSION);
      if (spec.optional) {
        AppendFfmpegError(plugin_error);
      } else {
        g_base_error = plugin_error;
      }
      if (!spec.optional) throw std::runtime_error(g_base_error);
      continue;
    }

    RegisterFunction register_plugin = ResolvePluginSymbol<RegisterFunction>(
        handle, "lmflow_kernel_plugin_register", path, &plugin_error);
    if (register_plugin == nullptr) {
      if (spec.optional) {
        AppendFfmpegError(plugin_error);
      } else {
        g_base_error = plugin_error;
      }
      if (!spec.optional) throw std::runtime_error(g_base_error);
      continue;
    }

    std::vector<StagedKernel> staged_kernels;
    std::vector<StagedType> staged_types;
    tls_staged_kernels = &staged_kernels;
    tls_staged_types = &staged_types;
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
      plugin_error = RegistrationError(path, register_status);
      // No registry mutation has happened yet. Keep the DSO resident conservatively in case
      // plugin registration code violated the callback-only contract.
      if (spec.optional) {
        AppendFfmpegError(plugin_error);
        continue;
      }
      g_base_error = plugin_error;
      throw std::runtime_error(g_base_error);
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
    // The process-wide PluginManager already owns this DSO before publication exposes callbacks.
    const LMFlowStatus batch_status = lmflow_register_plugin_batch(
        kernel_entries.data(), kernel_entries.size(), type_entries.data(), type_entries.size());
    if (batch_status != LMFLOW_OK) {
      plugin_error = RegistrationError(path, batch_status);
      if (spec.optional) {
        AppendFfmpegError(plugin_error);
        continue;
      }
      g_base_error = plugin_error;
      throw std::runtime_error(g_base_error);
    }

    g_plugin_loaded[i] = true;
    if (!spec.optional) g_base_loaded = true;
  }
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
