#include "kernel_plugin.h"

#include "lmflow/flow.h"

#include <mutex>
#include <stdexcept>
#include <string>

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

std::mutex g_mutex;
bool g_attempted = false;
bool g_base_loaded = false;
bool g_plugin_loaded[kPluginCount] = {false, false, false};
std::string g_base_error;
std::string g_ffmpeg_error;

void AppendFfmpegError(const std::string& message) {
  if (message.empty()) return;
  if (!g_ffmpeg_error.empty()) g_ffmpeg_error += "; ";
  g_ffmpeg_error += message;
}

std::string LastCoreErrorOr(const std::string& fallback) {
  const char* err = lmflow_last_error();
  if (err != nullptr && err[0] != '\0') return std::string(err);
  return fallback;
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

  for (size_t i = 0; i < kPluginCount; ++i) {
    const PluginSpec& spec = kPlugins[i];
    if (spec.optional && !load_ffmpeg) continue;

    const std::string plugin_directory =
        spec.optional ? directory + "/kernels" : directory;
    const std::string path = plugin_directory + "/" + spec.filename;
    // Bundled Python plugins rely on standard Windows DLL search order so dependencies
    // staged alongside the package or registered via os.add_dll_directory() resolve.
    if (lmflow_load_plugin_ex(path.c_str(), LMFLOW_LOAD_PLUGIN_USE_DEFAULT_SEARCH) != LMFLOW_OK) {
      const std::string plugin_error =
          LastCoreErrorOr("failed to load kernel plugin: " + path);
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

void LoadPlugin(const std::string& path) {
  if (lmflow_load_plugin(path.c_str()) != LMFLOW_OK) {
    throw std::runtime_error(LastCoreErrorOr("failed to load kernel plugin: " + path));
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
