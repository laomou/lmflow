#ifndef LMFLOW_PYTHON_SRC_KERNEL_PLUGIN_H_
#define LMFLOW_PYTHON_SRC_KERNEL_PLUGIN_H_

#include <string>

namespace lmflow {

// Loads the required bundled base/image plugin and then the optional FFmpeg
// audio/video plugins from directory via core lmflow_load_plugin_ex(). The
// operation is idempotent; loaded DSO handles are retained by the core host
// for process lifetime. Throws std::runtime_error if the required base plugin
// cannot be loaded; optional FFmpeg failures are reported separately.
void LoadKernelPlugins(const std::string& directory, bool load_ffmpeg);
// Loads a single out-of-tree Plugin ABI v3 / Core ABI v6 shared library via
// core lmflow_load_plugin(). Canonical paths already loaded in this process
// are ignored idempotently; throws std::runtime_error on failure while leaving
// core registries unchanged.
void LoadPlugin(const std::string& path);
bool HasFfmpegKernels();
std::string FfmpegKernelLoadError();

}  // namespace lmflow

#endif  // LMFLOW_PYTHON_SRC_KERNEL_PLUGIN_H_
