#ifndef LMFLOW_PYTHON_SRC_KERNEL_PLUGIN_H_
#define LMFLOW_PYTHON_SRC_KERNEL_PLUGIN_H_

#include <string>

namespace lmflow {

// Loads the required bundled base/image plugin and then the optional FFmpeg
// audio/video plugins from directory. The operation is idempotent. Successfully
// registered plugin handles are kept for the lifetime of the process because
// their kernel vtables remain in use. Throws std::runtime_error if the required
// base plugin cannot be loaded; optional FFmpeg failures are reported separately.
void LoadKernelPlugins(const std::string& directory, bool load_ffmpeg);
// Loads a single out-of-tree Plugin ABI v3 / Core ABI v6 shared library.
// Canonical paths already loaded in this process are ignored idempotently.
// On POSIX, promotes the already-mapped host liblmflow_core DSO to RTLD_GLOBAL
// before dlopen() so plugins built against lmflow::plugin (unresolved lmflow_*
// symbols) load unchanged under Python as well as the CLI.
// Throws std::runtime_error on missing file, ABI mismatch, or registration
// failure while leaving core registries unchanged.
void LoadPlugin(const std::string& path);
bool HasFfmpegKernels();
std::string FfmpegKernelLoadError();

}  // namespace lmflow

#endif  // LMFLOW_PYTHON_SRC_KERNEL_PLUGIN_H_
