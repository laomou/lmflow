#ifndef LMFLOW_FFMPEG_RUNTIME_ELF_H_
#define LMFLOW_FFMPEG_RUNTIME_ELF_H_

#if defined(__linux__)
#include <features.h>
#endif

#include <string>

namespace lmflow::ffmpeg_runtime::detail {

#if defined(__linux__) && defined(__GLIBC__)
// Validate the ELF metadata and every dynamically interposable export before
// the selected library is passed to dlopen. This is deliberately file-based:
// doing the same check after dlopen is too late because constructors have
// already run.
bool ValidateElfLibrary(const std::string& path,
                        const std::string& expected_soname, std::string* error);
#endif  // defined(__linux__) && defined(__GLIBC__)

}  // namespace lmflow::ffmpeg_runtime::detail

#endif  // LMFLOW_FFMPEG_RUNTIME_ELF_H_
