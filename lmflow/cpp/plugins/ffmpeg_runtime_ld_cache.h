// ffmpeg_runtime_ld_cache.h — bounded glibc ld.so.cache lookup for pre-load validation.
#ifndef LMFLOW_CPP_PLUGINS_FFMPEG_RUNTIME_LD_CACHE_H_
#define LMFLOW_CPP_PLUGINS_FFMPEG_RUNTIME_LD_CACHE_H_

#if defined(__linux__)
#include <features.h>
#endif

#if defined(__linux__) && defined(__GLIBC__)

#include <string>

namespace lmflow::ffmpeg_runtime::detail {

// Resolve NAME through the glibc loader cache without loading the library. The
// returned path is copied before the cache mapping is released. Missing,
// malformed, or unsupported cache data returns false.
bool FindLibraryInLoaderCache(const std::string& name,
                              const std::string& cache_path,
                              std::string* path);

}  // namespace lmflow::ffmpeg_runtime::detail

#endif

#endif
