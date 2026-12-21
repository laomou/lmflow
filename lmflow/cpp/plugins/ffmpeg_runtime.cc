#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#ifndef LMFLOW_FFMPEG_RUNTIME_NO_ALIASES
#define LMFLOW_FFMPEG_RUNTIME_NO_ALIASES
#endif
#include "ffmpeg_runtime.hpp"
#include "ffmpeg_runtime_elf.h"
#include "ffmpeg_runtime_ld_cache.h"

#include <dlfcn.h>

#if defined(__GLIBC__)
#include <link.h>
#include <unistd.h>
#endif

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace lmflow::ffmpeg_runtime {
namespace {

struct LibrarySpec {
  const char* stem;
  const char* version_symbol;
  int expected_major;
};

constexpr LibrarySpec kLibraries[] = {
    {"libavutil", "avutil_version", LIBAVUTIL_VERSION_MAJOR},
    {"libswresample", "swresample_version", LIBSWRESAMPLE_VERSION_MAJOR},
    {"libswscale", "swscale_version", LIBSWSCALE_VERSION_MAJOR},
    {"libavcodec", "avcodec_version", LIBAVCODEC_VERSION_MAJOR},
    {"libavformat", "avformat_version", LIBAVFORMAT_VERSION_MAJOR},
    {"libavdevice", "avdevice_version", LIBAVDEVICE_VERSION_MAJOR},
};
constexpr size_t kLibraryCount = sizeof(kLibraries) / sizeof(kLibraries[0]);

std::mutex g_mutex;
bool g_loaded = false;
void* g_handles[kLibraryCount] = {};
thread_local std::string tls_error;

std::string LibraryName(const LibrarySpec& spec) {
#if defined(__APPLE__)
  return std::string(spec.stem) + "." + std::to_string(spec.expected_major) +
         ".dylib";
#else
  return std::string(spec.stem) + ".so." + std::to_string(spec.expected_major);
#endif
}

std::vector<std::string> SearchDirectories() {
  std::vector<std::string> dirs;
  if (const char* env = std::getenv("LMFLOW_FFMPEG_LIBRARY_DIR")) {
    std::istringstream stream(env);
    std::string item;
    while (std::getline(stream, item, ':')) {
      if (!item.empty()) dirs.push_back(item);
    }
  }
#if defined(__linux__)
  if (const char* env = std::getenv("LD_LIBRARY_PATH")) {
    std::istringstream stream(env);
    std::string item;
    while (std::getline(stream, item, ':')) {
      if (!item.empty()) dirs.push_back(item);
    }
  }
#endif
  return dirs;
}

std::vector<std::string> CommonSearchDirectories() {
  std::vector<std::string> dirs;
  const char* common_dirs[] = {
      "/usr/local/lib",
      "/usr/local/lib64",
      "/usr/lib",
      "/usr/lib64",
      "/lib",
      "/lib64",
      "/usr/lib/x86_64-linux-gnu",
      "/lib/x86_64-linux-gnu",
      "/usr/lib/aarch64-linux-gnu",
      "/lib/aarch64-linux-gnu",
      "/opt/homebrew/lib",
      "/opt/homebrew/opt/ffmpeg/lib",
      "/usr/local/opt/ffmpeg/lib",
      "/opt/local/lib",
  };
  for (const char* dir : common_dirs) dirs.emplace_back(dir);
  return dirs;
}

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__) || \
    defined(__SANITIZE_MEMORY__)
#define LMFLOW_FFMPEG_COMPILED_WITH_SANITIZER 1
#endif
#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || \
    __has_feature(memory_sanitizer) ||                                     \
    __has_feature(undefined_behavior_sanitizer)
#define LMFLOW_FFMPEG_COMPILED_WITH_SANITIZER 1
#endif
#endif

bool SanitizerRuntimeActive() {
#ifdef LMFLOW_FFMPEG_COMPILED_WITH_SANITIZER
  return true;
#else
  // The plugin may be loaded into a sanitizer-built host even when the plugin
  // itself was compiled without sanitizer instrumentation.
  const char* symbols[] = {"__asan_init", "__tsan_init", "__msan_init",
                           "__ubsan_handle_type_mismatch_v1"};
  for (const char* name : symbols) {
    dlerror();
    if (dlsym(RTLD_DEFAULT, name) != nullptr) {
      (void)dlerror();
      return true;
    }
    (void)dlerror();
  }
  return false;
#endif
}

bool AllocatorInterposed() {
#if defined(__GLIBC__)
  // Resolve glibc's own allocator symbols directly from the already-loaded
  // libc handle instead of hardcoding x86_64 symbol versions (GLIBC_2.2.5),
  // which do not exist on aarch64/riscv64 (GLIBC_2.17 / GLIBC_2.27).
  dlerror();
  void* libc = dlopen("libc.so.6", RTLD_LAZY | RTLD_NOLOAD);
  (void)dlerror();
  if (libc == nullptr) {
    dlerror();
    libc = dlopen("libc.so.6.1", RTLD_LAZY | RTLD_NOLOAD);
    (void)dlerror();
  }
  if (libc == nullptr) return false;
  struct DlCloser {
    void* handle = nullptr;
    ~DlCloser() {
      if (handle != nullptr) dlclose(handle);
    }
  } libc_closer{libc};

  const char* symbols[] = {
      "malloc",         "free",          "calloc",  "realloc",
      "posix_memalign", "aligned_alloc", "memalign",
  };
  for (const char* name : symbols) {
    dlerror();
    void* current = dlsym(RTLD_DEFAULT, name);
    const char* current_error = dlerror();
    if (current_error || current == nullptr) continue;

    dlerror();
    void* libc_symbol = dlsym(libc, name);
    const char* libc_error = dlerror();
    if (libc_error || libc_symbol == nullptr) continue;
    if (current != libc_symbol) return true;
  }
#endif
  return false;
}

int LibraryOpenFlags() {
  int flags = RTLD_NOW | RTLD_LOCAL;
#if defined(__GLIBC__) && defined(RTLD_DEEPBIND)
  // RTLD_LOCAL prevents publication into the process-wide scope, but glibc
  // still gives already-global symbols precedence over this dependency group.
  // Deep binding keeps FFmpeg's internal references on the exact libraries
  // selected above instead of a host application's other FFmpeg ABI.
  //
  // RTLD_DEEPBIND also bypasses allocator and sanitizer interposition. Preserve
  // those contracts when present; pre-load ELF validation then rejects host
  // FFmpeg ABI collisions before relocations or constructors can use them.
  if (!SanitizerRuntimeActive() && !AllocatorInterposed()) {
    flags |= RTLD_DEEPBIND;
  }
#endif
  return flags;
}

bool ShouldValidateHostSymbols(int flags) {
#if defined(__GLIBC__) && defined(RTLD_DEEPBIND)
  return (flags & RTLD_DEEPBIND) == 0;
#else
  // macOS uses a two-level namespace, for which RTLD_LOCAL is sufficient.
  return false;
#endif
}

void* OpenLibrary(const LibrarySpec& spec, int flags, std::string* attempted) {
  const std::string name = LibraryName(spec);
  std::vector<std::string> dirs = SearchDirectories();
  const std::vector<std::string> common_dirs = CommonSearchDirectories();
  dirs.insert(dirs.end(), common_dirs.begin(), common_dirs.end());
  for (const auto& dir : dirs) {
    const std::string path = dir + "/" + name;
    dlerror();
    if (void* handle = dlopen(path.c_str(), flags)) {
      return handle;
    }
    if (attempted) {
      *attempted += path;
      if (const char* error = dlerror()) {
        *attempted += " (";
        *attempted += error;
        *attempted += ")";
      }
      *attempted += "; ";
    }
  }
  dlerror();
  void* handle = dlopen(name.c_str(), flags);
  if (attempted) {
    *attempted += name;
    if (const char* error = dlerror()) {
      *attempted += " (";
      *attempted += error;
      *attempted += ")";
    }
  }
  return handle;
}

#if defined(__GLIBC__)
std::string FindLibraryFile(const LibrarySpec& spec, std::string* attempted) {
  const std::string name = LibraryName(spec);
  for (const auto& dir : SearchDirectories()) {
    const std::string path = dir + "/" + name;
    if (::access(path.c_str(), R_OK) == 0) return path;
    if (attempted != nullptr) *attempted += path + "; ";
  }

  // A bare dlopen first reuses an object already loaded under the requested
  // SONAME. RTLD_NOLOAD resolves only that already-loaded case; it cannot
  // discover an unloaded library through the loader cache.
  dlerror();
  void* handle = dlopen(name.c_str(), RTLD_NOLOAD | RTLD_LAZY | RTLD_LOCAL);
  if (handle != nullptr) {
    link_map* map = nullptr;
    if (dlinfo(handle, RTLD_DI_LINKMAP, &map) == 0 && map != nullptr &&
        map->l_name != nullptr && map->l_name[0] != '\0' &&
        ::access(map->l_name, R_OK) == 0) {
      std::string path = map->l_name;
      dlclose(handle);
      return path;
    }
    dlclose(handle);
  }
  (void)dlerror();

  // glibc consults its cache after LD_LIBRARY_PATH and before the hard-coded
  // defaults. Resolve the generic cache entry without running loader code.
  std::string cached_path;
  if (lmflow::ffmpeg_runtime::detail::FindLibraryInLoaderCache(
          name, "/etc/ld.so.cache", &cached_path) &&
      ::access(cached_path.c_str(), R_OK) == 0) {
    return cached_path;
  }
  if (attempted != nullptr) *attempted += "loader cache; ";

  for (const auto& dir : CommonSearchDirectories()) {
    const std::string path = dir + "/" + name;
    if (::access(path.c_str(), R_OK) == 0) return path;
    if (attempted != nullptr) *attempted += path + "; ";
  }

  return {};
}

bool PreflightLibraries(std::vector<std::string>* paths, std::string* error) {
  paths->assign(kLibraryCount, {});
  std::string missing;
  for (size_t i = 0; i < kLibraryCount; ++i) {
    std::string attempted;
    (*paths)[i] = FindLibraryFile(kLibraries[i], &attempted);
    if ((*paths)[i].empty()) {
      missing += LibraryName(kLibraries[i]) + " (tried " + attempted + "); ";
    }
  }

  // Validate every selected file before the first real dlopen. In particular,
  // a later library may be an automatic DT_NEEDED dependency of an earlier one.
  for (size_t i = 0; i < kLibraryCount; ++i) {
    if ((*paths)[i].empty()) continue;
    if (!lmflow::ffmpeg_runtime::detail::ValidateElfLibrary(
            (*paths)[i], LibraryName(kLibraries[i]), error)) {
      *error = LibraryName(kLibraries[i]) + ": " + *error;
      return false;
    }
  }
  if (!missing.empty()) {
    *error =
        "could not locate FFmpeg runtime libraries for pre-load "
        "validation: " +
        missing + "; set LMFLOW_FFMPEG_LIBRARY_DIR to the FFmpeg lib dir";
    return false;
  }
  return true;
}
#endif

template <typename Function>
bool ResolveSymbol(void* handle, const char* name, Function* target,
                   std::string* error) {
  dlerror();
  void* symbol = dlsym(handle, name);
  const char* dl_error = dlerror();
  if (dl_error || symbol == nullptr) {
    *error = std::string("required symbol '") + name + "' is unavailable";
    if (dl_error) {
      *error += ": ";
      *error += dl_error;
    }
    return false;
  }
  *target = reinterpret_cast<Function>(symbol);
  return true;
}

void ResetSymbols() {
  av_channel_layout_copy = nullptr;
  av_channel_layout_compare = nullptr;
  av_channel_layout_default = nullptr;
  av_channel_layout_uninit = nullptr;
  av_dict_free = nullptr;
  av_frame_alloc = nullptr;
  av_frame_free = nullptr;
  av_frame_get_buffer = nullptr;
  av_frame_make_writable = nullptr;
  av_free = nullptr;
  av_freep = nullptr;
  av_get_bytes_per_sample = nullptr;
  av_malloc = nullptr;
  av_opt_set = nullptr;
  av_packet_alloc = nullptr;
  av_packet_free = nullptr;
  av_packet_rescale_ts = nullptr;
  av_packet_unref = nullptr;
  av_rescale_q = nullptr;
  av_rescale_q_rnd = nullptr;
  av_rescale_rnd = nullptr;
  av_sample_fmt_is_planar = nullptr;
  av_samples_set_silence = nullptr;
  av_strerror = nullptr;
  avio_alloc_context = nullptr;
  avio_context_free = nullptr;
  avio_flush = nullptr;
  avutil_version = nullptr;

  avcodec_alloc_context3 = nullptr;
  avcodec_find_decoder = nullptr;
  avcodec_find_encoder = nullptr;
  avcodec_find_encoder_by_name = nullptr;
  avcodec_free_context = nullptr;
  avcodec_open2 = nullptr;
  avcodec_parameters_copy = nullptr;
  avcodec_parameters_from_context = nullptr;
  avcodec_parameters_to_context = nullptr;
  avcodec_receive_frame = nullptr;
  avcodec_receive_packet = nullptr;
  avcodec_send_frame = nullptr;
  avcodec_send_packet = nullptr;
  avcodec_version = nullptr;
#if LIBAVCODEC_VERSION_INT >= AV_VERSION_INT(61, 13, 100)
  avcodec_get_supported_config = nullptr;
#endif

  av_find_best_stream = nullptr;
  av_find_input_format = nullptr;
  av_interleaved_write_frame = nullptr;
  av_read_frame = nullptr;
  av_write_trailer = nullptr;
  avformat_alloc_context = nullptr;
  avformat_alloc_output_context2 = nullptr;
  avformat_close_input = nullptr;
  avformat_find_stream_info = nullptr;
  avformat_free_context = nullptr;
  avformat_new_stream = nullptr;
  avformat_open_input = nullptr;
  avformat_write_header = nullptr;
  avformat_version = nullptr;

  avdevice_register_all = nullptr;
  avdevice_version = nullptr;

  swr_alloc_set_opts2 = nullptr;
  swr_convert = nullptr;
  swr_free = nullptr;
  swr_get_delay = nullptr;
  swr_init = nullptr;
  swresample_version = nullptr;

  sws_freeContext = nullptr;
  sws_getContext = nullptr;
  sws_scale = nullptr;
  swscale_version = nullptr;
}

void CloseLibraries() {
  ResetSymbols();
  for (size_t i = kLibraryCount; i > 0; --i) {
    if (g_handles[i - 1] != nullptr) {
      dlclose(g_handles[i - 1]);
      g_handles[i - 1] = nullptr;
    }
  }
}

bool LoadLocked() {
  tls_error.clear();
  const int open_flags = LibraryOpenFlags();
  const bool validate_host_symbols = ShouldValidateHostSymbols(open_flags);
#if defined(__GLIBC__)
  std::vector<std::string> preflight_paths;
  if (validate_host_symbols &&
      !PreflightLibraries(&preflight_paths, &tls_error)) {
    return false;
  }
#endif
  for (size_t i = 0; i < kLibraryCount; ++i) {
    const LibrarySpec& spec = kLibraries[i];
    std::string attempted;
    void* handle = nullptr;
#if defined(__GLIBC__)
    if (validate_host_symbols) {
      attempted = preflight_paths[i];
      dlerror();
      handle = dlopen(preflight_paths[i].c_str(), open_flags);
    } else
#endif
    {
      handle = OpenLibrary(spec, open_flags, &attempted);
    }
    if (handle == nullptr) {
      if (const char* error = dlerror())
        attempted += " (" + std::string(error) + ")";
      tls_error = "FFmpeg runtime library " + LibraryName(spec) +
                  " could not be loaded; tried: " + attempted;
      return false;
    }
    g_handles[i] = handle;

#define LMFLOW_FFMPEG_RUNTIME_RESOLVE(name)               \
  if (!ResolveSymbol(handle, #name, &name, &tls_error)) { \
    tls_error = LibraryName(spec) + ": " + tls_error;     \
    return false;                                         \
  }

    switch (i) {
      case 0:
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_channel_layout_copy)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_channel_layout_compare)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_channel_layout_default)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_channel_layout_uninit)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_dict_free)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_frame_alloc)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_frame_free)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_frame_get_buffer)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_frame_make_writable)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_free)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_freep)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_get_bytes_per_sample)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_malloc)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_opt_set)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_rescale_q)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_rescale_q_rnd)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_rescale_rnd)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_sample_fmt_is_planar)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_samples_set_silence)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_strerror)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avutil_version)
        break;
      case 1:
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(swr_alloc_set_opts2)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(swr_convert)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(swr_free)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(swr_get_delay)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(swr_init)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(swresample_version)
        break;
      case 2:
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(sws_freeContext)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(sws_getContext)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(sws_scale)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(swscale_version)
        break;
      case 3:
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_packet_alloc)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_packet_free)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_packet_rescale_ts)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_packet_unref)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avcodec_alloc_context3)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avcodec_find_decoder)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avcodec_find_encoder)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avcodec_find_encoder_by_name)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avcodec_free_context)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avcodec_open2)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avcodec_parameters_copy)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avcodec_parameters_from_context)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avcodec_parameters_to_context)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avcodec_receive_frame)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avcodec_receive_packet)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avcodec_send_frame)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avcodec_send_packet)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avcodec_version)
#if LIBAVCODEC_VERSION_INT >= AV_VERSION_INT(61, 13, 100)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avcodec_get_supported_config)
#endif
        break;
      case 4:
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avio_alloc_context)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avio_context_free)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avio_flush)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_find_best_stream)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_find_input_format)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_interleaved_write_frame)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_read_frame)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_write_trailer)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avformat_alloc_context)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avformat_alloc_output_context2)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avformat_close_input)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avformat_find_stream_info)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avformat_free_context)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avformat_new_stream)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avformat_open_input)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avformat_write_header)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avformat_version)
        break;
      case 5:
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avdevice_register_all)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avdevice_version)
        break;
    }
#undef LMFLOW_FFMPEG_RUNTIME_RESOLVE

    using VersionFunction = unsigned (*)();
    VersionFunction version = nullptr;
    if (!ResolveSymbol(handle, spec.version_symbol,
                       reinterpret_cast<VersionFunction*>(&version),
                       &tls_error)) {
      tls_error = LibraryName(spec) + ": " + tls_error;
      return false;
    }
    const unsigned found_major = version() >> 16;
    if (found_major != static_cast<unsigned>(spec.expected_major)) {
      tls_error = LibraryName(spec) + " reports FFmpeg major " +
                  std::to_string(found_major) +
                  ", but this kernel plugin was " + "built for FFmpeg " +
                  std::to_string(LIBAVCODEC_VERSION_MAJOR) + ".x (major " +
                  std::to_string(spec.expected_major) + ")";
      return false;
    }
  }
  return true;
}

}  // namespace

bool Load() {
  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_loaded) return true;
  if (!LoadLocked()) {
    CloseLibraries();
    return false;
  }
  g_loaded = true;
  return true;
}

const char* LastError() { return tls_error.c_str(); }

}  // namespace lmflow::ffmpeg_runtime
