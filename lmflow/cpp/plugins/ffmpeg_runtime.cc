#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#ifndef LMFLOW_FFMPEG_RUNTIME_NO_ALIASES
#define LMFLOW_FFMPEG_RUNTIME_NO_ALIASES
#endif
#include "ffmpeg_runtime.hpp"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include "ffmpeg_runtime_elf.h"
#include "ffmpeg_runtime_ld_cache.h"
#include <dlfcn.h>
#if defined(__GLIBC__)
#include <link.h>
#include <unistd.h>
#endif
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
  const char* win_stem;
  const char* version_symbol;
  int expected_major;
};

constexpr LibrarySpec kLibraries[] = {
    {"libavutil", "avutil", "avutil_version", LIBAVUTIL_VERSION_MAJOR},
    {"libswresample", "swresample", "swresample_version", LIBSWRESAMPLE_VERSION_MAJOR},
    {"libswscale", "swscale", "swscale_version", LIBSWSCALE_VERSION_MAJOR},
    {"libavcodec", "avcodec", "avcodec_version", LIBAVCODEC_VERSION_MAJOR},
    {"libavformat", "avformat", "avformat_version", LIBAVFORMAT_VERSION_MAJOR},
    {"libavdevice", "avdevice", "avdevice_version", LIBAVDEVICE_VERSION_MAJOR},
};
constexpr size_t kLibraryCount = sizeof(kLibraries) / sizeof(kLibraries[0]);

std::mutex g_mutex;
bool g_loaded = false;
void* g_handles[kLibraryCount] = {};
thread_local std::string tls_error;

std::string LibraryName(const LibrarySpec& spec) {
#if defined(_WIN32)
  return std::string(spec.win_stem) + "-" +
         std::to_string(spec.expected_major) + ".dll";
#elif defined(__APPLE__)
  return std::string(spec.stem) + "." + std::to_string(spec.expected_major) +
         ".dylib";
#else
  return std::string(spec.stem) + ".so." + std::to_string(spec.expected_major);
#endif
}

#if defined(_WIN32)

std::wstring Utf8ToWide(const std::string& input) {
  if (input.empty()) return {};
  const int wide_len = MultiByteToWideChar(
      CP_UTF8, 0, input.c_str(), static_cast<int>(input.size()), nullptr, 0);
  if (wide_len <= 0) return {};
  std::wstring out(static_cast<size_t>(wide_len), L'\0');
  if (MultiByteToWideChar(CP_UTF8, 0, input.c_str(),
                          static_cast<int>(input.size()), out.data(),
                          wide_len) == 0) {
    return {};
  }
  return out;
}

std::string WideToUtf8(const std::wstring& input) {
  if (input.empty()) return {};
  const int utf8_len = WideCharToMultiByte(
      CP_UTF8, 0, input.c_str(), static_cast<int>(input.size()), nullptr, 0,
      nullptr, nullptr);
  if (utf8_len <= 0) return {};
  std::string out(static_cast<size_t>(utf8_len), '\0');
  if (WideCharToMultiByte(CP_UTF8, 0, input.c_str(),
                          static_cast<int>(input.size()), out.data(), utf8_len,
                          nullptr, nullptr) == 0) {
    return {};
  }
  return out;
}

std::string FormatWin32Error(DWORD code) {
  char* buf = nullptr;
  const DWORD flags = FORMAT_MESSAGE_ALLOCATE_BUFFER |
                      FORMAT_MESSAGE_FROM_SYSTEM |
                      FORMAT_MESSAGE_IGNORE_INSERTS;
  const DWORD len = FormatMessageA(flags, nullptr, code,
                                   MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
                                   reinterpret_cast<LPSTR>(&buf), 0, nullptr);
  std::string message;
  if (len > 0 && buf != nullptr) {
    message.assign(buf, len);
    while (!message.empty() &&
           (message.back() == '\r' || message.back() == '\n' ||
            message.back() == ' ')) {
      message.pop_back();
    }
  }
  if (buf != nullptr) LocalFree(buf);
  if (message.empty()) {
    return "Windows error " + std::to_string(code);
  }
  return message + " (Windows error " + std::to_string(code) + ")";
}

std::wstring GetEnvWide(const wchar_t* name) {
  const DWORD required = GetEnvironmentVariableW(name, nullptr, 0);
  if (required == 0) return {};
  std::wstring value(static_cast<size_t>(required), L'\0');
  const DWORD written = GetEnvironmentVariableW(name, value.data(), required);
  if (written == 0 || written >= required) return {};
  value.resize(static_cast<size_t>(written));
  return value;
}

std::vector<std::wstring> SplitPathListWide(const std::wstring& raw) {
  std::vector<std::wstring> out;
  size_t start = 0;
  while (start <= raw.size()) {
    const size_t sep = raw.find(L';', start);
    const size_t end = (sep == std::wstring::npos) ? raw.size() : sep;
    std::wstring item = raw.substr(start, end - start);
    size_t first = 0;
    while (first < item.size() &&
           (item[first] == L' ' || item[first] == L'\t' ||
            item[first] == L'\r' || item[first] == L'\n')) {
      ++first;
    }
    size_t last = item.size();
    while (last > first &&
           (item[last - 1] == L' ' || item[last - 1] == L'\t' ||
            item[last - 1] == L'\r' || item[last - 1] == L'\n')) {
      --last;
    }
    item = item.substr(first, last - first);
    if (item.size() >= 2 && item.front() == L'"' && item.back() == L'"') {
      item = item.substr(1, item.size() - 2);
    }
    while (item.size() > 1 && (item.back() == L'\\' || item.back() == L'/')) {
      if (item.size() == 3 && item[1] == L':') break;
      item.pop_back();
    }
    if (!item.empty()) out.push_back(std::move(item));
    if (sep == std::wstring::npos) break;
    start = sep + 1;
  }
  return out;
}

std::wstring JoinPathWide(const std::wstring& dir, const std::wstring& leaf) {
  if (dir.empty()) return leaf;
  if (dir.back() == L'\\' || dir.back() == L'/') return dir + leaf;
  return dir + L"\\" + leaf;
}

std::wstring ResolveFullPathWide(const std::wstring& path) {
  const DWORD required = GetFullPathNameW(path.c_str(), 0, nullptr, nullptr);
  if (required == 0) return path;
  std::wstring full(static_cast<size_t>(required), L'\0');
  const DWORD written =
      GetFullPathNameW(path.c_str(), required, full.data(), nullptr);
  if (written == 0 || written >= required) return path;
  full.resize(static_cast<size_t>(written));
  return full;
}

bool FileExistsWide(const std::wstring& path) {
  const DWORD attrs = GetFileAttributesW(path.c_str());
  return attrs != INVALID_FILE_ATTRIBUTES &&
         (attrs & FILE_ATTRIBUTE_DIRECTORY) == 0;
}

int LibraryOpenFlags() { return 0; }

void* OpenLibrary(const LibrarySpec& spec, int /*flags*/,
                  std::string* attempted) {
  const std::string name = LibraryName(spec);
  const std::wstring wname = Utf8ToWide(name);
  if (wname.empty()) {
    if (attempted != nullptr) *attempted += name + " (UTF-16 conversion failed)";
    return nullptr;
  }

  constexpr DWORD kExplicitFlags =
      LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;

  // 1. Highest priority: explicit LMFLOW_FFMPEG_LIBRARY_DIR entries.
  for (const auto& dir : SplitPathListWide(GetEnvWide(L"LMFLOW_FFMPEG_LIBRARY_DIR"))) {
    const std::wstring full = ResolveFullPathWide(JoinPathWide(dir, wname));
    HMODULE mod = LoadLibraryExW(full.c_str(), nullptr, kExplicitFlags);
    if (mod != nullptr) return static_cast<void*>(mod);
    if (attempted != nullptr) {
      const DWORD err = GetLastError();
      *attempted += WideToUtf8(full) + " (" + FormatWin32Error(err) + "); ";
    }
  }

  // 2. Standard Windows FFmpeg installs place DLLs on PATH. Probe only
  // directories that actually contain the versioned DLL, and load via its full
  // canonical path with LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR so sibling codec/FFmpeg
  // DLLs resolve reliably under Python 3.8+ DLL search rules.
  for (const auto& dir : SplitPathListWide(GetEnvWide(L"PATH"))) {
    if (dir == L".") continue;
    const std::wstring full = ResolveFullPathWide(JoinPathWide(dir, wname));
    if (!FileExistsWide(full)) continue;
    HMODULE mod = LoadLibraryExW(full.c_str(), nullptr, kExplicitFlags);
    if (mod != nullptr) return static_cast<void*>(mod);
    if (attempted != nullptr) {
      const DWORD err = GetLastError();
      *attempted += WideToUtf8(full) + " (" + FormatWin32Error(err) + "); ";
    }
  }

  // 3. Fallback to LOAD_LIBRARY_SEARCH_DEFAULT_DIRS (application directory,
  // directories added via AddDllDirectory / os.add_dll_directory, System32).
  HMODULE mod =
      LoadLibraryExW(wname.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
  if (mod != nullptr) return static_cast<void*>(mod);
  if (attempted != nullptr) {
    const DWORD err = GetLastError();
    *attempted += name + " (" + FormatWin32Error(err) +
                  "); set LMFLOW_FFMPEG_LIBRARY_DIR or add the FFmpeg bin "
                  "directory to PATH";
  }
  return nullptr;
}

template <typename Function>
bool ResolveSymbol(void* handle, const char* name, Function* target,
                   std::string* error) {
  FARPROC symbol = GetProcAddress(static_cast<HMODULE>(handle), name);
  if (symbol == nullptr) {
    const DWORD err = GetLastError();
    *error = std::string("required symbol '") + name + "' is unavailable: " +
             FormatWin32Error(err);
    return false;
  }
  *target = reinterpret_cast<Function>(symbol);
  return true;
}

#else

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

#endif

void ResetSymbols() {
  av_channel_layout_copy = nullptr;
  av_channel_layout_compare = nullptr;
  av_channel_layout_default = nullptr;
  av_channel_layout_uninit = nullptr;
  av_dict_free = nullptr;
  av_buffer_ref = nullptr;
  av_buffer_unref = nullptr;
  av_frame_alloc = nullptr;
  av_frame_free = nullptr;
  av_frame_get_buffer = nullptr;
  av_frame_make_writable = nullptr;
  av_frame_ref = nullptr;
  av_hwdevice_ctx_create = nullptr;
  av_hwdevice_find_type_by_name = nullptr;
  av_hwframe_map = nullptr;
  av_hwframe_transfer_data = nullptr;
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
  avcodec_get_hw_config = nullptr;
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
#if defined(_WIN32)
      FreeLibrary(static_cast<HMODULE>(g_handles[i - 1]));
#else
      dlclose(g_handles[i - 1]);
#endif
      g_handles[i - 1] = nullptr;
    }
  }
}

bool LoadLocked() {
  tls_error.clear();
  const int open_flags = LibraryOpenFlags();
#if defined(__GLIBC__)
  const bool validate_host_symbols = ShouldValidateHostSymbols(open_flags);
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
#if !defined(_WIN32)
      if (const char* error = dlerror())
        attempted += " (" + std::string(error) + ")";
#endif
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
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_buffer_ref)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_buffer_unref)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_frame_alloc)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_frame_free)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_frame_get_buffer)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_frame_make_writable)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_frame_ref)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_hwdevice_ctx_create)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_hwdevice_find_type_by_name)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_hwframe_map)
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(av_hwframe_transfer_data)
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
        LMFLOW_FFMPEG_RUNTIME_RESOLVE(avcodec_get_hw_config)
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
