#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#ifndef LMFLOW_FFMPEG_RUNTIME_NO_ALIASES
#define LMFLOW_FFMPEG_RUNTIME_NO_ALIASES
#endif
#include "ffmpeg_runtime.hpp"

#include <dlfcn.h>

#if defined(__GLIBC__)
#include <elf.h>
#include <link.h>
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
  return std::string(spec.stem) + "." +
         std::to_string(spec.expected_major) + ".dylib";
#else
  return std::string(spec.stem) + ".so." +
         std::to_string(spec.expected_major);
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
  const char* common_dirs[] = {
      "/usr/local/lib",
      "/usr/lib",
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
    __has_feature(memory_sanitizer) || __has_feature(undefined_behavior_sanitizer)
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
  struct SymbolVersion {
    const char* name;
    const char* version;
  };
  const SymbolVersion symbols[] = {
      {"malloc", "GLIBC_2.2.5"},       {"free", "GLIBC_2.2.5"},
      {"calloc", "GLIBC_2.2.5"},       {"realloc", "GLIBC_2.2.5"},
      {"posix_memalign", "GLIBC_2.2.5"}, {"aligned_alloc", "GLIBC_2.16"},
      {"memalign", "GLIBC_2.2.5"},
  };
  for (const auto& symbol : symbols) {
    dlerror();
    void* current = dlsym(RTLD_DEFAULT, symbol.name);
    const char* current_error = dlerror();
    if (current_error || current == nullptr) continue;

    dlerror();
    void* libc_symbol = dlvsym(RTLD_DEFAULT, symbol.name, symbol.version);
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
  // those contracts when present; export validation then rejects host FFmpeg
  // ABI collisions instead of silently binding through the wrong library.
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
  for (const auto& dir : SearchDirectories()) {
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

std::string HostSymbolConflictError(const char* name, void* host_symbol) {
  Dl_info host_info{};
  dladdr(host_symbol, &host_info);
  return std::string("host FFmpeg symbol '") + name +
         "' conflicts with the selected runtime library (" +
         (host_info.dli_fname != nullptr ? host_info.dli_fname
                                         : "unknown host object") +
         "); cannot safely disable RTLD_DEEPBIND while allocator or "
         "sanitizer interposition is active";
}

#if defined(__GLIBC__)
bool ValidateExportedSymbols(void* handle, std::string* error) {
  // Without RTLD_DEEPBIND, glibc may bind FFmpeg's internal and transitive
  // references to an already-global host symbol before the selected dependency
  // group. Checking only the API table below would miss symbols such as av_log,
  // so inspect every default-visibility GLOBAL/WEAK dynamic export instead.
  link_map* map = nullptr;
  if (dlinfo(handle, RTLD_DI_LINKMAP, &map) != 0 || map == nullptr ||
      map->l_ld == nullptr) {
    *error = "could not inspect the ELF dynamic symbol table";
    return false;
  }

  const ElfW(Sym)* symbols = nullptr;
  const char* strings = nullptr;
  size_t string_size = 0;
  size_t symbol_entry_size = sizeof(ElfW(Sym));
  const ElfW(Word)* sysv_hash = nullptr;
  const ElfW(Word)* gnu_hash = nullptr;
  for (const ElfW(Dyn)* entry = map->l_ld; entry->d_tag != DT_NULL; ++entry) {
    switch (entry->d_tag) {
      case DT_SYMTAB:
        symbols = reinterpret_cast<const ElfW(Sym)*>(entry->d_un.d_ptr);
        break;
      case DT_STRTAB:
        strings = reinterpret_cast<const char*>(entry->d_un.d_ptr);
        break;
      case DT_STRSZ:
        string_size = static_cast<size_t>(entry->d_un.d_val);
        break;
      case DT_SYMENT:
        symbol_entry_size = static_cast<size_t>(entry->d_un.d_val);
        break;
      case DT_HASH:
        sysv_hash = reinterpret_cast<const ElfW(Word)*>(entry->d_un.d_ptr);
        break;
      case DT_GNU_HASH:
        gnu_hash = reinterpret_cast<const ElfW(Word)*>(entry->d_un.d_ptr);
        break;
      default:
        break;
    }
  }

  if (symbols == nullptr || strings == nullptr || string_size == 0 ||
      symbol_entry_size != sizeof(ElfW(Sym))) {
    *error = "the ELF dynamic symbol table is incomplete or unsupported";
    return false;
  }

  size_t symbol_count = 0;
  if (sysv_hash != nullptr) {
    // DT_HASH stores nchain at index 1, including undefined symbols.
    symbol_count = static_cast<size_t>(sysv_hash[1]);
  } else if (gnu_hash != nullptr) {
    const ElfW(Word) bucket_count = gnu_hash[0];
    const ElfW(Word) symbol_offset = gnu_hash[1];
    const ElfW(Word) bloom_count = gnu_hash[2];
    if (bucket_count == 0 || bloom_count == 0 ||
        bloom_count > SIZE_MAX / sizeof(ElfW(Addr))) {
      *error = "the ELF GNU hash table is malformed";
      return false;
    }
    // The header and bucket/chain arrays use 32-bit words, while the bloom
    // filter uses pointer-sized words (64-bit on LP64).
    const ElfW(Addr)* bloom = reinterpret_cast<const ElfW(Addr)*>(gnu_hash + 4);
    const ElfW(Word)* buckets =
        reinterpret_cast<const ElfW(Word)*>(bloom + bloom_count);
    const ElfW(Word)* chains = buckets + bucket_count;
    ElfW(Word) max_index = 0;
    bool found_symbol = false;
    for (ElfW(Word) bucket = 0; bucket < bucket_count; ++bucket) {
      ElfW(Word) index = buckets[bucket];
      if (index == 0) continue;  // Empty bucket.
      if (index < symbol_offset) {
        *error = "the ELF GNU hash table has an invalid symbol index";
        return false;
      }
      for (;;) {
        const ElfW(Word) hash = chains[index - symbol_offset];
        if (!found_symbol || index > max_index) max_index = index;
        found_symbol = true;
        if ((hash & 1u) != 0) break;  // End of this bucket's chain.
        if (index == std::numeric_limits<ElfW(Word)>::max()) {
          *error = "the ELF GNU hash table has an unterminated chain";
          return false;
        }
        ++index;
      }
    }
    if (found_symbol) {
      if (max_index == std::numeric_limits<size_t>::max()) {
        *error = "the ELF GNU hash table has too many symbols";
        return false;
      }
      symbol_count = static_cast<size_t>(max_index) + 1;
    }
  } else {
    *error = "the ELF dynamic symbol table has no supported hash table";
    return false;
  }

  for (size_t i = 0; i < symbol_count; ++i) {
    const ElfW(Sym)& symbol = symbols[i];
    const unsigned bind = symbol.st_info >> 4;
    const unsigned visibility = symbol.st_other & 0x3u;
    if (symbol.st_shndx == SHN_UNDEF || symbol.st_shndx == SHN_ABS ||
        (bind != STB_GLOBAL && bind != STB_WEAK) || visibility != STV_DEFAULT ||
        symbol.st_name == 0 || symbol.st_name >= string_size) {
      continue;
    }

    const char* name = strings + symbol.st_name;
    if (std::memchr(name, '\0', string_size - symbol.st_name) == nullptr) {
      *error = "the ELF dynamic string table is malformed";
      return false;
    }

    dlerror();
    void* selected_symbol = dlsym(handle, name);
    const char* selected_error = dlerror();
    if (selected_error != nullptr || selected_symbol == nullptr) {
      *error = std::string("exported symbol '") + name +
               "' could not be resolved from the selected runtime";
      if (selected_error != nullptr) {
        *error += ": ";
        *error += selected_error;
      }
      return false;
    }

    dlerror();
    void* host_symbol = dlsym(RTLD_DEFAULT, name);
    // dlsym reports an error for the ordinary case where this selected-only
    // export has no process-wide definition. A non-null mismatch is the
    // conflict; a null lookup simply means there is nothing to interpose.
    (void)dlerror();
    if (host_symbol != nullptr && host_symbol != selected_symbol) {
      *error = HostSymbolConflictError(name, host_symbol);
      return false;
    }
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

void CloseLibraries() {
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
  for (size_t i = 0; i < kLibraryCount; ++i) {
    const LibrarySpec& spec = kLibraries[i];
    std::string attempted;
    void* handle = OpenLibrary(spec, open_flags, &attempted);
    if (handle == nullptr) {
      tls_error = "FFmpeg runtime library " + LibraryName(spec) +
                  " could not be loaded; tried: " + attempted;
      return false;
    }
    g_handles[i] = handle;
    if (validate_host_symbols && !ValidateExportedSymbols(handle, &tls_error)) {
      tls_error = LibraryName(spec) + ": " + tls_error;
      return false;
    }

#define LMFLOW_FFMPEG_RUNTIME_RESOLVE(name)                       \
  if (!ResolveSymbol(handle, #name, &name, &tls_error)) {            \
    tls_error = LibraryName(spec) + ": " + tls_error;                \
    return false;                                                  \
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
                  std::to_string(found_major) + ", but this kernel plugin was " +
                  "built for FFmpeg " +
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
