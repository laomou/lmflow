#if defined(__linux__)
#include <features.h>
#endif

#if defined(__linux__) && defined(__GLIBC__)

#include "ffmpeg_runtime_ld_cache.h"

#include <endian.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <string>

namespace lmflow::ffmpeg_runtime::detail {
namespace {

constexpr char kOldMagic[] = "ld.so-1.7.0";
constexpr char kNewMagic[] = "glibc-ld.so.cache1.1";
constexpr size_t kOldHeaderSize = 16;
constexpr size_t kOldEntrySize = 12;
constexpr size_t kNewHeaderSize = 48;
constexpr size_t kNewEntrySize = 24;

struct MappedFile {
  const char* data = nullptr;
  size_t size = 0;

  ~MappedFile() {
    if (data != nullptr) ::munmap(const_cast<char*>(data), size);
  }
};

uint32_t LoadU32(const char* p) {
  uint32_t value;
  std::memcpy(&value, p, sizeof(value));
  return value;
}

uint64_t LoadU64(const char* p) {
  uint64_t value;
  std::memcpy(&value, p, sizeof(value));
  return value;
}

bool Range(size_t offset, size_t length, size_t size) {
  return offset <= size && length <= size - offset;
}

struct CacheView {
  const char* data = nullptr;
  size_t size = 0;
  size_t string_offset = 0;
  size_t string_size = 0;
  uint32_t count = 0;
  size_t entry_size = 0;
  bool new_format = false;
};

const char* StringAt(const CacheView& view, uint32_t offset) {
  // The new format stores absolute offsets from the start of its cache
  // header. The legacy format stores indices relative to its string table.
  size_t file_offset = offset;
  if (!view.new_format) {
    if (offset >= view.string_size) return nullptr;
    file_offset = view.string_offset + offset;
  }
  if (file_offset < view.string_offset) return nullptr;
  const size_t relative = file_offset - view.string_offset;
  if (relative >= view.string_size) return nullptr;
  const char* value = view.data + file_offset;
  return std::memchr(value, '\0', view.string_size - relative) != nullptr
             ? value
             : nullptr;
}

bool NameMatches(const CacheView& view, uint32_t offset,
                 const std::string& name) {
  const char* value = StringAt(view, offset);
  return value != nullptr && name.size() == std::strlen(value) &&
         std::memcmp(value, name.data(), name.size()) == 0;
}

bool ParseNewCache(const char* data, size_t size, CacheView* view) {
  if (size < kNewHeaderSize ||
      std::memcmp(data, kNewMagic, sizeof(kNewMagic) - 1) != 0) {
    return false;
  }

  const uint8_t endian_flags = static_cast<uint8_t>(data[28]) & 0x3u;
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
  constexpr uint8_t kCurrentEndian = 2;
#else
  constexpr uint8_t kCurrentEndian = 3;
#endif
  if (endian_flags != 0 && endian_flags != kCurrentEndian) return false;

  const uint32_t count = LoadU32(data + 20);
  const uint32_t string_size = LoadU32(data + 24);
  if (count > (size - kNewHeaderSize) / kNewEntrySize) return false;
  const size_t string_offset =
      kNewHeaderSize + static_cast<size_t>(count) * kNewEntrySize;
  if (!Range(string_offset, string_size, size)) return false;

  view->data = data;
  view->size = size;
  view->string_offset = string_offset;
  view->string_size = string_size;
  view->count = count;
  view->entry_size = kNewEntrySize;
  view->new_format = true;
  return true;
}

bool ParseCache(const char* data, size_t size, CacheView* view) {
  if (ParseNewCache(data, size, view)) return true;
  if (size < kOldHeaderSize ||
      std::memcmp(data, kOldMagic, sizeof(kOldMagic) - 1) != 0) {
    return false;
  }

  const uint32_t count = LoadU32(data + 12);
  if (count > (size - kOldHeaderSize) / kOldEntrySize) return false;
  const size_t string_offset =
      kOldHeaderSize + static_cast<size_t>(count) * kOldEntrySize;

  // Compatibility caches append the new format after the old table, aligned to
  // the new header's eight-byte alignment. Prefer it when present.
  const size_t new_offset =
      string_offset <= size - 7u ? (string_offset + 7u) & ~size_t{7u} : size;
  if (Range(new_offset, kNewHeaderSize, size) &&
      ParseNewCache(data + new_offset, size - new_offset, view)) {
    return true;
  }

  view->data = data;
  view->size = size;
  view->string_offset = string_offset;
  view->string_size = size - string_offset;
  view->count = count;
  view->entry_size = kOldEntrySize;
  view->new_format = false;
  return true;
}

struct CacheEntry {
  int32_t flags;
  uint32_t key;
  uint32_t value;
  uint64_t hwcap;
};

bool EntryAt(const CacheView& view, size_t index, CacheEntry* entry) {
  const size_t header_size = view.new_format ? kNewHeaderSize : kOldHeaderSize;
  const size_t offset =
      header_size + static_cast<size_t>(index) * view.entry_size;
  if (!Range(offset, view.entry_size, view.size)) return false;
  const char* p = view.data + offset;
  entry->flags = static_cast<int32_t>(LoadU32(p));
  entry->key = LoadU32(p + 4);
  entry->value = LoadU32(p + 8);
  entry->hwcap = view.new_format ? LoadU64(p + 16) : 0;
  return true;
}

constexpr int32_t kFlagTypeMask = 0x00ff;
constexpr int32_t kFlagRequiredMask = 0xff00;

// glibc ldconfig architecture flags (sysdeps/generic/ldconfig.h).
constexpr int32_t ExpectedArchFlags() {
#if defined(__x86_64__) && defined(__ILP32__)
  return 0x0800;  // FLAG_X8664_LIBX32
#elif defined(__x86_64__)
  return 0x0300;  // FLAG_X8664_LIB64
#elif defined(__aarch64__)
  return 0x0a00;  // FLAG_AARCH64_LIB64
#elif defined(__arm__) && defined(__ARM_PCS_VFP)
  return 0x0900;  // FLAG_ARM_LIBHF
#elif defined(__riscv) && (__riscv_xlen == 64)
#if defined(__riscv_float_abi_double)
  return 0x1000;  // FLAG_RISCV_FLOAT_ABI_DOUBLE
#else
  return 0x0f00;  // FLAG_RISCV_FLOAT_ABI_SOFT
#endif
#elif defined(__powerpc64__)
  return 0x0500;  // FLAG_POWERPC_LIB64
#elif defined(__s390x__)
  return 0x0600;  // FLAG_S390_LIB64
#elif defined(__i386__)
  return 0x0000;
#else
  return -1;
#endif
}

bool SelectEntry(const CacheView& view, const std::string& name,
                 CacheEntry* selected) {
  bool found = false;
  const int32_t expected_arch = ExpectedArchFlags();
  // glibc accepts flags 1 and 3, with 3 being the default ID and therefore the
  // preferred generic entry. Also require the host ABI arch bits in 8..15 so
  // multilib caches do not select a foreign-ABI entry (e.g. i386 on x86_64).
  // Restrict selection to hwcap-independent records; hardware capability bits
  // require loader-internal tables unavailable through the public libc API.
  for (int32_t wanted_flags : {3, 1}) {
    for (uint32_t i = 0; i < view.count; ++i) {
      CacheEntry entry;
      if (!EntryAt(view, i, &entry) ||
          (entry.flags & kFlagTypeMask) != wanted_flags ||
          (expected_arch >= 0 &&
           (entry.flags & kFlagRequiredMask) != expected_arch) ||
          entry.hwcap != 0 || !NameMatches(view, entry.key, name)) {
        continue;
      }
      if (StringAt(view, entry.value) == nullptr) continue;
      *selected = entry;
      found = true;
      break;
    }
    if (found) break;
  }
  return found;
}

}  // namespace

bool FindLibraryInLoaderCache(const std::string& name,
                              const std::string& cache_path,
                              std::string* path) {
  if (path == nullptr || name.empty() || cache_path.empty()) return false;
  path->clear();

  const int fd = ::open(cache_path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return false;
  struct stat status {};
  if (::fstat(fd, &status) != 0 || !S_ISREG(status.st_mode) ||
      status.st_size <= 0 ||
      static_cast<uintmax_t>(status.st_size) >
          std::numeric_limits<size_t>::max()) {
    ::close(fd);
    return false;
  }

  const size_t size = static_cast<size_t>(status.st_size);
  void* mapping = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (mapping == MAP_FAILED) return false;
  MappedFile file{static_cast<const char*>(mapping), size};

  CacheView view;
  if (!ParseCache(file.data, file.size, &view)) return false;
  CacheEntry entry;
  if (!SelectEntry(view, name, &entry)) return false;
  const char* value = StringAt(view, entry.value);
  if (value == nullptr || value[0] == '\0') return false;
  path->assign(value);
  return true;
}

}  // namespace lmflow::ffmpeg_runtime::detail

#endif
