// A deliberately non-libc allocator used to prove that the FFmpeg runtime
// loader preserves allocator interposition. Every allocation lives in its own
// anonymous mapping with a tag immediately before the returned pointer. A free
// from the wrong allocator is therefore observable and fatal instead of being
// silently accepted by a compatible-looking libc wrapper.

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <unistd.h>
#include <sys/mman.h>

namespace {

constexpr uint64_t kMagic = UINT64_C(0x4c4d464c4f574150);

struct alignas(std::max_align_t) Header {
  uint64_t magic;
  void* mapping;
  size_t mapping_size;
  size_t requested_size;
};

std::atomic<unsigned long> g_allocations{0};
std::atomic<unsigned long> g_deallocations{0};

[[noreturn]] void Fail(const char* message) {
  const ssize_t written = ::write(STDERR_FILENO, message, std::strlen(message));
  (void)written;
  ::_exit(86);
}

void* Allocate(size_t size, size_t alignment) {
  if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
    errno = EINVAL;
    return nullptr;
  }
  if (alignment < alignof(std::max_align_t)) alignment = alignof(std::max_align_t);
  if (size == 0) size = 1;

  const long page_size = ::sysconf(_SC_PAGESIZE);
  if (page_size <= 0) Fail("lmflow test allocator: sysconf failed\n");
  const size_t page = static_cast<size_t>(page_size);
  const size_t extra = sizeof(Header) + alignment;
  if (size > SIZE_MAX - extra) {
    errno = ENOMEM;
    return nullptr;
  }
  const size_t total = size + extra;
  if (total > SIZE_MAX - (page - 1)) {
    errno = ENOMEM;
    return nullptr;
  }
  const size_t mapping_size = (total + page - 1) / page * page;
  void* mapping = ::mmap(nullptr, mapping_size, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (mapping == MAP_FAILED) return nullptr;

  uintptr_t cursor = reinterpret_cast<uintptr_t>(mapping) + sizeof(Header);
  cursor = (cursor + alignment - 1) & ~(static_cast<uintptr_t>(alignment) - 1);
  Header* header = reinterpret_cast<Header*>(cursor - sizeof(Header));
  header->magic = kMagic;
  header->mapping = mapping;
  header->mapping_size = mapping_size;
  header->requested_size = size;
  g_allocations.fetch_add(1, std::memory_order_relaxed);
  return reinterpret_cast<void*>(cursor);
}

Header* CheckedHeader(void* pointer) {
  if (pointer == nullptr) return nullptr;
  Header* header = static_cast<Header*>(pointer) - 1;
  if (header->magic != kMagic) Fail("lmflow test allocator: invalid free\n");
  return header;
}

void Release(void* pointer) {
  Header* header = CheckedHeader(pointer);
  if (header == nullptr) return;
  if (::munmap(header->mapping, header->mapping_size) != 0) {
    Fail("lmflow test allocator: munmap failed\n");
  }
  g_deallocations.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace

extern "C" {

void* malloc(size_t size) noexcept { return Allocate(size, alignof(std::max_align_t)); }

void free(void* pointer) noexcept { Release(pointer); }

void* calloc(size_t count, size_t size) noexcept {
  if (size != 0 && count > SIZE_MAX / size) {
    errno = ENOMEM;
    return nullptr;
  }
  void* pointer = Allocate(count * size, alignof(std::max_align_t));
  if (pointer != nullptr) std::memset(pointer, 0, count * size);
  return pointer;
}

void* realloc(void* pointer, size_t size) noexcept {
  if (pointer == nullptr) return Allocate(size, alignof(std::max_align_t));
  Header* header = CheckedHeader(pointer);
  if (size == 0) {
    Release(pointer);
    return nullptr;
  }
  if (size <= header->requested_size) return pointer;
  void* replacement = Allocate(size, alignof(std::max_align_t));
  if (replacement == nullptr) return nullptr;
  std::memcpy(replacement, pointer, header->requested_size);
  Release(pointer);
  return replacement;
}

void* aligned_alloc(size_t alignment, size_t size) noexcept {
  return Allocate(size, alignment);
}

int posix_memalign(void** pointer, size_t alignment, size_t size) noexcept {
  if (pointer == nullptr || alignment < sizeof(void*) ||
      (alignment & (alignment - 1)) != 0) {
    return EINVAL;
  }
  void* allocation = Allocate(size, alignment);
  if (allocation == nullptr) return ENOMEM;
  *pointer = allocation;
  return 0;
}

void* memalign(size_t alignment, size_t size) noexcept {
  if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
    errno = EINVAL;
    return nullptr;
  }
  return Allocate(size, alignment);
}

int lmflow_test_allocator_owns(void* pointer) noexcept {
  if (pointer == nullptr) return 0;
  return static_cast<Header*>(pointer)[-1].magic == kMagic ? 1 : 0;
}

unsigned long lmflow_test_allocator_live_allocations() noexcept {
  return g_allocations.load(std::memory_order_relaxed) -
         g_deallocations.load(std::memory_order_relaxed);
}

}  // extern "C"
