#include <atomic>
#include <cstddef>

namespace {
std::atomic<unsigned long> g_frame_alloc_calls{0};
std::atomic<unsigned long> g_av_malloc_calls{0};
}  // namespace

// Simulate a host that already loaded a different FFmpeg ABI. These symbols
// intentionally overlap libavutil's public ABI and fail if FFmpeg interposes on
// them while resolving its own internal references.
extern "C" void* av_frame_alloc() {
  g_frame_alloc_calls.fetch_add(1, std::memory_order_relaxed);
  return nullptr;
}

extern "C" void* av_malloc(std::size_t size) {
  (void)size;
  g_av_malloc_calls.fetch_add(1, std::memory_order_relaxed);
  return nullptr;
}

extern "C" unsigned long lmflow_test_frame_alloc_calls() {
  return g_frame_alloc_calls.load(std::memory_order_relaxed);
}

extern "C" unsigned long lmflow_test_av_malloc_calls() {
  return g_av_malloc_calls.load(std::memory_order_relaxed);
}
