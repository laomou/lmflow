#include <atomic>
#include <cstdlib>

namespace {

std::atomic<int> g_av_log_calls{0};

}  // namespace

// av_log is referenced throughout FFmpeg but is deliberately absent from
// LMFlow's explicit runtime symbol table. A process-wide definition must still
// be detected on the allocator/sanitizer fallback path.
extern "C" void av_log(void*, int, const char*, ...) {
  g_av_log_calls.fetch_add(1, std::memory_order_relaxed);
  std::abort();
}

extern "C" int lmflow_test_av_log_calls() {
  return g_av_log_calls.load(std::memory_order_relaxed);
}
