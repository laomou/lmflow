#include <atomic>

namespace {

std::atomic<int> g_constructor_calls{0};

}  // namespace

// This definition deliberately overlaps the candidate library export. When the
// candidate is loaded, its constructor call must bind to this host definition.
extern "C" void lmflow_test_constructor_probe() {
  g_constructor_calls.fetch_add(1, std::memory_order_relaxed);
}

extern "C" int lmflow_test_constructor_calls() {
  return g_constructor_calls.load(std::memory_order_relaxed);
}

extern "C" void lmflow_test_constructor_reset() {
  g_constructor_calls.store(0, std::memory_order_relaxed);
}
