#include "python_callback.h"

#include <atomic>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>

namespace lmflow_python {
namespace callback {
namespace {

std::atomic<bool> g_fault_armed{false};
std::mutex g_fault_mutex;
std::string g_fault_stage;
std::string g_fault_kind;

bool valid_fault_stage(const std::string& stage) {
  return stage == "create" || stage == "destroy" || stage == "contract" ||
         stage == "initialize" || stage == "begin_run" || stage == "process" ||
         stage == "end_run" || stage == "shutdown" ||
         stage == "numpy.release" || stage == "observer" || stage == "wakeup" ||
         stage == "log";
}

}  // namespace

void arm_callback_fault(const std::string& stage, const std::string& kind) {
  if (!valid_fault_stage(stage)) throw py::value_error("unknown callback fault stage");
  if (kind != "std" && kind != "nonstandard") {
    throw py::value_error("unknown callback fault kind");
  }
  std::lock_guard<std::mutex> lock(g_fault_mutex);
  g_fault_stage = stage;
  g_fault_kind = kind;
  g_fault_armed.store(true, std::memory_order_release);
}

void clear_callback_fault() {
  std::lock_guard<std::mutex> lock(g_fault_mutex);
  g_fault_armed.store(false, std::memory_order_release);
  g_fault_stage.clear();
  g_fault_kind.clear();
}

bool callback_fault_pending() {
  return g_fault_armed.load(std::memory_order_acquire);
}

namespace detail {

void inject_callback_fault(const char* stage) {
  if (!g_fault_armed.load(std::memory_order_acquire)) return;
  std::string kind;
  {
    std::lock_guard<std::mutex> lock(g_fault_mutex);
    if (!g_fault_armed.load(std::memory_order_relaxed) || stage != g_fault_stage) {
      return;
    }
    kind = g_fault_kind;
    g_fault_stage.clear();
    g_fault_armed.store(false, std::memory_order_release);
  }
  if (kind == "std") throw std::runtime_error("injected C++ callback exception");
  throw 318;  // A non-std::exception value exercises the final catch (...) policy.
}

void discard_python_callback_exception(py::error_already_set& error,
                                       const char* context) noexcept {
  try {
    error.discard_as_unraisable(context);
  } catch (const std::exception& reporting_error) {
    std::fprintf(stderr, "lmflow: failed to report %s: %s\n", context,
                 reporting_error.what());
    PyErr_Clear();
  } catch (...) {
    std::fprintf(stderr, "lmflow: failed to report %s\n", context);
    PyErr_Clear();
  }
}

void restore_and_clear_python_error(py::error_already_set& error) noexcept {
  try {
    error.restore();
  } catch (...) {
    PyErr_Clear();
    return;
  }
  PyErr_Clear();
}

void report_callback_exception(const char* stage, const char* message) noexcept {
  std::fprintf(stderr, "lmflow: %s callback: %s\n", stage, message);
}

}  // namespace detail
}  // namespace callback
}  // namespace lmflow_python
