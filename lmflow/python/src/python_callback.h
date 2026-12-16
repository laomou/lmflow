#ifndef LMFLOW_PYTHON_CALLBACK_H_
#define LMFLOW_PYTHON_CALLBACK_H_

#include <pybind11/pybind11.h>

#include <exception>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>

#include "lmflow/flow.h"

namespace py = pybind11;

namespace lmflow_python {
namespace callback {

// Private fault-injection hooks used by the Python ABI-boundary tests.
void arm_callback_fault(const std::string& stage, const std::string& kind);
void clear_callback_fault();
bool callback_fault_pending();

// Keep the callable alive for the whole invocation. This matters when a callback
// clears or replaces its own registration reentrantly.
template <typename... Args>
py::object invoke(py::handle callable, Args&&... args) {
  py::object keepalive = py::reinterpret_borrow<py::object>(callable);
  return keepalive(std::forward<Args>(args)...);
}

namespace detail {

enum class FaultPoint { kBefore, kAfter, kManual };

void inject_callback_fault(const char* stage);
void discard_python_callback_exception(py::error_already_set& error,
                                       const char* context) noexcept;
void restore_and_clear_python_error(py::error_already_set& error) noexcept;
void report_callback_exception(const char* stage, const char* message) noexcept;

struct ReportPolicy {
  const char* stage;
  const char* context;

  void python(py::error_already_set& error) noexcept {
    discard_python_callback_exception(error, context);
  }
  void standard(const std::exception& error) noexcept {
    report_callback_exception(stage, error.what());
  }
  void unknown() noexcept {
    report_callback_exception(stage, "threw a non-standard exception");
  }
  void skipped() noexcept {}
};

template <typename R>
struct ValueReportPolicy {
  ReportPolicy report;
  R fallback;

  R python(py::error_already_set& error) noexcept {
    report.python(error);
    return fallback;
  }
  R standard(const std::exception& error) noexcept {
    report.standard(error);
    return fallback;
  }
  R unknown() noexcept {
    report.unknown();
    return fallback;
  }
  R skipped() noexcept { return fallback; }
};

struct StatusPolicy {
  const char* stage;
  LMFlowContext* context;

  LMFlowStatus python(py::error_already_set& error) noexcept {
    if (context) lmflow_ctx_set_error(context, error.what());
    restore_and_clear_python_error(error);
    return LMFLOW_ERR_KERNEL;
  }
  LMFlowStatus standard(const std::exception& error) noexcept {
    if (context) lmflow_ctx_set_error(context, error.what());
    return LMFLOW_ERR_KERNEL;
  }
  LMFlowStatus unknown() noexcept {
    if (context) {
      lmflow_ctx_set_error(context,
                           "Python kernel callback threw a non-standard exception");
    }
    return LMFLOW_ERR_KERNEL;
  }
  LMFlowStatus skipped() noexcept { return LMFLOW_OK; }
};

struct ContractPolicy {
  const char* stage;
  LMFlowContract* contract;

  void python(py::error_already_set& error) noexcept {
    if (contract) lmflow_contract_set_error(contract, error.what());
    restore_and_clear_python_error(error);
  }
  void standard(const std::exception& error) noexcept {
    if (contract) lmflow_contract_set_error(contract, error.what());
  }
  void unknown() noexcept {
    if (contract) {
      lmflow_contract_set_error(contract,
                                "Python GetContract threw a non-standard exception");
    }
  }
  void skipped() noexcept {}
};

// The only callback execution core. The GIL guard is deliberately outside the
// try block so it remains held while Python exceptions are translated or reported.
// Predicates run before and after GIL acquisition and must not throw or touch
// Python objects; they are used for interpreter-shutdown checks.
template <typename Predicate, typename Policy, typename F>
auto run(const char* stage, Predicate&& enabled, Policy&& policy, F&& fn,
         FaultPoint fault_point = FaultPoint::kBefore) -> decltype(fn()) {
  std::optional<py::gil_scoped_acquire> gil;
  try {
    if (!enabled()) return policy.skipped();
    gil.emplace();
    if (!enabled()) return policy.skipped();
    if (fault_point == FaultPoint::kBefore) inject_callback_fault(stage);
    if constexpr (std::is_void_v<decltype(fn())>) {
      fn();
      if (fault_point == FaultPoint::kAfter) inject_callback_fault(stage);
      return;
    } else {
      auto result = fn();
      if (fault_point == FaultPoint::kAfter) inject_callback_fault(stage);
      return result;
    }
  } catch (py::error_already_set& error) {
    return policy.python(error);
  } catch (const std::exception& error) {
    return policy.standard(error);
  } catch (...) {
    return policy.unknown();
  }
}

}  // namespace detail

// Void C ABI callbacks report failures and never let an exception escape.
template <typename F>
void run_void(const char* stage, const char* context, F&& fn) {
  detail::run(stage, [] { return true; },
              detail::ReportPolicy{stage, context}, std::forward<F>(fn));
}

template <typename Predicate, typename F>
void run_void(const char* stage, const char* context, Predicate&& enabled, F&& fn) {
  detail::run(stage, std::forward<Predicate>(enabled),
              detail::ReportPolicy{stage, context}, std::forward<F>(fn));
}

// Cleanup callbacks inject after releasing their resources so fault injection cannot
// turn a cleanup failure into a leak.
template <typename F>
void run_void_after(const char* stage, const char* context, F&& fn) {
  detail::run(stage, [] { return true; },
              detail::ReportPolicy{stage, context}, std::forward<F>(fn),
              detail::FaultPoint::kAfter);
}

// Some cleanup paths have multiple references and inject only after the final one.
template <typename F>
void run_void_manual(const char* stage, const char* context, F&& fn) {
  detail::run(stage, [] { return true; },
              detail::ReportPolicy{stage, context}, std::forward<F>(fn),
              detail::FaultPoint::kManual);
}

// Value-returning C ABI callbacks use the same policy with an explicit fallback.
template <typename F, typename R>
R run_value(const char* stage, const char* context, F&& fn, R fallback) {
  static_assert(std::is_same_v<decltype(fn()), R>,
                "callback result and fallback types must match");
  return detail::run(stage, [] { return true; },
                     detail::ValueReportPolicy<R>{{stage, context}, fallback},
                     std::forward<F>(fn));
}

// Kernel open/process/close callbacks translate failures into the engine context.
template <typename F>
LMFlowStatus run_status(const char* stage, LMFlowContext* context, F&& fn) {
  static_assert(std::is_same_v<decltype(fn()), LMFlowStatus>,
                "status callback must return LMFlowStatus");
  return detail::run(stage, [] { return true; },
                     detail::StatusPolicy{stage, context}, std::forward<F>(fn));
}

// Contract callbacks report through LMFlowContract instead of a kernel context.
template <typename F>
void run_contract(const char* stage, LMFlowContract* contract, F&& fn) {
  static_assert(std::is_void_v<decltype(fn())>,
                "contract callback must return void");
  detail::run(stage, [] { return true; },
              detail::ContractPolicy{stage, contract}, std::forward<F>(fn));
}

}  // namespace callback
}  // namespace lmflow_python

#endif  // LMFLOW_PYTHON_CALLBACK_H_
