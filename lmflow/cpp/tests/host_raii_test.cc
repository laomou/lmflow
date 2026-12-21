// End-to-end coverage for the flow.hpp C++ RAII host API.
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "lmflow/flow.hpp"

static_assert(!std::is_copy_constructible<lmflow::Graph>::value);
static_assert(std::is_move_constructible<lmflow::Graph>::value);
static_assert(!std::is_copy_constructible<lmflow::Input>::value);
static_assert(std::is_move_constructible<lmflow::Input>::value);
static_assert(!std::is_copy_constructible<lmflow::Poller>::value);
static_assert(std::is_move_constructible<lmflow::Poller>::value);

namespace {
int g_throwing_destructor_calls = 0;

struct ThrowingDestructorKernel : lmflow::Kernel {
  ~ThrowingDestructorKernel() noexcept(false) override {
    ++g_throwing_destructor_calls;
    throw std::runtime_error("host RAII destructor boom");
  }
  lmflow::Status Process(lmflow::Context&) override { return lmflow::Status::Ok(); }
};

struct FailingProcessKernel : lmflow::Kernel {
  lmflow::Status Process(lmflow::Context& cc) override {
    return cc.Fail("stale run failure sentinel");
  }
};
}  // namespace

int main() {
  const char* yaml = R"(
nodes:
  - { name: pass, kernel: PassThroughKernel, input_ports: [in], output_ports: [out] }
input_ports: [in]
output_ports: [out]
)";

  try {
    if (lmflow::RegisterKernel<ThrowingDestructorKernel>(
            "HostRaiiThrowingDestructor") != LMFLOW_OK ||
        lmflow::RegisterKernel<FailingProcessKernel>(
            "HostRaiiFailingProcess") != LMFLOW_OK) {
      std::fprintf(stderr, "test kernel registration failed: %s\n",
                   lmflow_last_error());
      return 9;
    }

    {
      lmflow::KernelRunner runner("PassThroughKernel");
      if (!runner.initialize().ok() || !runner.begin_run().ok() ||
          !runner.add_input(0, lmflow::Packet::FromI64(17).At(9)).ok() ||
          !runner.process(9).ok()) {
        std::fprintf(stderr, "kernel runner failed: %s\n", lmflow_last_error());
        return 1;
      }
      auto packet = runner.try_next();
      int64_t value = 0;
      if (!packet || !packet->AsI64(&value) || value != 17 || packet->Timestamp() != 9) {
        std::fprintf(stderr, "unexpected kernel runner output\n");
        return 2;
      }
      if (!runner.end_run().ok() || !runner.shutdown().ok()) return 3;
    }

    lmflow::Graph graph = lmflow::Graph::from_yaml(yaml);
    lmflow::Poller poller = graph.add_poller("out");
    lmflow::Input input = graph.input("in");

    if (!graph.start().ok()) {
      std::fprintf(stderr, "start failed: %s\n", lmflow_last_error());
      return 1;
    }
    if (poller.next_timeout(0).has_value()) {
      std::fprintf(stderr, "unexpected packet before send\n");
      return 2;
    }
    if (!input.send(lmflow::Packet::FromI64(42).At(7)).ok()) {
      std::fprintf(stderr, "send failed: %s\n", lmflow_last_error());
      return 3;
    }

    std::optional<lmflow::Packet> output = poller.next();
    int64_t value = 0;
    if (!output || !output->AsI64(&value) || value != 42 || output->Timestamp() != 7) {
      std::fprintf(stderr, "unexpected output\n");
      return 4;
    }

    if (!graph.finish().ok()) {
      std::fprintf(stderr, "finish failed: %s\n", graph.last_error());
      return 5;
    }
    if (graph.state() != LMFLOW_STATE_TERMINATED) {
      std::fprintf(stderr, "unexpected terminal state\n");
      return 6;
    }

    lmflow::Graph cancelled = lmflow::Graph::from_yaml(yaml);
    if (!cancelled.start().ok() || !cancelled.stop().ok()) {
      std::fprintf(stderr, "stop failed: %s\n", cancelled.last_error());
      return 7;
    }

    // Graph teardown reaches the vtable destroy callback. A noexcept(false)
    // kernel destructor must be contained there rather than unwinding into Rust.
    const char* throwing_yaml = R"(
nodes:
  - { name: throwing, kernel: HostRaiiThrowingDestructor, input_ports: [in], output_ports: [out] }
input_ports: [in]
output_ports: [out]
)";
    {
      lmflow::Graph throwing = lmflow::Graph::from_yaml(throwing_yaml);
      if (!throwing.start().ok() || !throwing.finish().ok()) {
        std::fprintf(stderr, "throwing-destructor graph failed: %s\n",
                     throwing.last_error());
        return 10;
      }
    }
    if (g_throwing_destructor_calls != 1) {
      std::fprintf(stderr, "throwing kernel destructor ran %d times\n",
                   g_throwing_destructor_calls);
      return 11;
    }

    // After a failed run, subsequent Graph::input / add_poller errors must surface
    // the immediate port lookup error rather than the stale run error.
    const char* failing_yaml = R"(
nodes:
  - { name: fail, kernel: HostRaiiFailingProcess, input_ports: [in], output_ports: [out] }
input_ports: [in]
output_ports: [out]
)";
    lmflow::Graph failed_graph = lmflow::Graph::from_yaml(failing_yaml);
    lmflow::Input failed_in = failed_graph.input("in");
    if (!failed_graph.start().ok()) return 12;
    (void)failed_in.send(lmflow::Packet::FromI64(1).At(0));
    failed_graph.close_all_inputs();
    if (failed_graph.wait_done().ok()) return 13;
    bool caught_port_err = false;
    try {
      (void)failed_graph.input("no_such_port");
    } catch (const std::runtime_error& error) {
      caught_port_err = true;
      const std::string message = error.what();
      if (message.find("stale run failure sentinel") != std::string::npos) {
        std::fprintf(stderr, "Graph::input reported stale run error: %s\n",
                     message.c_str());
        return 14;
      }
      if (message.find("no_such_port") == std::string::npos) {
        std::fprintf(stderr, "Graph::input error missing port name: %s\n",
                     message.c_str());
        return 15;
      }
    }
    if (!caught_port_err) return 16;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 8;
  }

  return 0;
}
