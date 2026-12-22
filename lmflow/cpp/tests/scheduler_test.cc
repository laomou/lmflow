// Integration tests for sticky_inputs, Batch max_wait_ms, and cooperative
// streaming continuation through the C++ RAII host/kernel API (flow.hpp).
#include <cstdlib>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "lmflow/flow.hpp"

#define CHECK(expr)                                                          \
  do {                                                                       \
    if (!(expr)) {                                                           \
      std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__,         \
                   __LINE__, #expr);                                         \
      std::abort();                                                          \
    }                                                                        \
  } while (0)

namespace {

// Sticky-input + batch-timeout kernel: reads batch on port 0, sticky scene on port 1.
class CppStickyBatchKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSetBuiltin(0, LMFLOW_TYPE_STR);
    c.InputSetBuiltin(1, LMFLOW_TYPE_STR);
    c.OutputSetBuiltin(0, LMFLOW_TYPE_STR);
  }

  lmflow::Status Process(lmflow::Context& ctx) override {
    std::string combined;
    size_t n = ctx.InputCount(0);
    for (size_t i = 0; i < n; ++i) {
      const char* s = nullptr;
      if (ctx.InputAt(0, i).AsStr(&s) && s != nullptr) {
        if (!combined.empty()) combined += "+";
        combined += s;
      }
    }
    std::string scene = "<none>";
    if (!ctx.InputIsEmpty(1)) {
      const char* s = nullptr;
      if (ctx.Input(1).AsStr(&s) && s != nullptr) {
        scene = s;
      }
    }
    const std::string out = "[" + scene + "] " + combined;
    ctx.Emit(0, lmflow::Packet::FromStr(out.c_str()).At(ctx.InputTimestamp()));
    return lmflow::Status::Ok();
  }
};

// Cooperative token-streaming kernel: emits 3 tokens per prompt via ContinueStreaming().
class CppTokenStreamKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSetBuiltin(0, LMFLOW_TYPE_STR);
    c.OutputSetBuiltin(0, LMFLOW_TYPE_STR);
  }

  lmflow::Status BeginRun(lmflow::Context&) override {
    last_emitted_ts_ = -1;
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& ctx) override {
    const uint64_t step = ctx.ContinuationStep();
    const char* raw_prompt = nullptr;
    if (!ctx.Input(0).AsStr(&raw_prompt) || raw_prompt == nullptr) {
      return ctx.Fail("expected string prompt");
    }
    const std::string prompt(raw_prompt);
    const int64_t prompt_ts = ctx.InputTimestamp();
    const int64_t next_ts =
        (last_emitted_ts_ >= prompt_ts) ? (last_emitted_ts_ + 1) : prompt_ts;
    last_emitted_ts_ = next_ts;

    const std::string tok = prompt + "#t" + std::to_string(step);
    auto pkt = lmflow::Packet::FromStr(tok.c_str()).At(next_ts);
    pkt.SetMetadata("request_ts", prompt_ts);
    pkt.SetMetadata("token_index", static_cast<int64_t>(step));
    pkt.SetMetadata("is_final", step == 2);
    ctx.Emit(0, std::move(pkt));

    if (step < 2) {
      ctx.ContinueStreaming();
    }
    return lmflow::Status::Ok();
  }

 private:
  int64_t last_emitted_ts_ = -1;
};

void TestStickyAndBatchTimeout() {
  const char* yaml = R"(
nodes:
  - name: fuse
    kernel: CppStickyBatchKernel
    input_ports: [items, scene]
    output_ports: [out]
    input_policy: { type: batch, capacity: 4, max_wait_ms: 40 }
    sticky_inputs:
      - { port: scene, require_initial: false }
input_ports: [items, scene]
output_ports: [out]
)";

  auto graph = lmflow::Graph::from_yaml(yaml);
  auto poller = graph.add_poller("out");
  auto items_in = graph.input("items");
  auto scene_in = graph.input("scene");

  CHECK(graph.start().ok());

  // 1) Partial batch before any sticky value -> flushes on max_wait_ms with "<none>".
  CHECK(items_in.send(lmflow::Packet::FromStr("a").At(1)).ok());
  CHECK(items_in.send(lmflow::Packet::FromStr("b").At(2)).ok());
  auto p1 = poller.next_timeout(2000);
  CHECK(p1.has_value());
  const char* s1 = nullptr;
  CHECK(p1->AsStr(&s1) && s1 != nullptr && std::string(s1) == "[<none>] a+b");

  // 2) Update sticky input; subsequent partial batch flushes with updated sticky.
  CHECK(scene_in.send(lmflow::Packet::FromStr("kitchen").At(5)).ok());
  CHECK(graph.wait_until_idle_timeout(2000).ok());

  CHECK(items_in.send(lmflow::Packet::FromStr("c").At(10)).ok());
  auto p2 = poller.next_timeout(2000);
  CHECK(p2.has_value());
  const char* s2 = nullptr;
  CHECK(p2->AsStr(&s2) && s2 != nullptr && std::string(s2) == "[kitchen] c");

  CHECK(graph.finish().ok());
}

void TestContinueStreamingGraphAndRunner() {
  // 1) KernelRunner cooperative continuation API
  {
    lmflow::KernelRunner runner("CppTokenStreamKernel");
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());
    CHECK(runner.add_input(0, lmflow::Packet::FromStr("hi").At(10)).ok());

    std::vector<std::string> toks;
    std::vector<int64_t> ts_list;

    CHECK(runner.process(10).ok());
    CHECK(runner.wants_continue());
    auto t0 = runner.try_next();
    CHECK(t0.has_value());
    const char* raw = nullptr;
    CHECK(t0->AsStr(&raw) && raw != nullptr);
    toks.emplace_back(raw);
    ts_list.push_back(t0->Timestamp());

    while (runner.wants_continue()) {
      CHECK(runner.continue_process().ok());
      auto tk = runner.try_next();
      CHECK(tk.has_value());
      raw = nullptr;
      CHECK(tk->AsStr(&raw) && raw != nullptr);
      toks.emplace_back(raw);
      ts_list.push_back(tk->Timestamp());
    }
    CHECK(!runner.wants_continue());
    CHECK(toks.size() == 3);
    CHECK(toks[0] == "hi#t0" && toks[1] == "hi#t1" && toks[2] == "hi#t2");
    CHECK(ts_list[0] == 10 && ts_list[1] == 11 && ts_list[2] == 12);

    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());
  }

  // 2) Full Graph streaming + Graph::reset()
  const char* yaml = R"(
nodes:
  - name: gen
    kernel: CppTokenStreamKernel
    input_ports: [prompt]
    output_ports: [tokens]
input_ports: [prompt]
output_ports: [tokens]
)";

  auto graph = lmflow::Graph::from_yaml(yaml);
  auto poller = graph.add_poller("tokens");
  auto in = graph.input("prompt");
  CHECK(graph.start().ok());

  CHECK(in.send(lmflow::Packet::FromStr("p1").At(10)).ok());
  CHECK(in.send(lmflow::Packet::FromStr("p2").At(11)).ok());
  CHECK(graph.close_input("prompt").ok());

  std::vector<std::string> got;
  std::vector<int64_t> got_ts;
  while (auto pkt = poller.next()) {
    const char* s = nullptr;
    CHECK(pkt->AsStr(&s) && s != nullptr);
    got.emplace_back(s);
    got_ts.push_back(pkt->Timestamp());
  }
  CHECK(graph.wait_done().ok());
  CHECK(got.size() == 6);
  CHECK(got[0] == "p1#t0" && got[2] == "p1#t2");
  CHECK(got[3] == "p2#t0" && got[5] == "p2#t2");
  for (size_t i = 1; i < got_ts.size(); ++i) {
    CHECK(got_ts[i] > got_ts[i - 1]);
  }

  // Reset and run a second session
  CHECK(graph.reset().ok());
  CHECK(graph.start().ok());
  CHECK(in.send(lmflow::Packet::FromStr("p3").At(1)).ok());
  CHECK(graph.close_input("prompt").ok());
  int count = 0;
  while (auto pkt = poller.next()) {
    (void)pkt;
    ++count;
  }
  CHECK(graph.wait_done().ok());
  CHECK(count == 3);
}

}  // namespace

int main() {
  CHECK(lmflow::RegisterKernel<CppStickyBatchKernel>("CppStickyBatchKernel") == LMFLOW_OK);
  CHECK(lmflow::RegisterKernel<CppTokenStreamKernel>("CppTokenStreamKernel") == LMFLOW_OK);

  TestStickyAndBatchTimeout();
  TestContinueStreamingGraphAndRunner();

  std::printf("scheduler_test: ALL PASSED\n");
  return 0;
}
