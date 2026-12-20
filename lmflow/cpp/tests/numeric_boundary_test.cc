#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "buffer_util.hpp"
#include "integer_util.hpp"
#include "lmflow/flow.hpp"

namespace {

void Check(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

lmflow::Packet MakeF64(std::initializer_list<double> values) {
  const std::vector<int64_t> shape{static_cast<int64_t>(values.size())};
  LMFlowBuffer buffer{};
  lmflow::Packet packet =
      lmflow::Packet::NewBuffer(1, shape.data(), LMFLOW_DTYPE_F64, &buffer);
  auto* data = static_cast<double*>(buffer.data);
  size_t index = 0;
  for (double value : values) data[index++] = value;
  return packet;
}

lmflow::Packet MakeI64(std::initializer_list<int64_t> values) {
  const std::vector<int64_t> shape{static_cast<int64_t>(values.size())};
  LMFlowBuffer buffer{};
  lmflow::Packet packet =
      lmflow::Packet::NewBuffer(1, shape.data(), LMFLOW_DTYPE_I64, &buffer);
  auto* data = static_cast<int64_t*>(buffer.data);
  size_t index = 0;
  for (int64_t value : values) data[index++] = value;
  return packet;
}

void ReleaseEmptyBuffer(void*) {}

lmflow::Packet MakeEmptyCpuBuffer(int32_t dtype) {
  LMFlowBuffer buffer{};
  buffer.device = LMFLOW_DEVICE_CPU;
  buffer.dtype = dtype;
  buffer.ndim = 2;
  buffer.shape[0] = 0;
  buffer.shape[1] = 3;
  buffer.strides[0] = 3 * static_cast<int64_t>(lmflow_dtype_size(dtype));
  buffer.strides[1] = static_cast<int64_t>(lmflow_dtype_size(dtype));
  return lmflow::Packet::AdoptBuffer(buffer, ReleaseEmptyBuffer, nullptr);
}

void TestEmptyCpuBuffers() {
  struct BufferCase {
    const char* name;
    const char* options;
    int32_t input_dtype;
  };
  const BufferCase cases[] = {
      {"CastKernel", R"({"dtype":"f32"})", LMFLOW_DTYPE_F32},
      {"AffineKernel", R"({"scale":2,"shift":1})", LMFLOW_DTYPE_F32},
      {"ClampKernel", R"({"min":0,"max":1})", LMFLOW_DTYPE_F32},
      {"InvertKernel", "{}", LMFLOW_DTYPE_U8},
  };
  for (const auto& item : cases) {
    lmflow::KernelRunner runner(item.name);
    Check(runner.set_options_json(item.options).ok(),
          std::string(item.name) + " empty-buffer options failed");
    Check(runner.initialize().ok() && runner.begin_run().ok(),
          std::string(item.name) + " empty-buffer initialize failed");
    Check(runner.add_input(0, MakeEmptyCpuBuffer(item.input_dtype)).ok(),
          std::string(item.name) + " empty-buffer input failed");
    Check(runner.process(0).ok(),
          std::string(item.name) + " rejected a zero-element CPU buffer");
    auto output = runner.try_next();
    Check(output.has_value(), std::string(item.name) + " produced no empty output");
    LMFlowBuffer buffer{};
    Check(output->AsBuffer(&buffer),
          std::string(item.name) + " empty output is not a buffer");
    int64_t count = -1;
    Check(lmflow_bufutil::elem_count(buffer, &count) && count == 0,
          std::string(item.name) + " empty output has the wrong element count");
    Check(runner.end_run().ok() && runner.shutdown().ok(),
          std::string(item.name) + " empty-buffer cleanup failed");
  }

  lmflow::KernelRunner runner("ReduceKernel");
  Check(runner.set_options_json(R"({"op":"sum"})").ok(),
        "ReduceKernel empty-buffer options failed");
  Check(runner.initialize().ok() && runner.begin_run().ok(),
        "ReduceKernel empty-buffer initialize failed");
  Check(runner.add_input(0, MakeEmptyCpuBuffer(LMFLOW_DTYPE_F32)).ok(),
        "ReduceKernel empty-buffer input failed");
  Check(runner.process(0).ok(),
        "ReduceKernel rejected a zero-element CPU buffer");
  auto output = runner.try_next();
  Check(output.has_value(), "ReduceKernel produced no empty reduction");
  double value = -1.0;
  Check(output->AsF64(&value) && value == 0.0,
        "ReduceKernel empty reduction must be zero");
  Check(runner.end_run().ok() && runner.shutdown().ok(),
        "ReduceKernel empty-buffer cleanup failed");
}

void TestSumTerminationOutput() {
  const uint32_t kinds[] = {LMFLOW_TERMINATION_NORMAL, LMFLOW_TERMINATION_ERROR,
                            LMFLOW_TERMINATION_CANCELLED};
  for (uint32_t kind : kinds) {
    lmflow::KernelRunner runner("SumKernel");
    Check(runner.initialize().ok() && runner.begin_run().ok(),
          "SumKernel termination test failed to initialize");
    Check(runner.add_input(0, lmflow::Packet::FromI64(7)).ok(),
          "SumKernel termination test input failed");
    Check(runner.process(0).ok(), "SumKernel termination test process failed");
    Check(runner.end_run(kind, kind == LMFLOW_TERMINATION_ERROR ? "injected" : nullptr).ok(),
          "SumKernel termination test end_run failed");
    auto output = runner.try_next();
    if (kind == LMFLOW_TERMINATION_NORMAL) {
      Check(output.has_value(), "SumKernel normal termination produced no aggregate");
      int64_t value = 0;
      Check(output->AsI64(&value) && value == 7,
            "SumKernel normal termination aggregate is wrong");
    } else {
      Check(!output.has_value(),
            "SumKernel published an aggregate for abnormal termination");
    }
    Check(runner.shutdown().ok(), "SumKernel termination test shutdown failed");
  }
}

void TestClampRoundBoundaries() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  constexpr int64_t i64_max = std::numeric_limits<int64_t>::max();
  constexpr int64_t i64_min = std::numeric_limits<int64_t>::min();
  const double two_to_63 =
      9223372036854775808.0;  // 2^63,INT64_MAX 转 double 后的值
  const double below_two_to_63 = std::nextafter(two_to_63, 0.0);

  Check(lmflow_bufutil::clamp_round<int64_t>(nan) == 0,
        "NaN must convert to zero");
  Check(lmflow_bufutil::clamp_round<int64_t>(inf) == i64_max,
        "positive infinity must saturate to INT64_MAX");
  Check(lmflow_bufutil::clamp_round<int64_t>(-inf) == i64_min,
        "negative infinity must saturate to INT64_MIN");
  Check(lmflow_bufutil::clamp_round<int64_t>(two_to_63) == i64_max,
        "2^63 must saturate to INT64_MAX without an out-of-range cast");
  Check(lmflow_bufutil::clamp_round<int64_t>(below_two_to_63) == i64_max - 1023,
        "largest double below 2^63 must remain representable");
  Check(lmflow_bufutil::clamp_round<int64_t>(-two_to_63) == i64_min,
        "-2^63 must remain representable");
  Check(lmflow_bufutil::clamp_round<int64_t>(1.5) == 2,
        "fractional values must still round to nearest");
  Check(lmflow_bufutil::clamp_round<uint8_t>(-1.0) == 0,
        "negative values must saturate unsigned targets at zero");
  Check(lmflow_bufutil::clamp_round<uint8_t>(256.0) == 255,
        "large values must saturate unsigned targets at their maximum");
}

void TestCheckedArithmetic() {
  constexpr int64_t hi = std::numeric_limits<int64_t>::max();
  constexpr int64_t lo = std::numeric_limits<int64_t>::min();
  int64_t out = 0;

  Check(!lmflow_numeric::checked_add_i64(hi, 1, out),
        "INT64_MAX + 1 must fail");
  Check(!lmflow_numeric::checked_add_i64(lo, -1, out),
        "INT64_MIN - 1 must fail");
  Check(lmflow_numeric::checked_add_i64(hi, 0, out) && out == hi,
        "INT64_MAX + 0 must succeed");
  Check(lmflow_numeric::checked_add_i64(lo, 0, out) && out == lo,
        "INT64_MIN + 0 must succeed");
  Check(lmflow_numeric::checked_add_i64(hi, -1, out) && out == hi - 1,
        "in-range addition must preserve the result");

  struct MulCase {
    int64_t a;
    int64_t b;
    bool ok;
    int64_t expected;
  };
  const MulCase cases[] = {
      {0, lo, true, 0},    {lo, 0, true, 0},   {hi, 0, true, 0},
      {hi, 1, true, hi},   {lo, 1, true, lo},  {1, lo, true, lo},
      {hi, -1, true, -hi}, {-2, -3, true, 6},  {3, 4, true, 12},
      {-3, 4, true, -12},  {3, -4, true, -12}, {hi, 2, false, 0},
      {2, hi, false, 0},   {lo, 2, false, 0},  {2, lo, false, 0},
      {lo, -1, false, 0},  {-1, lo, false, 0}, {lo, -2, false, 0},
      {-2, lo, false, 0},
  };
  for (const MulCase& item : cases) {
    out = 0;
    const bool ok = lmflow_numeric::checked_mul_i64(item.a, item.b, out);
    Check(ok == item.ok, "checked_mul_i64 returned the wrong validity");
    if (ok)
      Check(out == item.expected, "checked_mul_i64 returned the wrong product");
  }
}

void TestStringifyKernel() {
  lmflow::KernelRunner runner("StringifyKernel");
  Check(runner.initialize().ok() && runner.begin_run().ok(),
        "StringifyKernel failed to initialize");
  Check(runner.add_input(0, lmflow::Packet::FromI64(-42)).ok(),
        "StringifyKernel input failed");
  Check(runner.process(0).ok(), "StringifyKernel process failed");
  auto output = runner.try_next();
  Check(output.has_value(), "StringifyKernel produced no output");
  const char* text = nullptr;
  Check(output->AsStr(&text) && text && std::strcmp(text, "-42") == 0,
        "StringifyKernel returned the wrong string");
  Check(runner.end_run().ok() && runner.shutdown().ok(),
        "StringifyKernel cleanup failed");
}

void ExpectOverflow(lmflow::Graph& graph, const std::string& context) {
  graph.close_all_inputs();
  const lmflow::Status status = graph.wait_done_timeout(5000);
  if (status.code() != LMFLOW_ERR_KERNEL) {
    throw std::runtime_error(context + ": expected LMFLOW_ERR_KERNEL, got " +
                             std::to_string(status.code()));
  }
  const char* error = graph.last_error();
  if (!error || !std::strstr(error, "overflow")) {
    throw std::runtime_error(context + ": missing overflow diagnostic: " +
                             std::string(error ? error : "<null>"));
  }
}

void TestFilterRejectsNonStreamTimestamp() {
  lmflow::KernelRunner runner("FilterKernel");
  Check(runner.set_options_json(R"({"threshold":0})").ok(),
        "FilterKernel options failed");
  Check(runner.initialize().ok() && runner.begin_run().ok(),
        "FilterKernel failed to initialize");
  Check(runner.add_input(0, lmflow::Packet::FromI64(-1)).ok(),
        "FilterKernel input failed");
  const lmflow::Status status =
      runner.process(std::numeric_limits<int64_t>::max());
  if (status.code() != LMFLOW_ERR_INVALID_ARG) {
    throw std::runtime_error("FilterKernel non-stream timestamp: expected "
                             "LMFLOW_ERR_INVALID_ARG, got " +
                             std::to_string(status.code()));
  }
  const char* error = lmflow_last_error();
  Check(error && std::strstr(error, "timestamp"),
        "FilterKernel missing non-stream timestamp diagnostic");
  Check(runner.end_run().ok() && runner.shutdown().ok(),
        "FilterKernel cleanup failed");
}

void TestScaleOverflow() {
  for (int64_t value : {std::numeric_limits<int64_t>::max(),
                        std::numeric_limits<int64_t>::min()}) {
    lmflow::Graph graph = lmflow::Graph::from_yaml(R"(
      nodes:
        - name: scale
          kernel: ScaleKernel
          input_ports: [in]
          output_ports: [out]
          options: {factor: 2}
      input_ports: [in]
      output_ports: [out]
    )");
    Check(graph.start().ok(), "ScaleKernel graph failed to start");
    lmflow::Input input = graph.input("in");
    Check(input.send(lmflow::Packet::FromI64(value).At(0)).ok(),
          "ScaleKernel input send failed");
    ExpectOverflow(graph, "ScaleKernel");
  }
}

void TestZipOverflow() {
  const std::pair<int64_t, int64_t> cases[] = {
      {std::numeric_limits<int64_t>::max(), 1},
      {std::numeric_limits<int64_t>::min(), -1},
  };
  for (const auto& item : cases) {
    lmflow::Graph graph = lmflow::Graph::from_yaml(R"(
      nodes:
        - name: zip
          kernel: ZipKernel
          input_ports: [A, B]
          output_ports: [out]
      input_ports: [A, B]
      output_ports: [out]
    )");
    Check(graph.start().ok(), "ZipKernel graph failed to start");
    lmflow::Input left = graph.input("A");
    lmflow::Input right = graph.input("B");
    Check(left.send(lmflow::Packet::FromI64(item.first).At(0)).ok(),
          "ZipKernel left send failed");
    Check(right.send(lmflow::Packet::FromI64(item.second).At(0)).ok(),
          "ZipKernel right send failed");
    ExpectOverflow(graph, "ZipKernel");
  }
}

void RunZipPortLayout(const char* node_ports, const char* graph_ports,
                       const char* context) {
  const std::string yaml =
      "nodes:\n"
      "  - name: zip\n"
      "    kernel: ZipKernel\n"
      "    input_ports: [" +
      std::string(node_ports) +
      "]\n"
      "    output_ports: [out]\n"
      "input_ports: [" +
      std::string(graph_ports) +
      "]\n"
      "output_ports: [out]\n";
  lmflow::Graph graph = lmflow::Graph::from_yaml(yaml.c_str());
  lmflow::Poller poller = graph.add_poller("out");
  Check(graph.start().ok(), std::string(context) + " graph failed to start");
  lmflow::Input left = graph.input("left");
  lmflow::Input right = graph.input("right");
  Check(left.send(lmflow::Packet::FromI64(10).At(0)).ok(),
        std::string(context) + " left send failed");
  Check(right.send(lmflow::Packet::FromI64(20).At(0)).ok(),
        std::string(context) + " right send failed");
  auto output = poller.next_timeout(5000);
  Check(output.has_value(), std::string(context) + " produced no output");
  int64_t value = 0;
  Check(output->AsI64(&value), std::string(context) + " output is not I64");
  Check(value == 30, std::string(context) + " resolved duplicate inputs: got " +
                         std::to_string(value));
  Check(graph.finish().ok(), std::string(context) + " graph failed to finish");
  Check(!poller.next_timeout(0).has_value(),
        std::string(context) + " produced more than one output");
}

void TestZipPortLayouts() {
  struct Layout {
    const char* node_ports;
    const char* graph_ports;
    const char* name;
  };
  const Layout cases[] = {
      {R"("A:left", "B:right")", "left, right", "fully tagged"},
      {R"("B:right", "A:left")", "left, right", "fully tagged reversed"},
      {"left, right", "left, right", "fully untagged"},
      {R"("A:left", right)", "left, right", "partial A at index 0"},
      {R"(left, "B:right")", "left, right", "partial B at index 1"},
      {R"("B:right", left)", "right, left", "partial B at index 0"},
      {R"(left, "A:right")", "left, right", "partial A at index 1"},
  };
  for (const auto& item : cases) {
    RunZipPortLayout(item.node_ports, item.graph_ports, item.name);
  }
}

void TestBatchSumOverflow() {
  const std::pair<int64_t, int64_t> cases[] = {
      {std::numeric_limits<int64_t>::max(), 1},
      {std::numeric_limits<int64_t>::min(), -1},
  };
  for (const auto& item : cases) {
    lmflow::Graph graph = lmflow::Graph::from_yaml(R"(
      nodes:
        - name: batch
          kernel: BatchSumKernel
          input_ports: [in]
          output_ports: [out]
          input_policy: {type: batch, capacity: 2}
      input_ports: [in]
      output_ports: [out]
    )");
    Check(graph.start().ok(), "BatchSumKernel graph failed to start");
    lmflow::Input input = graph.input("in");
    Check(input.send(lmflow::Packet::FromI64(item.first).At(0)).ok(),
          "BatchSumKernel first send failed");
    Check(input.send(lmflow::Packet::FromI64(item.second).At(1)).ok(),
          "BatchSumKernel second send failed");
    ExpectOverflow(graph, "BatchSumKernel");
  }
}

void TestSumOverflow() {
  const std::pair<int64_t, int64_t> cases[] = {
      {std::numeric_limits<int64_t>::max(), 1},
      {std::numeric_limits<int64_t>::min(), -1},
  };
  for (const auto& item : cases) {
    lmflow::Graph graph = lmflow::Graph::from_yaml(R"(
      nodes:
        - name: sum
          kernel: SumKernel
          input_ports: [in]
          output_ports: [out]
      input_ports: [in]
      output_ports: [out]
    )");
    Check(graph.start().ok(), "SumKernel graph failed to start");
    lmflow::Input input = graph.input("in");
    Check(input.send(lmflow::Packet::FromI64(item.first).At(0)).ok(),
          "SumKernel first send failed");
    Check(input.send(lmflow::Packet::FromI64(item.second).At(1)).ok(),
          "SumKernel second send failed");
    ExpectOverflow(graph, "SumKernel");
  }
}

void TestRangeSourceAndSumReset() {
  lmflow::Graph graph = lmflow::Graph::from_yaml(R"(
    nodes:
      - name: range
        kernel: RangeSourceKernel
        output_ports: [value]
        options: {count: 4}
      - name: sum
        kernel: SumKernel
        input_ports: [value]
        output_ports: [total]
    input_ports: []
    output_ports: [total]
  )");
  lmflow::Poller poller = graph.add_poller("total");
  const auto run = [&](int64_t expected_sum, const char* name) {
    Check(graph.start().ok(), std::string(name) + " start failed");
    Check(graph.finish().ok(), std::string(name) + " finish failed");
    auto output = poller.next_timeout(5000);
    Check(output.has_value(), std::string(name) + " produced no sum");
    int64_t value = 0;
    Check(output->AsI64(&value), std::string(name) + " output is not I64");
    Check(value == expected_sum, std::string(name) + " retained prior-session state");
    Check(!poller.next_timeout(0).has_value(),
          std::string(name) + " produced more than one sum");
  };

  run(6, "first RangeSource/Sum run");
  Check(graph.reset().ok(), "RangeSource/Sum graph reset failed");
  run(6, "second RangeSource/Sum run");
}

void TestFeedbackAddOverflow() {
  const std::pair<int64_t, int64_t> cases[] = {
      {std::numeric_limits<int64_t>::max(), 1},
      {std::numeric_limits<int64_t>::min(), -1},
  };
  for (const auto& item : cases) {
    lmflow::Graph graph = lmflow::Graph::from_yaml(R"(
      nodes:
        - name: acc
          kernel: FeedbackAddKernel
          input_ports: [in, out]
          output_ports: [out]
          back_edges: [out]
      input_ports: [in]
      output_ports: [out]
    )");
    Check(graph.start().ok(), "FeedbackAddKernel graph failed to start");
    lmflow::Input input = graph.input("in");
    Check(input.send(lmflow::Packet::FromI64(item.first).At(0)).ok(),
          "FeedbackAddKernel first send failed");
    Check(input.send(lmflow::Packet::FromI64(item.second).At(1)).ok(),
          "FeedbackAddKernel second send failed");
    ExpectOverflow(graph, "FeedbackAddKernel");
  }
}

void TestCastIntegerBoundaries() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  const double two_to_63 = 9223372036854775808.0;
  const int64_t expected[] = {0,
                              std::numeric_limits<int64_t>::max(),
                              std::numeric_limits<int64_t>::min(),
                              std::numeric_limits<int64_t>::max(),
                              std::numeric_limits<int64_t>::min(),
                              std::numeric_limits<int64_t>::max() - 1023,
                              2};

  lmflow::KernelRunner runner("CastKernel");
  Check(runner.set_options_json(R"({"dtype":"i64"})").ok(),
        "CastKernel options failed");
  Check(runner.initialize().ok() && runner.begin_run().ok(),
        "CastKernel failed to initialize");
  Check(runner
            .add_input(0, MakeF64({nan, inf, -inf, two_to_63, -two_to_63,
                                   std::nextafter(two_to_63, 0.0), 1.5}))
            .ok(),
        "CastKernel input failed");
  Check(runner.process(0).ok(), "CastKernel process failed");
  auto output = runner.try_next();
  Check(output.has_value(), "CastKernel produced no output");
  LMFlowBuffer buffer{};
  Check(output->AsBuffer(&buffer), "CastKernel output is not a buffer");
  Check(buffer.dtype == LMFLOW_DTYPE_I64, "CastKernel output dtype is not I64");
  const auto* actual = static_cast<const int64_t*>(buffer.data);
  for (size_t i = 0; i < sizeof(expected) / sizeof(expected[0]); ++i) {
    Check(actual[i] == expected[i],
          "CastKernel returned the wrong integer boundary");
  Check(runner.end_run().ok() && runner.shutdown().ok(),
        "CastKernel cleanup failed");
  }
}

void TestClampPreservesI64Endpoints() {
  lmflow::KernelRunner runner("ClampKernel");
  Check(runner.initialize().ok() && runner.begin_run().ok(),
        "ClampKernel failed to initialize");
  Check(runner
            .add_input(0, MakeI64({std::numeric_limits<int64_t>::max(),
                                   std::numeric_limits<int64_t>::min()}))
            .ok(),
        "ClampKernel input failed");
  Check(runner.process(0).ok(), "ClampKernel process failed");
  auto output = runner.try_next();
  Check(output.has_value(), "ClampKernel produced no output");
  LMFlowBuffer buffer{};
  Check(output->AsBuffer(&buffer), "ClampKernel output is not a buffer");
  Check(buffer.dtype == LMFLOW_DTYPE_I64,
        "ClampKernel output dtype is not I64");
  const auto* actual = static_cast<const int64_t*>(buffer.data);
  Check(actual[0] == std::numeric_limits<int64_t>::max(),
        "ClampKernel changed INT64_MAX");
  Check(actual[1] == std::numeric_limits<int64_t>::min(),
        "ClampKernel changed INT64_MIN");
  Check(runner.end_run().ok() && runner.shutdown().ok(),
        "ClampKernel cleanup failed");
}

}  // namespace

int main() {
  try {
    TestClampRoundBoundaries();
    TestCheckedArithmetic();
    TestEmptyCpuBuffers();
    TestSumTerminationOutput();
    TestStringifyKernel();
    TestFilterRejectsNonStreamTimestamp();
    TestScaleOverflow();
    TestZipOverflow();
    TestZipPortLayouts();
    TestBatchSumOverflow();
    TestSumOverflow();
    TestRangeSourceAndSumReset();
    TestFeedbackAddOverflow();
    TestCastIntegerBoundaries();
    TestClampPreservesI64Endpoints();
    std::puts("numeric_boundary_test: ok");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "numeric_boundary_test: %s\n", error.what());
    return 1;
  }
}
