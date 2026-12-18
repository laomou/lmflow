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

void ExpectNoPollerPacket(lmflow::Poller& poller, const char* message,
                             const char* expected_error = "cancelled") {
  try {
    Check(!poller.next_timeout(0), message);
  } catch (const std::runtime_error& error) {
    // A terminated graph reports its terminal cancellation/error instead of a
    // packet. That still proves no aggregate was emitted, but unrelated poller
    // failures must fail the test.
    Check(std::strstr(error.what(), expected_error) != nullptr,
          std::string("unexpected poller error: ") + error.what());
  }
}

lmflow::Packet MakeEmptyBuffer(int32_t dtype, int ndim = 1) {
  LMFlowBuffer buffer{};
  buffer.device = LMFLOW_DEVICE_CPU;
  buffer.dtype = dtype;
  buffer.ndim = ndim;
  const size_t element_size = lmflow_dtype_size(dtype);
  for (int i = 0; i < ndim; ++i) {
    buffer.shape[i] = 0;
    buffer.strides[i] = static_cast<int64_t>(element_size);
  }
  return lmflow::Packet::AdoptBuffer(
      buffer, [](void*) {}, nullptr);
}

lmflow::Packet RunEmptyKernel(const char* name, const char* options,
                              const lmflow::Packet& input) {
  lmflow::KernelRunner runner(name);
  if (options) Check(runner.set_options_json(options).ok(), "empty kernel options failed");
  Check(runner.start().ok(), "empty kernel failed to start");
  Check(runner.add_input(0, input.Clone()).ok(), "empty kernel input failed");
  Check(runner.process(0).ok(), "empty kernel process failed");
  auto output = runner.try_next();
  Check(output.has_value(), "empty kernel produced no output");
  return std::move(*output);
}

void CheckEmptyOutput(const lmflow::Packet& output, int32_t dtype) {
  LMFlowBuffer buffer{};
  Check(output.AsBuffer(&buffer), "empty output is not a buffer");
  Check(buffer.dtype == dtype, "empty output has wrong dtype");
  int64_t count = -1;
  Check(lmflow_bufutil::elem_count(buffer, &count) && count == 0,
        "empty output has wrong shape");
}

void TestEmptyCpuBuffers() {
  auto empty_f64 = MakeEmptyBuffer(LMFLOW_DTYPE_F64);
  CheckEmptyOutput(RunEmptyKernel("CastKernel", R"({"dtype":"f32"})", empty_f64),
                   LMFLOW_DTYPE_F32);
  CheckEmptyOutput(RunEmptyKernel("AffineKernel", nullptr, empty_f64),
                   LMFLOW_DTYPE_F64);
  CheckEmptyOutput(RunEmptyKernel("ClampKernel", nullptr, empty_f64),
                   LMFLOW_DTYPE_F64);
  for (const char* op : {"sum", "mean", "min", "max"}) {
    const std::string options = std::string("{\"op\":\"") + op + "\"}";
    auto output = RunEmptyKernel("ReduceKernel", options.c_str(), empty_f64);
    double value = -1.0;
    Check(output.AsF64(&value) && value == 0.0,
          "empty ReduceKernel must emit the additive identity");
  }
  CheckEmptyOutput(RunEmptyKernel("InvertKernel", nullptr,
                                  MakeEmptyBuffer(LMFLOW_DTYPE_U8, 2)),
                   LMFLOW_DTYPE_U8);
}

const char* kSumGraphYaml = R"(
  nodes:
    - name: sum
      kernel: SumKernel
      input_ports: [in]
      output_ports: [out]
  input_ports: [in]
  output_ports: [out]
)";

void TestSumCloseBehavior() {
  lmflow::Graph normal = lmflow::Graph::from_yaml(kSumGraphYaml);
  lmflow::Poller normal_output = normal.add_poller("out");
  Check(normal.start().ok(), "SumKernel normal graph failed to start");
  lmflow::Input normal_input = normal.input("in");
  Check(normal_input.send(lmflow::Packet::FromI64(4).At(0)).ok(),
        "SumKernel normal input failed");
  Check(normal_input.send(lmflow::Packet::FromI64(7).At(1)).ok(),
        "SumKernel normal second input failed");
  const lmflow::Status normal_status = normal.finish();
  Check(normal_status.ok(), "SumKernel normal finish failed: " +
                                std::to_string(normal_status.code()));
  auto aggregate = normal_output.next_timeout(1000);
  Check(aggregate.has_value(), "SumKernel emitted no normal aggregate");
  int64_t total = 0;
  Check(aggregate->AsI64(&total) && total == 11 &&
            aggregate->Timestamp() == LMFLOW_TS_POST_STREAM,
        "SumKernel normal aggregate has wrong value or timestamp");
  ExpectNoPollerPacket(normal_output,
                        "SumKernel emitted more than one aggregate");

  lmflow::Graph cancelled = lmflow::Graph::from_yaml(kSumGraphYaml);
  lmflow::Poller cancelled_output = cancelled.add_poller("out");
  Check(cancelled.start().ok(), "SumKernel cancel graph failed to start");
  Check(cancelled.input("in").send(lmflow::Packet::FromI64(5).At(0)).ok(),
        "SumKernel cancel input failed");
  cancelled.cancel();
  Check(cancelled.wait_done_timeout(5000).code() == LMFLOW_ERR_CANCELLED,
        "SumKernel cancel graph returned wrong terminal status");
  ExpectNoPollerPacket(cancelled_output,
                        "SumKernel emitted a partial aggregate after cancellation");

  lmflow::Graph failed = lmflow::Graph::from_yaml(R"(
    nodes:
      - name: sum
        kernel: SumKernel
        input_ports: [sum_in]
        output_ports: [sum_out]
      - name: scale
        kernel: ScaleKernel
        input_ports: [scale_in]
        output_ports: [scale_out]
        options: {factor: 2}
    input_ports: [sum_in, scale_in]
    output_ports: [sum_out, scale_out]
  )");
  lmflow::Poller failed_output = failed.add_poller("sum_out");
  Check(failed.start().ok(), "SumKernel error graph failed to start");
  Check(failed.input("sum_in").send(lmflow::Packet::FromI64(5).At(0)).ok(),
        "SumKernel error-graph input failed");
  Check(failed.input("scale_in")
            .send(lmflow::Packet::FromI64(
                std::numeric_limits<int64_t>::max()).At(0)).ok(),
        "SumKernel error trigger input failed");
  Check(failed.wait_done_timeout(5000).code() == LMFLOW_ERR_KERNEL,
        "SumKernel error graph returned wrong terminal status");
  ExpectNoPollerPacket(
      failed_output, "SumKernel emitted a partial aggregate after graph error",
      "integer multiplication overflow");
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
  Check(runner.start().ok(), "StringifyKernel failed to start");
  Check(runner.add_input(0, lmflow::Packet::FromI64(-42)).ok(),
        "StringifyKernel input failed");
  Check(runner.process(0).ok(), "StringifyKernel process failed");
  auto output = runner.try_next();
  Check(output.has_value(), "StringifyKernel produced no output");
  const char* text = nullptr;
  Check(output->AsStr(&text) && text && std::strcmp(text, "-42") == 0,
        "StringifyKernel returned the wrong string");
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

void TestFilterTimestampOverflow() {
  lmflow::KernelRunner runner("FilterKernel");
  Check(runner.set_options_json(R"({"threshold":0})").ok(),
        "FilterKernel options failed");
  Check(runner.start().ok(), "FilterKernel failed to start");
  Check(runner.add_input(0, lmflow::Packet::FromI64(-1)).ok(),
        "FilterKernel input failed");
  const lmflow::Status status =
      runner.process(std::numeric_limits<int64_t>::max());
  if (status.code() != LMFLOW_ERR_KERNEL) {
    throw std::runtime_error("FilterKernel timestamp bound: expected "
                             "LMFLOW_ERR_KERNEL, got " +
                             std::to_string(status.code()));
  }
  const char* error = lmflow_last_error();
  Check(error && std::strstr(error, "overflow"),
        "FilterKernel missing timestamp bound overflow diagnostic");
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
  Check(runner.start().ok(), "CastKernel failed to start");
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
  }
}

void TestClampPreservesI64Endpoints() {
  lmflow::KernelRunner runner("ClampKernel");
  Check(runner.start().ok(), "ClampKernel failed to start");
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
}

}  // namespace

int main() {
  try {
    TestClampRoundBoundaries();
    TestEmptyCpuBuffers();
    TestSumCloseBehavior();
    TestCheckedArithmetic();
    TestStringifyKernel();
    TestFilterTimestampOverflow();
    TestScaleOverflow();
    TestZipOverflow();
    TestBatchSumOverflow();
    TestSumOverflow();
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
