#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>

#include <lmflow/flow.hpp>

#include "jsonl_kernel.hpp"

namespace lmflow_jsonl {
LMFLOW_REGISTER_KERNEL_AS(JsonlSourceKernel, "JsonlSource");
LMFLOW_REGISTER_KERNEL_AS(JsonlSinkKernel, "JsonlSink");
}  // namespace lmflow_jsonl

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": "   \
                << #cond << "\n";                                              \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

namespace {

using GraphPtr = std::unique_ptr<LMFlowGraph, decltype(&lmflow_graph_free)>;

std::filesystem::path MakeTempPath(const std::string& suffix) {
  static uint64_t sequence = 0;
  const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
  return std::filesystem::temp_directory_path() /
         ("lmflow-jsonl-" + std::to_string(tick) + "-" +
          std::to_string(sequence++) + suffix);
}

void WriteText(const std::filesystem::path& path, const std::string& text) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  CHECK(output.good());
  output.write(text.data(), static_cast<std::streamsize>(text.size()));
  CHECK(output.good());
}

std::string ReadText(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  CHECK(input.good());
  std::ostringstream contents;
  contents << input.rdbuf();
  return contents.str();
}

std::string JsonEscape(const std::string& input) {
  std::string escaped;
  escaped.reserve(input.size());
  for (char c : input) {
    if (c == '\\' || c == '"') escaped.push_back('\\');
    escaped.push_back(c);
  }
  return escaped;
}

std::string OptionsFor(const std::filesystem::path& path,
                       const std::string& extra = {}) {
  return "{\"path\":\"" + JsonEscape(path.string()) + "\"" + extra + "}";
}

std::optional<lmflow::Packet> Next(lmflow::KernelRunner& runner) {
  return runner.try_next(0);
}

void TestSourceSequentialAndReset() {
  const auto path = MakeTempPath(".jsonl");
  WriteText(path, "{\"id\":1}\r\n{\"id\":2}\n{\"id\":3}\n");

  lmflow::KernelRunner runner("JsonlSource", 0, 1);
  CHECK(runner.set_options_json(OptionsFor(path).c_str()).ok());
  CHECK(runner.initialize().ok());

  for (int64_t run = 0; run < 2; ++run) {
    CHECK(runner.begin_run().ok());
    for (int64_t index = 0; index < 3; ++index) {
      CHECK(runner.process(index * 10).ok());
      auto packet = Next(runner);
      CHECK(packet.has_value());
      const char* text = nullptr;
      CHECK(packet->AsStr(&text));
      CHECK(std::string(text) == "{\"id\":" + std::to_string(index + 1) + "}");
      CHECK(packet->Timestamp() == index);
    }
    CHECK(runner.process(100).ok());
    CHECK(!Next(runner).has_value());
    CHECK(runner.end_run().ok());
  }

  CHECK(runner.shutdown().ok());
  CHECK(runner.shutdown().ok());
  std::filesystem::remove(path);
}

void TestSourceTimestampAndSkip() {
  const auto path = MakeTempPath(".jsonl");
  const std::string max_i64 = std::to_string(std::numeric_limits<int64_t>::max());
  WriteText(path,
            "{\"ts\":1000000,\"value\":\"a\"}\n"
            "this is not json\n"
            "{\"value\":\"missing timestamp\"}\n"
            "{\"ts\":1000000,\"value\":\"duplicate\"}\n"
            "{\"ts\":999999,\"value\":\"decreasing\"}\n"
            "{\"ts\":" + max_i64 + ",\"value\":\"above_ts_max\"}\n"
            "{\"ts\":1000001,\"value\":\"b\"}\n");

  lmflow::KernelRunner runner("JsonlSource", 0, 1);
  CHECK(runner.set_options_json(OptionsFor(
            path, ",\"timestamp_field\":\"ts\",\"on_error\":\"skip\"").c_str())
            .ok());
  CHECK(runner.initialize().ok());
  CHECK(runner.begin_run().ok());

  CHECK(runner.process(0).ok());
  auto first = Next(runner);
  CHECK(first.has_value());
  const char* first_text = nullptr;
  CHECK(first->AsStr(&first_text));
  CHECK(std::string(first_text) == "{\"ts\":1000000,\"value\":\"a\"}");
  CHECK(first->Timestamp() == 1000000);

  CHECK(runner.process(1).ok());
  auto second = Next(runner);
  CHECK(second.has_value());
  const char* second_text = nullptr;
  CHECK(second->AsStr(&second_text));
  CHECK(std::string(second_text) == "{\"ts\":1000001,\"value\":\"b\"}");
  CHECK(second->Timestamp() == 1000001);

  CHECK(runner.process(2).ok());
  CHECK(!Next(runner).has_value());
  CHECK(runner.end_run().ok());
  CHECK(runner.shutdown().ok());

  lmflow::KernelRunner failing("JsonlSource", 0, 1);
  CHECK(failing.set_options_json(OptionsFor(
            path, ",\"timestamp_field\":\"ts\",\"on_error\":\"fail\"").c_str())
            .ok());
  CHECK(failing.initialize().ok());
  CHECK(failing.begin_run().ok());
  CHECK(failing.process(0).ok());
  CHECK(Next(failing).has_value());
  CHECK(!failing.process(1).ok());
  CHECK(failing.end_run(LMFLOW_TERMINATION_ERROR, "malformed input").ok());
  CHECK(failing.shutdown().ok());

  std::filesystem::remove(path);
}

void TestSourceStrictMonotonicAndRangeValidation() {
  // Decreasing timestamps fail under on_error: fail.
  {
    const auto path = MakeTempPath(".jsonl");
    WriteText(path, "{\"ts\":20}\n{\"ts\":10}\n");
    lmflow::KernelRunner runner("JsonlSource", 0, 1);
    CHECK(runner.set_options_json(OptionsFor(path, ",\"timestamp_field\":\"ts\"").c_str())
              .ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());
    CHECK(runner.process(0).ok());
    CHECK(Next(runner).has_value());
    CHECK(!runner.process(1).ok());
    CHECK(runner.end_run(LMFLOW_TERMINATION_ERROR, "decreasing timestamp").ok());
    CHECK(runner.shutdown().ok());
    std::filesystem::remove(path);
  }

  // Equal timestamps also fail because LMFlow stream bounds advance to ts + 1.
  {
    const auto path = MakeTempPath(".jsonl");
    WriteText(path, "{\"ts\":100}\n{\"ts\":100}\n");
    lmflow::KernelRunner runner("JsonlSource", 0, 1);
    CHECK(runner.set_options_json(OptionsFor(path, ",\"timestamp_field\":\"ts\"").c_str())
              .ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());
    CHECK(runner.process(0).ok());
    CHECK(Next(runner).has_value());
    CHECK(!runner.process(1).ok());
    CHECK(runner.end_run(LMFLOW_TERMINATION_ERROR, "duplicate timestamp").ok());
    CHECK(runner.shutdown().ok());
    std::filesystem::remove(path);
  }

  // Timestamps > LMFLOW_TS_MAX (such as INT64_MAX) fail under on_error: fail.
  {
    const auto path = MakeTempPath(".jsonl");
    const std::string max_i64 = std::to_string(std::numeric_limits<int64_t>::max());
    WriteText(path, "{\"ts\":" + max_i64 + "}\n");
    lmflow::KernelRunner runner("JsonlSource", 0, 1);
    CHECK(runner.set_options_json(OptionsFor(path, ",\"timestamp_field\":\"ts\"").c_str())
              .ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());
    CHECK(!runner.process(0).ok());
    CHECK(runner.end_run(LMFLOW_TERMINATION_ERROR, "timestamp out of range").ok());
    CHECK(runner.shutdown().ok());
    std::filesystem::remove(path);
  }
}

void TestSourceUtf8AndFramingValidation() {
  // Valid multibyte UTF-8 (2-, 3-, and 4-byte sequences) round-trips intact.
  const std::string valid_utf8 =
      "{\"text\":\"caf\xc3\xa9 \xe4\xb8\xad\xe6\x96\x87 \xf0\x9f\x98\x80\"}";
  {
    const auto path = MakeTempPath(".jsonl");
    WriteText(path, valid_utf8 + "\n");
    lmflow::KernelRunner runner("JsonlSource", 0, 1);
    CHECK(runner.set_options_json(OptionsFor(path).c_str()).ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());
    CHECK(runner.process(0).ok());
    auto pkt = Next(runner);
    CHECK(pkt.has_value());
    const char* text = nullptr;
    CHECK(pkt->AsStr(&text));
    CHECK(std::string(text) == valid_utf8);
    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());
    std::filesystem::remove(path);
  }

  // Invalid UTF-8 sequences and bare mid-line CR must fail under on_error: fail,
  // never silently producing empty strings.
  const std::string invalid_lines[] = {
      std::string("{\"msg\":\"caf\xe9\"}\n"),           // Latin-1 byte
      std::string("{\"msg\":\"\xc0\xaf\"}\n"),           // Overlong 2-byte
      std::string("{\"msg\":\"\xed\xa0\x80\"}\n"),      // Encoded UTF-16 surrogate
      std::string("{\"msg\":\"\xf4\x90\x80\x80\"}\n"), // > U+10FFFF
      std::string("{\"msg\":\"\xe2\x82\"}\n"),           // Truncated 3-byte
      std::string("{\"a\":1}\r \n"),                         // Bare mid-line CR
  };
  for (const std::string& bad : invalid_lines) {
    const auto path = MakeTempPath(".jsonl");
    WriteText(path, bad);
    lmflow::KernelRunner runner("JsonlSource", 0, 1);
    CHECK(runner.set_options_json(OptionsFor(path).c_str()).ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());
    CHECK(!runner.process(0).ok());
    CHECK(runner.end_run(LMFLOW_TERMINATION_ERROR, "invalid utf-8 or framing").ok());
    CHECK(runner.shutdown().ok());
    std::filesystem::remove(path);
  }

  // Under on_error: skip, invalid UTF-8 lines are skipped cleanly without emitting blanks.
  {
    const auto path = MakeTempPath(".jsonl");
    WriteText(path, std::string("{\"msg\":\"caf\xe9\"}\n") + valid_utf8 + "\n");
    lmflow::KernelRunner runner("JsonlSource", 0, 1);
    CHECK(runner.set_options_json(OptionsFor(path, ",\"on_error\":\"skip\"").c_str()).ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());
    CHECK(runner.process(0).ok());
    auto pkt = Next(runner);
    CHECK(pkt.has_value());
    const char* text = nullptr;
    CHECK(pkt->AsStr(&text));
    CHECK(std::string(text) == valid_utf8);
    CHECK(runner.process(1).ok());
    CHECK(!Next(runner).has_value());
    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());
    std::filesystem::remove(path);
  }
}

void TestSourceOptionValidation() {
  lmflow::KernelRunner missing("JsonlSource", 0, 1);
  CHECK(!missing.initialize().ok());
  CHECK(missing.shutdown().ok());

  lmflow::KernelRunner invalid_policy("JsonlSource", 0, 1);
  CHECK(invalid_policy.set_options_json("{\"path\":\"unused\",\"on_error\":\"ignore\"}")
            .ok());
  CHECK(!invalid_policy.initialize().ok());
  CHECK(invalid_policy.shutdown().ok());

  lmflow::KernelRunner invalid_field_type("JsonlSource", 0, 1);
  CHECK(invalid_field_type
            .set_options_json("{\"path\":\"unused\",\"timestamp_field\":12}")
            .ok());
  CHECK(!invalid_field_type.initialize().ok());
  CHECK(invalid_field_type.shutdown().ok());

  lmflow::KernelRunner nonexistent("JsonlSource", 0, 1);
  CHECK(nonexistent.set_options_json(OptionsFor(MakeTempPath(".missing")).c_str()).ok());
  CHECK(nonexistent.initialize().ok());
  CHECK(!nonexistent.begin_run().ok());
  CHECK(nonexistent.shutdown().ok());
}

void TestSinkFlushTruncateAndReset() {
  const auto path = MakeTempPath(".jsonl");
  lmflow::KernelRunner runner("JsonlSink", 1, 0);
  CHECK(runner.set_options_json(OptionsFor(path, ",\"flush_each\":true").c_str()).ok());
  CHECK(runner.initialize().ok());

  for (int64_t run = 0; run < 2; ++run) {
    CHECK(runner.begin_run().ok());
    CHECK(runner.add_input(0, lmflow::Packet::FromStr("{\"line\":\"first\"}")).ok());
    CHECK(runner.process(0).ok());
    CHECK(ReadText(path) == "{\"line\":\"first\"}\n");

    CHECK(runner.add_input(0, lmflow::Packet::FromStr("{\"line\":\"second\"}")).ok());
    CHECK(runner.process(1).ok());
    CHECK(ReadText(path) ==
          "{\"line\":\"first\"}\n{\"line\":\"second\"}\n");
    CHECK(runner.end_run().ok());
    CHECK(ReadText(path) ==
          "{\"line\":\"first\"}\n{\"line\":\"second\"}\n");
  }
  CHECK(runner.shutdown().ok());

  lmflow::KernelRunner truncating("JsonlSink", 1, 0);
  CHECK(truncating.set_options_json(OptionsFor(path).c_str()).ok());
  CHECK(truncating.initialize().ok());
  CHECK(truncating.begin_run().ok());
  CHECK(truncating.add_input(0, lmflow::Packet::FromStr("{\"only\":true}")).ok());
  CHECK(truncating.process(0).ok());
  CHECK(truncating.end_run().ok());
  CHECK(ReadText(path) == "{\"only\":true}\n");
  CHECK(truncating.shutdown().ok());

  std::filesystem::remove(path);
}

void TestSinkFramingJsonValidationAndOptions() {
  const auto path = MakeTempPath(".jsonl");

  // Reject wrong payload type.
  {
    lmflow::KernelRunner wrong_type("JsonlSink", 1, 0);
    CHECK(wrong_type.set_options_json(OptionsFor(path).c_str()).ok());
    CHECK(wrong_type.initialize().ok());
    CHECK(wrong_type.begin_run().ok());
    CHECK(wrong_type.add_input(0, lmflow::Packet::FromI64(7)).ok());
    CHECK(!wrong_type.process(0).ok());
    CHECK(wrong_type.end_run(LMFLOW_TERMINATION_ERROR, "type mismatch").ok());
    CHECK(wrong_type.shutdown().ok());
  }

  // Reject embedded LF or CR so a single packet cannot forge multiple NDJSON lines.
  for (const char* bad_line : {"{\"a\":1}\n{\"b\":2}", "{\"a\":1}\r"}) {
    lmflow::KernelRunner runner("JsonlSink", 1, 0);
    CHECK(runner.set_options_json(OptionsFor(path).c_str()).ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());
    CHECK(runner.add_input(0, lmflow::Packet::FromStr(bad_line)).ok());
    CHECK(!runner.process(0).ok());
    CHECK(runner.end_run(LMFLOW_TERMINATION_ERROR, "embedded newline").ok());
    CHECK(runner.shutdown().ok());
  }

  // validate_json: true accepts valid JSON objects and rejects non-JSON / JSON arrays.
  {
    lmflow::KernelRunner runner("JsonlSink", 1, 0);
    CHECK(runner.set_options_json(OptionsFor(path, ",\"validate_json\":true").c_str()).ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());
    CHECK(runner.add_input(0, lmflow::Packet::FromStr("{\"ok\":true}")).ok());
    CHECK(runner.process(0).ok());
    CHECK(runner.add_input(0, lmflow::Packet::FromStr("[1,2,3]")).ok());
    CHECK(!runner.process(1).ok());
    CHECK(runner.end_run(LMFLOW_TERMINATION_ERROR, "invalid json").ok());
    CHECK(runner.shutdown().ok());
  }

  // Invalid option types.
  {
    lmflow::KernelRunner invalid_flush("JsonlSink", 1, 0);
    CHECK(invalid_flush
              .set_options_json(OptionsFor(path, ",\"flush_each\":\"yes\"").c_str())
              .ok());
    CHECK(!invalid_flush.initialize().ok());
    CHECK(invalid_flush.shutdown().ok());

    lmflow::KernelRunner invalid_validate("JsonlSink", 1, 0);
    CHECK(invalid_validate
              .set_options_json(OptionsFor(path, ",\"validate_json\":1").c_str())
              .ok());
    CHECK(!invalid_validate.initialize().ok());
    CHECK(invalid_validate.shutdown().ok());
  }

  std::filesystem::remove(path);
}

void TestGraphEndToEndAndReset() {
  const auto in_path = MakeTempPath("-in.jsonl");
  const auto out_path = MakeTempPath("-out.jsonl");
  WriteText(in_path,
            "{\"ts\":100,\"v\":1}\n"
            "{\"ts\":100,\"v\":\"dup\"}\n"
            "bad json\n"
            "{\"ts\":105,\"v\":2}\n");

  const std::string yaml =
      "stats: full\n"
      "nodes:\n"
      "  - name: source\n"
      "    kernel: JsonlSource\n"
      "    output_ports: [line]\n"
      "    options:\n"
      "      path: \"" + JsonEscape(in_path.string()) + "\"\n"
      "      timestamp_field: ts\n"
      "      on_error: skip\n"
      "  - name: sink\n"
      "    kernel: JsonlSink\n"
      "    input_ports: [line]\n"
      "    options:\n"
      "      path: \"" + JsonEscape(out_path.string()) + "\"\n"
      "      validate_json: true\n";

  GraphPtr graph(lmflow_graph_new(), &lmflow_graph_free);
  CHECK(graph != nullptr);
  CHECK(lmflow_graph_init_from_yaml(graph.get(), yaml.c_str()) == LMFLOW_OK);

  for (int run = 0; run < 2; ++run) {
    if (run > 0) CHECK(lmflow_graph_reset(graph.get()) == LMFLOW_OK);
    CHECK(lmflow_graph_start(graph.get()) == LMFLOW_OK);
    CHECK(lmflow_graph_wait_done(graph.get()) == LMFLOW_OK);
    CHECK(ReadText(out_path) == "{\"ts\":100,\"v\":1}\n{\"ts\":105,\"v\":2}\n");
    CHECK(lmflow_graph_counter_value(graph.get(), "lines_read") == 4);
    CHECK(lmflow_graph_counter_value(graph.get(), "lines_emitted") == 2);
    CHECK(lmflow_graph_counter_value(graph.get(), "lines_skipped") == 2);
    CHECK(lmflow_graph_counter_value(graph.get(), "lines_written") == 2);
  }

  std::filesystem::remove(in_path);
  std::filesystem::remove(out_path);
}

}  // namespace

int main() {
  TestSourceSequentialAndReset();
  TestSourceTimestampAndSkip();
  TestSourceStrictMonotonicAndRangeValidation();
  TestSourceUtf8AndFramingValidation();
  TestSourceOptionValidation();
  TestSinkFlushTruncateAndReset();
  TestSinkFramingJsonValidationAndOptions();
  TestGraphEndToEndAndReset();
  std::cout << "jsonl_kernel_test: all assertions passed\n";
  return 0;
}
