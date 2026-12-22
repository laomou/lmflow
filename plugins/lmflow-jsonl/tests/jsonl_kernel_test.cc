#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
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

std::string Quote(const std::filesystem::path& path) {
  std::string value = path.string();
  for (char& c : value) {
    if (c == '\\' || c == '"') c = '_';
  }
  return value;
}

std::string OptionsFor(const std::filesystem::path& path,
                       const std::string& extra = {}) {
  return "{\"path\":\"" + Quote(path) + "\"" + extra + "}";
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
  WriteText(path,
            "{\"ts\":1000000,\"value\":\"a\"}\n"
            "this is not json\n"
            "{\"value\":\"missing timestamp\"}\n"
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

void TestSourceMonotonicValidation() {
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
  CHECK(runner.end_run(LMFLOW_TERMINATION_ERROR, "non-monotonic input").ok());
  CHECK(runner.shutdown().ok());
  std::filesystem::remove(path);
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

void TestSinkRejectsWrongTypeAndOptions() {
  const auto path = MakeTempPath(".jsonl");
  lmflow::KernelRunner wrong_type("JsonlSink", 1, 0);
  CHECK(wrong_type.set_options_json(OptionsFor(path).c_str()).ok());
  CHECK(wrong_type.initialize().ok());
  CHECK(wrong_type.begin_run().ok());
  CHECK(wrong_type.add_input(0, lmflow::Packet::FromI64(7)).ok());
  CHECK(!wrong_type.process(0).ok());
  CHECK(wrong_type.end_run(LMFLOW_TERMINATION_ERROR, "type mismatch").ok());
  CHECK(wrong_type.shutdown().ok());

  lmflow::KernelRunner invalid_option("JsonlSink", 1, 0);
  CHECK(invalid_option
            .set_options_json(OptionsFor(path, ",\"flush_each\":\"yes\"").c_str())
            .ok());
  CHECK(!invalid_option.initialize().ok());
  CHECK(invalid_option.shutdown().ok());
  std::filesystem::remove(path);
}

}  // namespace

int main() {
  TestSourceSequentialAndReset();
  TestSourceTimestampAndSkip();
  TestSourceMonotonicValidation();
  TestSourceOptionValidation();
  TestSinkFlushTruncateAndReset();
  TestSinkRejectsWrongTypeAndOptions();
  std::cout << "jsonl_kernel_test: all assertions passed\n";
  return 0;
}
