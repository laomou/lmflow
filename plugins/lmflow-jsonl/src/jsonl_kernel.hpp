#ifndef LMFLOW_JSONL_KERNEL_HPP_
#define LMFLOW_JSONL_KERNEL_HPP_

#include <cctype>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>

#include <lmflow/flow.hpp>

namespace lmflow_jsonl {

class JsonLineParser {
 public:
  explicit JsonLineParser(std::string_view text) : text_(text) {}

  bool ValidateObject() {
    bool ignored_found = false;
    int64_t ignored_ts = 0;
    return ParseObject({}, &ignored_found, &ignored_ts);
  }

  bool ParseObject(std::string_view timestamp_field, bool* timestamp_found,
                   int64_t* timestamp_value) {
    position_ = 0;
    timestamp_field_ = timestamp_field;
    timestamp_found_ = false;
    timestamp_value_ = 0;
    SkipWhitespace();
    if (!Consume('{')) return false;
    SkipWhitespace();
    if (Consume('}')) {
      SkipWhitespace();
      *timestamp_found = timestamp_found_;
      *timestamp_value = timestamp_value_;
      return position_ == text_.size();
    }

    while (true) {
      std::string key;
      if (!ParseString(&key)) return false;
      SkipWhitespace();
      if (!Consume(':')) return false;
      SkipWhitespace();

      const bool capture = !timestamp_field_.empty() && key == timestamp_field_;
      if (capture) {
        if (timestamp_found_) return false;
        const size_t value_start = position_;
        if (!ParseValue(1)) return false;
        const std::string_view token = text_.substr(value_start, position_ - value_start);
        if (!ParseIntegerToken(token, &timestamp_value_)) return false;
        timestamp_found_ = true;
      } else if (!ParseValue(1)) {
        return false;
      }

      SkipWhitespace();
      if (Consume('}')) break;
      if (!Consume(',')) return false;
      SkipWhitespace();
    }

    SkipWhitespace();
    *timestamp_found = timestamp_found_;
    *timestamp_value = timestamp_value_;
    return position_ == text_.size();
  }

 private:
  // NDJSON records are single lines; trailing CR from CRLF is stripped before parsing,
  // so bare CR/LF inside a line is rejected rather than treated as whitespace.
  static bool IsWhitespace(char c) { return c == ' ' || c == '\t'; }

  void SkipWhitespace() {
    while (position_ < text_.size() && IsWhitespace(text_[position_])) ++position_;
  }

  bool Consume(char expected) {
    if (position_ >= text_.size() || text_[position_] != expected) return false;
    ++position_;
    return true;
  }

  bool ParseValue(unsigned depth) {
    if (depth > 128 || position_ >= text_.size()) return false;
    switch (text_[position_]) {
      case '{':
        return ParseObjectValue(depth + 1);
      case '[':
        return ParseArray(depth + 1);
      case '"':
        return ParseString(nullptr);
      case 't':
        return ParseLiteral("true");
      case 'f':
        return ParseLiteral("false");
      case 'n':
        return ParseLiteral("null");
      default:
        return ParseNumber();
    }
  }

  bool ParseObjectValue(unsigned depth) {
    if (!Consume('{')) return false;
    SkipWhitespace();
    if (Consume('}')) return true;
    while (true) {
      std::string ignored;
      if (!ParseString(&ignored)) return false;
      SkipWhitespace();
      if (!Consume(':')) return false;
      SkipWhitespace();
      if (!ParseValue(depth)) return false;
      SkipWhitespace();
      if (Consume('}')) return true;
      if (!Consume(',')) return false;
      SkipWhitespace();
    }
  }

  bool ParseArray(unsigned depth) {
    if (!Consume('[')) return false;
    SkipWhitespace();
    if (Consume(']')) return true;
    while (true) {
      if (!ParseValue(depth)) return false;
      SkipWhitespace();
      if (Consume(']')) return true;
      if (!Consume(',')) return false;
      SkipWhitespace();
    }
  }

  bool ParseLiteral(std::string_view literal) {
    if (text_.substr(position_, literal.size()) != literal) return false;
    position_ += literal.size();
    return true;
  }

  static void AppendUtf8(std::string* output, uint32_t codepoint) {
    if (codepoint <= 0x7f) {
      output->push_back(static_cast<char>(codepoint));
    } else if (codepoint <= 0x7ff) {
      output->push_back(static_cast<char>(0xc0 | (codepoint >> 6)));
      output->push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
    } else if (codepoint <= 0xffff) {
      output->push_back(static_cast<char>(0xe0 | (codepoint >> 12)));
      output->push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3f)));
      output->push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
    } else {
      output->push_back(static_cast<char>(0xf0 | (codepoint >> 18)));
      output->push_back(static_cast<char>(0x80 | ((codepoint >> 12) & 0x3f)));
      output->push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3f)));
      output->push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
    }
  }

  // Validates a non-ASCII UTF-8 sequence per RFC 3629 so raw invalid bytes cannot
  // silently become empty strings when converted to an LMFlow Str packet.
  bool ConsumeUtf8(unsigned char lead, std::string* output) {
    auto push = [&](unsigned char b) {
      if (output) output->push_back(static_cast<char>(b));
    };
    auto next_cont = [&](unsigned char min_b, unsigned char max_b,
                         unsigned char* out) -> bool {
      if (position_ >= text_.size()) return false;
      const unsigned char b = static_cast<unsigned char>(text_[position_]);
      if (b < min_b || b > max_b) return false;
      ++position_;
      *out = b;
      return true;
    };

    if (lead >= 0xc2 && lead <= 0xdf) {
      unsigned char b1 = 0;
      if (!next_cont(0x80, 0xbf, &b1)) return false;
      push(lead);
      push(b1);
      return true;
    }
    if (lead >= 0xe0 && lead <= 0xef) {
      const unsigned char min1 = (lead == 0xe0) ? 0xa0 : 0x80;
      const unsigned char max1 = (lead == 0xed) ? 0x9f : 0xbf;
      unsigned char b1 = 0;
      unsigned char b2 = 0;
      if (!next_cont(min1, max1, &b1) || !next_cont(0x80, 0xbf, &b2)) return false;
      push(lead);
      push(b1);
      push(b2);
      return true;
    }
    if (lead >= 0xf0 && lead <= 0xf4) {
      const unsigned char min1 = (lead == 0xf0) ? 0x90 : 0x80;
      const unsigned char max1 = (lead == 0xf4) ? 0x8f : 0xbf;
      unsigned char b1 = 0;
      unsigned char b2 = 0;
      unsigned char b3 = 0;
      if (!next_cont(min1, max1, &b1) || !next_cont(0x80, 0xbf, &b2) ||
          !next_cont(0x80, 0xbf, &b3)) {
        return false;
      }
      push(lead);
      push(b1);
      push(b2);
      push(b3);
      return true;
    }
    return false;
  }

  bool ParseHex4(uint32_t* value) {
    if (position_ + 4 > text_.size()) return false;
    *value = 0;
    for (int index = 0; index < 4; ++index) {
      const char c = text_[position_++];
      *value <<= 4;
      if (c >= '0' && c <= '9') {
        *value += static_cast<uint32_t>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        *value += static_cast<uint32_t>(c - 'a' + 10);
      } else if (c >= 'A' && c <= 'F') {
        *value += static_cast<uint32_t>(c - 'A' + 10);
      } else {
        return false;
      }
    }
    return true;
  }

  bool ParseString(std::string* output) {
    if (!Consume('"')) return false;
    if (output) output->clear();
    while (position_ < text_.size()) {
      const unsigned char c = static_cast<unsigned char>(text_[position_++]);
      if (c == '"') return true;
      if (c < 0x20) return false;
      if (c >= 0x80) {
        if (!ConsumeUtf8(c, output)) return false;
        continue;
      }
      if (c != '\\') {
        if (output) output->push_back(static_cast<char>(c));
        continue;
      }
      if (position_ >= text_.size()) return false;
      const char escaped = text_[position_++];
      char decoded = '\0';
      switch (escaped) {
        case '"': decoded = '"'; break;
        case '\\': decoded = '\\'; break;
        case '/': decoded = '/'; break;
        case 'b': decoded = '\b'; break;
        case 'f': decoded = '\f'; break;
        case 'n': decoded = '\n'; break;
        case 'r': decoded = '\r'; break;
        case 't': decoded = '\t'; break;
        case 'u': {
          uint32_t codepoint = 0;
          if (!ParseHex4(&codepoint)) return false;
          if (codepoint >= 0xd800 && codepoint <= 0xdbff) {
            if (position_ + 2 > text_.size() || text_[position_] != '\\' ||
                text_[position_ + 1] != 'u') {
              return false;
            }
            position_ += 2;
            uint32_t low = 0;
            if (!ParseHex4(&low) || low < 0xdc00 || low > 0xdfff) return false;
            codepoint = 0x10000 + ((codepoint - 0xd800) << 10) + (low - 0xdc00);
          } else if (codepoint >= 0xdc00 && codepoint <= 0xdfff) {
            return false;
          }
          if (output) AppendUtf8(output, codepoint);
          continue;
        }
        default:
          return false;
      }
      if (output) output->push_back(decoded);
    }
    return false;
  }

  bool ParseNumber() {
    const size_t start = position_;
    if (position_ < text_.size() && text_[position_] == '-') ++position_;
    if (position_ >= text_.size()) return false;
    if (text_[position_] == '0') {
      ++position_;
    } else {
      if (text_[position_] < '1' || text_[position_] > '9') return false;
      while (position_ < text_.size() && text_[position_] >= '0' &&
             text_[position_] <= '9') {
        ++position_;
      }
    }
    if (position_ < text_.size() && text_[position_] == '.') {
      ++position_;
      const size_t fraction_start = position_;
      while (position_ < text_.size() && text_[position_] >= '0' &&
             text_[position_] <= '9') {
        ++position_;
      }
      if (position_ == fraction_start) return false;
    }
    if (position_ < text_.size() &&
        (text_[position_] == 'e' || text_[position_] == 'E')) {
      ++position_;
      if (position_ < text_.size() &&
          (text_[position_] == '+' || text_[position_] == '-')) {
        ++position_;
      }
      const size_t exponent_start = position_;
      while (position_ < text_.size() && text_[position_] >= '0' &&
             text_[position_] <= '9') {
        ++position_;
      }
      if (position_ == exponent_start) return false;
    }
    return position_ > start;
  }

  static bool ParseIntegerToken(std::string_view token, int64_t* value) {
    if (token.empty()) return false;
    if (token.front() == '-') return false;
    for (char c : token) {
      if (c < '0' || c > '9') return false;
    }
    const auto result = std::from_chars(token.data(), token.data() + token.size(), *value);
    return result.ec == std::errc() && result.ptr == token.data() + token.size();
  }

  std::string_view text_;
  std::string_view timestamp_field_;
  size_t position_ = 0;
  bool timestamp_found_ = false;
  int64_t timestamp_value_ = 0;
};

class JsonlSourceKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& contract) {
    contract.OutputSetBuiltin(0, LMFLOW_TYPE_STR);
  }

  lmflow::Status Initialize(lmflow::Context& context) override {
    const char* path = nullptr;
    if (context.RequireOption("path", &path) != LMFLOW_OK || !path || !*path) {
      return context.Fail("JsonlSourceKernel: options.path is required");
    }
    path_ = path;
    timestamp_field_.clear();
    on_error_ = "fail";

    const char* timestamp_field = nullptr;
    if (context.HasOption("timestamp_field")) {
      if (context.RequireOption("timestamp_field", &timestamp_field) != LMFLOW_OK ||
          !timestamp_field) {
        return context.Fail("JsonlSourceKernel: options.timestamp_field must be a string");
      }
      timestamp_field_ = timestamp_field;
    }

    const char* on_error = nullptr;
    if (context.HasOption("on_error")) {
      if (context.RequireOption("on_error", &on_error) != LMFLOW_OK || !on_error) {
        return context.Fail("JsonlSourceKernel: options.on_error must be a string");
      }
      on_error_ = on_error;
    }
    if (on_error_ != "fail" && on_error_ != "skip") {
      return context.Fail("JsonlSourceKernel: options.on_error must be 'fail' or 'skip'");
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status BeginRun(lmflow::Context& context) override {
    Close();
    input_.open(path_, std::ios::binary);
    if (!input_) {
      return context.Fail("JsonlSourceKernel: failed to open options.path for reading");
    }
    next_index_ = 0;
    last_timestamp_ = -1;
    lines_read_ = 0;
    lines_emitted_ = 0;
    lines_skipped_ = 0;
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& context) override {
    if (!input_.is_open()) {
      return context.Fail("JsonlSourceKernel: input file is not open");
    }

    while (true) {
      std::string line;
      if (!std::getline(input_, line)) {
        if (input_.bad()) {
          return context.Fail("JsonlSourceKernel: failed while reading options.path");
        }
        context.SourceDone();
        return lmflow::Status::Ok();
      }
      if (!line.empty() && line.back() == '\r') line.pop_back();
      ++lines_read_;
      context.CounterAdd("lines_read");

      bool timestamp_found = false;
      int64_t timestamp_value = 0;
      JsonLineParser parser(line);
      const bool valid_json = parser.ParseObject(timestamp_field_, &timestamp_found,
                                                 &timestamp_value);
      if (!valid_json) {
        lmflow::Status status =
            HandleRecordError(context, "JsonlSourceKernel: malformed JSON or invalid UTF-8 line");
        if (!status.ok()) return status;
        continue;
      }

      int64_t timestamp = 0;
      if (timestamp_field_.empty()) {
        if (next_index_ > LMFLOW_TS_MAX) {
          return context.Fail("JsonlSourceKernel: sequential timestamp overflow");
        }
        timestamp = next_index_;
        ++next_index_;
      } else {
        if (!timestamp_found) {
          lmflow::Status status = HandleRecordError(
              context, "JsonlSourceKernel: missing or non-integer timestamp field");
          if (!status.ok()) return status;
          continue;
        }
        if (timestamp_value < 0 || timestamp_value > LMFLOW_TS_MAX) {
          lmflow::Status status = HandleRecordError(
              context, "JsonlSourceKernel: timestamp is outside the supported range");
          if (!status.ok()) return status;
          continue;
        }
        // LMFlow stream edges advance their published bound to ts + 1 after each emit,
        // so consecutive records emitted by a source must have strictly increasing timestamps.
        if (timestamp_value <= last_timestamp_) {
          lmflow::Status status = HandleRecordError(
              context, "JsonlSourceKernel: timestamps must be strictly increasing");
          if (!status.ok()) return status;
          continue;
        }
        timestamp = timestamp_value;
      }

      lmflow::Packet packet = lmflow::Packet::FromStr(line.c_str()).At(timestamp);
      if (packet.IsEmpty()) {
        return context.Fail("JsonlSourceKernel: failed to construct Str packet");
      }
      last_timestamp_ = timestamp;
      ++lines_emitted_;
      context.CounterAdd("lines_emitted");
      context.Emit(0, std::move(packet));
      return lmflow::Status::Ok();
    }
  }

  lmflow::Status EndRun(lmflow::Context& context) override {
    Close();
    const std::string summary = "JsonlSourceKernel run complete: read=" +
                                std::to_string(lines_read_) +
                                ", emitted=" + std::to_string(lines_emitted_) +
                                ", skipped=" + std::to_string(lines_skipped_);
    context.LogInfo(summary.c_str());
    return lmflow::Status::Ok();
  }

  lmflow::Status Shutdown(lmflow::Context&) override {
    Close();
    return lmflow::Status::Ok();
  }

 private:
  lmflow::Status HandleRecordError(lmflow::Context& context, const char* message) {
    ++lines_skipped_;
    context.CounterAdd("lines_skipped");
    if (on_error_ == "fail") {
      return context.Fail(message);
    }
    context.LogWarn(message);
    return lmflow::Status::Ok();
  }

  void Close() {
    if (input_.is_open()) input_.close();
    input_.clear();
  }

  std::string path_;
  std::string timestamp_field_;
  std::string on_error_ = "fail";
  std::ifstream input_;
  int64_t next_index_ = 0;
  int64_t last_timestamp_ = -1;
  int64_t lines_read_ = 0;
  int64_t lines_emitted_ = 0;
  int64_t lines_skipped_ = 0;
};

class JsonlSinkKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& contract) {
    contract.InputSetBuiltin(0, LMFLOW_TYPE_STR);
  }

  lmflow::Status Initialize(lmflow::Context& context) override {
    const char* path = nullptr;
    if (context.RequireOption("path", &path) != LMFLOW_OK || !path || !*path) {
      return context.Fail("JsonlSinkKernel: options.path is required");
    }
    path_ = path;
    flush_each_ = false;
    validate_json_ = false;

    if (context.HasOption("flush_each")) {
      bool flush_each = false;
      if (context.RequireOption("flush_each", &flush_each) != LMFLOW_OK) {
        return context.Fail("JsonlSinkKernel: options.flush_each must be a bool");
      }
      flush_each_ = flush_each;
    }
    if (context.HasOption("validate_json")) {
      bool validate_json = false;
      if (context.RequireOption("validate_json", &validate_json) != LMFLOW_OK) {
        return context.Fail("JsonlSinkKernel: options.validate_json must be a bool");
      }
      validate_json_ = validate_json;
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status BeginRun(lmflow::Context& context) override {
    Close();
    output_.open(path_, std::ios::binary | std::ios::trunc);
    if (!output_) {
      return context.Fail("JsonlSinkKernel: failed to open options.path for writing");
    }
    lines_written_ = 0;
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& context) override {
    if (!output_.is_open()) {
      return context.Fail("JsonlSinkKernel: output file is not open");
    }
    lmflow::Packet input = context.TakeInput(0);
    const char* line = nullptr;
    if (!input.AsStr(&line) || !line) {
      return context.Fail("JsonlSinkKernel: input 0 must be Str");
    }
    const std::string_view text(line);
    if (text.find_first_of("\r\n") != std::string_view::npos) {
      return context.Fail("JsonlSinkKernel: input Str must not contain embedded CR or LF");
    }
    if (validate_json_) {
      JsonLineParser parser(text);
      if (!parser.ValidateObject()) {
        return context.Fail("JsonlSinkKernel: input Str is not a valid JSON object");
      }
    }
    output_.write(text.data(), static_cast<std::streamsize>(text.size()));
    output_.put('\n');
    if (!output_) {
      return context.Fail("JsonlSinkKernel: failed while writing options.path");
    }
    if (flush_each_) output_.flush();
    if (!output_) {
      return context.Fail("JsonlSinkKernel: failed while flushing options.path");
    }
    ++lines_written_;
    context.CounterAdd("lines_written");
    return lmflow::Status::Ok();
  }

  lmflow::Status EndRun(lmflow::Context& context) override {
    const std::string error = Close();
    if (!error.empty()) return context.Fail(error.c_str());
    const std::string summary = "JsonlSinkKernel run complete: wrote=" +
                                std::to_string(lines_written_);
    context.LogInfo(summary.c_str());
    return lmflow::Status::Ok();
  }

  lmflow::Status Shutdown(lmflow::Context&) override {
    Close();
    return lmflow::Status::Ok();
  }

 private:
  std::string Close() {
    if (!output_.is_open()) {
      output_.clear();
      return {};
    }
    output_.flush();
    const bool failed = !output_;
    output_.close();
    if (failed || output_.fail()) {
      output_.clear();
      return "JsonlSinkKernel: failed to flush or close options.path";
    }
    output_.clear();
    return {};
  }

  std::string path_;
  bool flush_each_ = false;
  bool validate_json_ = false;
  std::ofstream output_;
  int64_t lines_written_ = 0;
};

}  // namespace lmflow_jsonl

#endif  // LMFLOW_JSONL_KERNEL_HPP_
