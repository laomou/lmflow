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

  bool ParseObject(std::string_view timestamp_field, bool* timestamp_found,
                   int64_t* timestamp_value) {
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
  static bool IsWhitespace(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
  }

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
      const bool valid_timestamp =
          timestamp_field_.empty() || (valid_json && timestamp_found);
      if (!valid_json || !valid_timestamp) {
        ++lines_skipped_;
        context.CounterAdd("lines_skipped");
        if (on_error_ == "fail") {
          return context.Fail("JsonlSourceKernel: malformed JSON or missing integer timestamp");
        }
        context.LogWarn("JsonlSourceKernel: skipped malformed JSON line");
        continue;
      }

      const int64_t timestamp = timestamp_field_.empty() ? next_index_ : timestamp_value;
      if (timestamp < 0 || timestamp > LMFLOW_TS_MAX) {
        return context.Fail("JsonlSourceKernel: timestamp is outside the supported range");
      }
      if (timestamp_field_.empty()) {
        if (next_index_ == std::numeric_limits<int64_t>::max()) {
          return context.Fail("JsonlSourceKernel: sequential timestamp overflow");
        }
        ++next_index_;
      } else if (timestamp < last_timestamp_) {
        return context.Fail("JsonlSourceKernel: timestamps must be monotonic non-decreasing");
      }
      last_timestamp_ = timestamp;

      lmflow::Packet packet = lmflow::Packet::FromStr(line.c_str()).At(timestamp);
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

    if (context.HasOption("flush_each")) {
      bool flush_each = false;
      if (context.RequireOption("flush_each", &flush_each) != LMFLOW_OK) {
        return context.Fail("JsonlSinkKernel: options.flush_each must be a bool");
      }
      flush_each_ = flush_each;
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
    output_.write(line, static_cast<std::streamsize>(std::char_traits<char>::length(line)));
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
  std::ofstream output_;
  int64_t lines_written_ = 0;
};

}  // namespace lmflow_jsonl

#endif  // LMFLOW_JSONL_KERNEL_HPP_
