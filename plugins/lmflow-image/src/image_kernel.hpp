#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <locale>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include <lmflow/flow.hpp>

namespace lmflow_image {

inline lmflow::Status ValidateHwcInput(lmflow::Context& context, const LMFlowBuffer& buffer) {
  LMFLOW_RET_CHECK_MSG(context, buffer.data != nullptr, "image buffer data is null");
  LMFLOW_RET_CHECK_MSG(context, buffer.ndim == 3, "image buffer must have ndim=3 (HWC)");
  LMFLOW_RET_CHECK_MSG(context, buffer.dtype == LMFLOW_DTYPE_U8,
                       "image buffer dtype must be U8");
  LMFLOW_RET_CHECK_MSG(context, buffer.device == LMFLOW_DEVICE_CPU,
                       "image buffer device must be CPU");
  uint64_t max_offset = 0;
  // Maximum valid byte offset for a 1-byte U8 element so (max_offset + 1) fits in ptrdiff_t.
  const uint64_t max_valid_offset =
      static_cast<uint64_t>(std::numeric_limits<std::ptrdiff_t>::max()) - 1;
  for (int i = 0; i < 3; ++i) {
    LMFLOW_RET_CHECK_MSG(context, buffer.shape[i] > 0,
                         "image buffer dimensions must be positive");
    LMFLOW_RET_CHECK_MSG(context, buffer.strides[i] >= 0,
                         "image buffer strides must be non-negative byte strides");
    const uint64_t span = static_cast<uint64_t>(buffer.shape[i] - 1);
    const uint64_t stride = static_cast<uint64_t>(buffer.strides[i]);
    if (span > 0 && stride > max_valid_offset / span) {
      return context.Fail("image buffer byte stride overflows addressable range");
    }
    const uint64_t dim_bytes = span * stride;
    if (dim_bytes > max_valid_offset - max_offset) {
      return context.Fail("image buffer byte extent overflows addressable range");
    }
    max_offset += dim_bytes;
  }
  return lmflow::Status::Ok();
}

inline uint8_t HwcValue(const LMFlowBuffer& buffer, int64_t y, int64_t x,
                        int64_t channel) {
  return *(static_cast<const uint8_t*>(buffer.data) + y * buffer.strides[0] +
           x * buffer.strides[1] + channel * buffer.strides[2]);
}

inline bool CheckedShapeElements(const int64_t* shape, int32_t ndim, size_t element_size,
                                 size_t* elements) {
  size_t count = 1;
  for (int32_t i = 0; i < ndim; ++i) {
    if (shape[i] <= 0) return false;
    const auto dim = static_cast<uint64_t>(shape[i]);
    if (dim > std::numeric_limits<size_t>::max() / count) return false;
    count *= static_cast<size_t>(dim);
  }
  if (count > std::numeric_limits<size_t>::max() / element_size) return false;
  *elements = count;
  return true;
}

struct BilinearAxisSample {
  int64_t i0 = 0;
  int64_t i1 = 0;
  double weight = 0.0;
};

inline BilinearAxisSample ComputeBilinearAxis(int64_t dst_index, int64_t dst_length,
                                              int64_t src_length) {
  const double src = (static_cast<double>(dst_index) + 0.5) *
                         static_cast<double>(src_length) /
                         static_cast<double>(dst_length) -
                     0.5;
  const double clamped = std::clamp(src, 0.0, static_cast<double>(src_length - 1));
  const int64_t i0 = static_cast<int64_t>(std::floor(clamped));
  const int64_t i1 = std::min(i0 + 1, src_length - 1);
  return {i0, i1, clamped - static_cast<double>(i0)};
}

inline uint8_t InterpolateChannel(const LMFlowBuffer& input,
                                  const BilinearAxisSample& y_sample,
                                  const BilinearAxisSample& x_sample,
                                  int64_t channel) {
  const double top = (1.0 - x_sample.weight) * HwcValue(input, y_sample.i0, x_sample.i0, channel) +
                     x_sample.weight * HwcValue(input, y_sample.i0, x_sample.i1, channel);
  const double bottom =
      (1.0 - x_sample.weight) * HwcValue(input, y_sample.i1, x_sample.i0, channel) +
      x_sample.weight * HwcValue(input, y_sample.i1, x_sample.i1, channel);
  const double value = std::round((1.0 - y_sample.weight) * top + y_sample.weight * bottom);
  return static_cast<uint8_t>(std::clamp(value, 0.0, 255.0));
}

struct NormalizationValues {
  bool per_channel = false;
  double scalar = 0.0;
  std::vector<double> channel;

  double At(size_t index) const {
    if (!per_channel) return scalar;
    return channel.size() == 1 ? channel[0] : channel[index];
  }
};

// Minimal strict JSON reader for top-level numeric / numeric-array options.
// Options::f64_array in LMFlow Core replaces non-numeric array elements with 0.0,
// so we validate directly against context.OptionsJson() to reject strings, booleans,
// nulls, empty arrays, and non-finite numbers cleanly.
class OptionsJsonNumericParser {
 public:
  explicit OptionsJsonNumericParser(std::string_view text) : text_(text) {}

  enum class ParseResult { kNotFound, kOk, kInvalid };

  ParseResult ExtractNormalization(std::string_view key_name, NormalizationValues* out) {
    position_ = 0;
    SkipWhitespace();
    if (!Consume('{')) return ParseResult::kInvalid;
    SkipWhitespace();
    if (Consume('}')) return ParseResult::kNotFound;

    while (true) {
      std::string key;
      if (!ParseString(&key)) return ParseResult::kInvalid;
      SkipWhitespace();
      if (!Consume(':')) return ParseResult::kInvalid;
      SkipWhitespace();

      if (key == key_name) {
        if (position_ >= text_.size()) return ParseResult::kInvalid;
        if (text_[position_] == '[') {
          if (!ParseNumberArray(&out->channel) || out->channel.empty()) {
            return ParseResult::kInvalid;
          }
          out->per_channel = true;
          return ParseResult::kOk;
        }
        double scalar = 0.0;
        if (!ParseNumber(&scalar)) return ParseResult::kInvalid;
        out->per_channel = false;
        out->scalar = scalar;
        out->channel.clear();
        return ParseResult::kOk;
      }

      if (!SkipValue(0)) return ParseResult::kInvalid;
      SkipWhitespace();
      if (Consume('}')) return ParseResult::kNotFound;
      if (!Consume(',')) return ParseResult::kInvalid;
      SkipWhitespace();
    }
  }

 private:
  void SkipWhitespace() {
    while (position_ < text_.size()) {
      const char c = text_[position_];
      if (c != ' ' && c != '\t' && c != '\r' && c != '\n') break;
      ++position_;
    }
  }

  bool Consume(char expected) {
    if (position_ >= text_.size() || text_[position_] != expected) return false;
    ++position_;
    return true;
  }

  bool ParseHex4(uint32_t* value) {
    if (position_ + 4 > text_.size()) return false;
    *value = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = text_[position_++];
      *value <<= 4;
      if (c >= '0' && c <= '9') *value += static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') *value += static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') *value += static_cast<uint32_t>(c - 'A' + 10);
      else return false;
    }
    return true;
  }

  static void AppendUtf8(std::string* out, uint32_t cp) {
    if (cp <= 0x7f) {
      out->push_back(static_cast<char>(cp));
    } else if (cp <= 0x7ff) {
      out->push_back(static_cast<char>(0xc0 | (cp >> 6)));
      out->push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else if (cp <= 0xffff) {
      out->push_back(static_cast<char>(0xe0 | (cp >> 12)));
      out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
      out->push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else {
      out->push_back(static_cast<char>(0xf0 | (cp >> 18)));
      out->push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
      out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
      out->push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    }
  }

  bool ParseString(std::string* out) {
    if (!Consume('"')) return false;
    if (out) out->clear();
    while (position_ < text_.size()) {
      const unsigned char c = static_cast<unsigned char>(text_[position_++]);
      if (c == '"') return true;
      if (c < 0x20) return false;
      if (c != '\\') {
        if (out) out->push_back(static_cast<char>(c));
        continue;
      }
      if (position_ >= text_.size()) return false;
      const char esc = text_[position_++];
      char decoded = '\0';
      switch (esc) {
        case '"': decoded = '"'; break;
        case '\\': decoded = '\\'; break;
        case '/': decoded = '/'; break;
        case 'b': decoded = '\b'; break;
        case 'f': decoded = '\f'; break;
        case 'n': decoded = '\n'; break;
        case 'r': decoded = '\r'; break;
        case 't': decoded = '\t'; break;
        case 'u': {
          uint32_t cp = 0;
          if (!ParseHex4(&cp)) return false;
          if (cp >= 0xd800 && cp <= 0xdbff) {
            if (position_ + 2 > text_.size() || text_[position_] != '\\' ||
                text_[position_ + 1] != 'u') {
              return false;
            }
            position_ += 2;
            uint32_t low = 0;
            if (!ParseHex4(&low) || low < 0xdc00 || low > 0xdfff) return false;
            cp = 0x10000 + ((cp - 0xd800) << 10) + (low - 0xdc00);
          } else if (cp >= 0xdc00 && cp <= 0xdfff) {
            return false;
          }
          if (out) AppendUtf8(out, cp);
          continue;
        }
        default:
          return false;
      }
      if (out) out->push_back(decoded);
    }
    return false;
  }

  bool ParseNumber(double* out) {
    const size_t start = position_;
    if (position_ < text_.size() && text_[position_] == '-') ++position_;
    if (position_ >= text_.size()) return false;
    if (text_[position_] == '0') {
      ++position_;
    } else if (text_[position_] >= '1' && text_[position_] <= '9') {
      while (position_ < text_.size() && text_[position_] >= '0' && text_[position_] <= '9') {
        ++position_;
      }
    } else {
      return false;
    }
    if (position_ < text_.size() && text_[position_] == '.') {
      ++position_;
      const size_t frac_start = position_;
      while (position_ < text_.size() && text_[position_] >= '0' && text_[position_] <= '9') {
        ++position_;
      }
      if (position_ == frac_start) return false;
    }
    if (position_ < text_.size() && (text_[position_] == 'e' || text_[position_] == 'E')) {
      ++position_;
      if (position_ < text_.size() && (text_[position_] == '+' || text_[position_] == '-')) {
        ++position_;
      }
      const size_t exp_start = position_;
      while (position_ < text_.size() && text_[position_] >= '0' && text_[position_] <= '9') {
        ++position_;
      }
      if (position_ == exp_start) return false;
    }
    if (out) {
      std::istringstream iss(std::string(text_.substr(start, position_ - start)));
      iss.imbue(std::locale::classic());
      double parsed = 0.0;
      if (!(iss >> parsed) || !iss.eof() || !std::isfinite(parsed)) return false;
      *out = parsed;
    }
    return true;
  }

  bool ParseNumberArray(std::vector<double>* out) {
    out->clear();
    if (!Consume('[')) return false;
    SkipWhitespace();
    if (Consume(']')) return true;
    while (true) {
      double value = 0.0;
      if (!ParseNumber(&value)) return false;
      out->push_back(value);
      SkipWhitespace();
      if (Consume(']')) return true;
      if (!Consume(',')) return false;
      SkipWhitespace();
    }
  }

  bool ParseLiteral(std::string_view lit) {
    if (text_.substr(position_, lit.size()) != lit) return false;
    position_ += lit.size();
    return true;
  }

  bool SkipValue(unsigned depth) {
    if (depth > 128 || position_ >= text_.size()) return false;
    switch (text_[position_]) {
      case '"':
        return ParseString(nullptr);
      case '{': {
        ++position_;
        SkipWhitespace();
        if (Consume('}')) return true;
        while (true) {
          if (!ParseString(nullptr)) return false;
          SkipWhitespace();
          if (!Consume(':')) return false;
          SkipWhitespace();
          if (!SkipValue(depth + 1)) return false;
          SkipWhitespace();
          if (Consume('}')) return true;
          if (!Consume(',')) return false;
          SkipWhitespace();
        }
      }
      case '[': {
        ++position_;
        SkipWhitespace();
        if (Consume(']')) return true;
        while (true) {
          if (!SkipValue(depth + 1)) return false;
          SkipWhitespace();
          if (Consume(']')) return true;
          if (!Consume(',')) return false;
          SkipWhitespace();
        }
      }
      case 't':
        return ParseLiteral("true");
      case 'f':
        return ParseLiteral("false");
      case 'n':
        return ParseLiteral("null");
      default:
        return ParseNumber(nullptr);
    }
  }

  std::string_view text_;
  size_t position_ = 0;
};

inline lmflow::Status ParseNormalization(lmflow::Context& context, const char* name,
                                         double default_value, bool require_nonzero,
                                         NormalizationValues* output) {
  output->per_channel = false;
  output->scalar = default_value;
  output->channel.clear();
  if (!context.HasOption(name)) return lmflow::Status::Ok();

  const char* options_json = context.OptionsJson();
  LMFLOW_RET_CHECK_MSG(context, options_json != nullptr,
                       "failed to inspect options JSON");
  OptionsJsonNumericParser parser(options_json);
  const auto result = parser.ExtractNormalization(name, output);
  LMFLOW_RET_CHECK_MSG(context, result == OptionsJsonNumericParser::ParseResult::kOk,
                       "normalization option must be a finite number or non-empty numeric array");

  if (output->per_channel) {
    for (double value : output->channel) {
      LMFLOW_RET_CHECK_MSG(context, std::isfinite(value),
                           "normalization option values must be finite");
      LMFLOW_RET_CHECK_MSG(context, !require_nonzero || value != 0.0,
                           "normalization standard deviation must be non-zero");
    }
    return lmflow::Status::Ok();
  }

  LMFLOW_RET_CHECK_MSG(context, std::isfinite(output->scalar),
                       "normalization option value must be finite");
  LMFLOW_RET_CHECK_MSG(context, !require_nonzero || output->scalar != 0.0,
                       "normalization standard deviation must be non-zero");
  return lmflow::Status::Ok();
}

inline lmflow::Status ForwardMetadata(lmflow::Context& context,
                                      const lmflow::Packet& source,
                                      lmflow::Packet* destination) {
  for (const std::string& key : source.MetadataKeys()) {
    int64_t i64_value = 0;
    double f64_value = 0.0;
    bool bool_value = false;
    const char* str_value = nullptr;
    if (source.Metadata(key.c_str(), &i64_value)) {
      LMFLOW_RET_CHECK_MSG(context, destination->SetMetadata(key.c_str(), i64_value) == LMFLOW_OK,
                           "failed to forward i64 packet metadata");
    } else if (source.Metadata(key.c_str(), &f64_value)) {
      LMFLOW_RET_CHECK_MSG(context, destination->SetMetadata(key.c_str(), f64_value) == LMFLOW_OK,
                           "failed to forward f64 packet metadata");
    } else if (source.Metadata(key.c_str(), &bool_value)) {
      LMFLOW_RET_CHECK_MSG(context, destination->SetMetadata(key.c_str(), bool_value) == LMFLOW_OK,
                           "failed to forward bool packet metadata");
    } else if (source.Metadata(key.c_str(), &str_value) && str_value != nullptr) {
      LMFLOW_RET_CHECK_MSG(context, destination->SetMetadata(key.c_str(), str_value) == LMFLOW_OK,
                           "failed to forward string packet metadata");
    }
  }
  return lmflow::Status::Ok();
}

class LetterboxResizeKernel final : public lmflow::Kernel {
 public:
  lmflow::Status Initialize(lmflow::Context& context) override {
    pad_value_ = 0;
    emit_metadata_ = true;
    int64_t width = 0;
    int64_t height = 0;
    LMFLOW_RET_CHECK_MSG(context, context.RequireOption("width", &width) == LMFLOW_OK,
                         "width is required and must be an integer");
    LMFLOW_RET_CHECK_MSG(context, context.RequireOption("height", &height) == LMFLOW_OK,
                         "height is required and must be an integer");
    LMFLOW_RET_CHECK_MSG(context, width > 0 && height > 0,
                         "width and height must be positive");
    target_width_ = width;
    target_height_ = height;

    if (context.HasOption("pad_value")) {
      int64_t value = 0;
      LMFLOW_RET_CHECK_MSG(context, context.RequireOption("pad_value", &value) == LMFLOW_OK,
                           "pad_value must be an integer");
      LMFLOW_RET_CHECK_MSG(context, value >= 0 && value <= 255,
                           "pad_value must be in [0, 255]");
      pad_value_ = static_cast<uint8_t>(value);
    }
    if (context.HasOption("emit_metadata")) {
      LMFLOW_RET_CHECK_MSG(
          context, context.RequireOption("emit_metadata", &emit_metadata_) == LMFLOW_OK,
          "emit_metadata must be a boolean");
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status BeginRun(lmflow::Context&) override { return lmflow::Status::Ok(); }

  lmflow::Status Process(lmflow::Context& context) override {
    lmflow::Packet input = context.TakeInput(0);
    LMFlowBuffer source{};
    LMFLOW_RET_CHECK_MSG(context, input.AsBuffer(&source),
                         "LetterboxResize input must be a Buffer packet");
    lmflow::Status validation = ValidateHwcInput(context, source);
    if (!validation.ok()) return validation;

    const int64_t input_width = source.shape[1];
    const int64_t input_height = source.shape[0];
    const int64_t channels = source.shape[2];
    const double scale = std::min(static_cast<double>(target_width_) / input_width,
                                  static_cast<double>(target_height_) / input_height);
    const long double scaled_width = static_cast<long double>(input_width) * scale;
    const long double scaled_height = static_cast<long double>(input_height) * scale;
    const int64_t resized_width = scaled_width >= target_width_
                                      ? target_width_
                                      : std::max<int64_t>(
                                            1, static_cast<int64_t>(scaled_width + 0.5L));
    const int64_t resized_height = scaled_height >= target_height_
                                       ? target_height_
                                       : std::max<int64_t>(
                                             1, static_cast<int64_t>(scaled_height + 0.5L));
    const int64_t pad_left = (target_width_ - resized_width) / 2;
    const int64_t pad_top = (target_height_ - resized_height) / 2;
    const int64_t pad_right = target_width_ - resized_width - pad_left;
    const int64_t pad_bottom = target_height_ - resized_height - pad_top;

    const int64_t output_shape[3] = {target_height_, target_width_, channels};
    size_t output_elements = 0;
    LMFLOW_RET_CHECK_MSG(
        context, CheckedShapeElements(output_shape, 3, sizeof(uint8_t), &output_elements),
        "LetterboxResize output shape is too large");
    LMFlowBuffer output{};
    lmflow::Packet packet =
        lmflow::Packet::NewBufferUninitialized(3, output_shape, LMFLOW_DTYPE_U8, &output);
    LMFLOW_RET_CHECK_MSG(context, !packet.IsEmpty() && output.data != nullptr,
                         "failed to allocate LetterboxResize output buffer");

    auto* output_data = static_cast<uint8_t*>(output.data);
    std::fill(output_data, output_data + output_elements, pad_value_);

    std::vector<BilinearAxisSample> x_samples(static_cast<size_t>(resized_width));
    for (int64_t x = 0; x < resized_width; ++x) {
      x_samples[static_cast<size_t>(x)] =
          ComputeBilinearAxis(x, resized_width, input_width);
    }
    for (int64_t y = 0; y < resized_height; ++y) {
      const BilinearAxisSample y_sample =
          ComputeBilinearAxis(y, resized_height, input_height);
      for (int64_t x = 0; x < resized_width; ++x) {
        const BilinearAxisSample& x_sample = x_samples[static_cast<size_t>(x)];
        uint8_t* destination =
            output_data + ((pad_top + y) * target_width_ + pad_left + x) * channels;
        for (int64_t channel = 0; channel < channels; ++channel) {
          destination[channel] = InterpolateChannel(source, y_sample, x_sample, channel);
        }
      }
    }

    if (emit_metadata_) {
      LMFLOW_RET_CHECK_MSG(context, packet.SetMetadata("scale", scale) == LMFLOW_OK,
                           "failed to attach letterbox scale metadata");
      LMFLOW_RET_CHECK_MSG(
          context, packet.SetMetadata("scaled_width", resized_width) == LMFLOW_OK,
          "failed to attach letterbox scaled_width metadata");
      LMFLOW_RET_CHECK_MSG(
          context, packet.SetMetadata("scaled_height", resized_height) == LMFLOW_OK,
          "failed to attach letterbox scaled_height metadata");
      LMFLOW_RET_CHECK_MSG(context, packet.SetMetadata("pad_left", pad_left) == LMFLOW_OK,
                           "failed to attach letterbox pad_left metadata");
      LMFLOW_RET_CHECK_MSG(context, packet.SetMetadata("pad_top", pad_top) == LMFLOW_OK,
                           "failed to attach letterbox pad_top metadata");
      LMFLOW_RET_CHECK_MSG(context, packet.SetMetadata("pad_right", pad_right) == LMFLOW_OK,
                           "failed to attach letterbox pad_right metadata");
      LMFLOW_RET_CHECK_MSG(context, packet.SetMetadata("pad_bottom", pad_bottom) == LMFLOW_OK,
                           "failed to attach letterbox pad_bottom metadata");
    }

    context.CounterAdd("letterbox.images_processed", 1);
    context.Emit(0, std::move(packet));
    return lmflow::Status::Ok();
  }

  lmflow::Status EndRun(lmflow::Context&) override { return lmflow::Status::Ok(); }
  lmflow::Status Shutdown(lmflow::Context&) override { return lmflow::Status::Ok(); }

  static void GetContract(lmflow::Contract& contract) {
    contract.InputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
    contract.OutputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
  }

 private:
  int64_t target_width_ = 0;
  int64_t target_height_ = 0;
  uint8_t pad_value_ = 0;
  bool emit_metadata_ = true;
};

class ImageToTensorKernel final : public lmflow::Kernel {
 public:
  lmflow::Status Initialize(lmflow::Context& context) override {
    bgr_to_rgb_ = false;
    std::string layout = "NCHW";
    if (context.HasOption("layout")) {
      const char* value = nullptr;
      LMFLOW_RET_CHECK_MSG(context, context.RequireOption("layout", &value) == LMFLOW_OK,
                           "layout must be a string");
      layout = value;
      for (char& character : layout) {
        character = static_cast<char>(std::toupper(static_cast<unsigned char>(character)));
      }
    }
    LMFLOW_RET_CHECK_MSG(context, layout == "NCHW" || layout == "NHWC",
                         "layout must be NCHW or NHWC");
    nchw_ = layout == "NCHW";

    lmflow::Status mean_status = ParseNormalization(context, "mean", 0.0, false, &mean_);
    if (!mean_status.ok()) return mean_status;
    lmflow::Status std_status = ParseNormalization(context, "std", 1.0, true, &std_);
    if (!std_status.ok()) return std_status;
    if (context.HasOption("bgr_to_rgb")) {
      LMFLOW_RET_CHECK_MSG(
          context, context.RequireOption("bgr_to_rgb", &bgr_to_rgb_) == LMFLOW_OK,
          "bgr_to_rgb must be a boolean");
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status BeginRun(lmflow::Context&) override { return lmflow::Status::Ok(); }

  lmflow::Status Process(lmflow::Context& context) override {
    lmflow::Packet input = context.TakeInput(0);
    LMFlowBuffer source{};
    LMFLOW_RET_CHECK_MSG(context, input.AsBuffer(&source),
                         "ImageToTensor input must be a Buffer packet");
    lmflow::Status validation = ValidateHwcInput(context, source);
    if (!validation.ok()) return validation;

    const int64_t height = source.shape[0];
    const int64_t width = source.shape[1];
    const int64_t channels = source.shape[2];
    LMFLOW_RET_CHECK_MSG(
        context,
        !mean_.per_channel || mean_.channel.size() == 1 ||
            mean_.channel.size() == static_cast<size_t>(channels),
        "mean array length must be 1 or match the image channel count");
    LMFLOW_RET_CHECK_MSG(
        context,
        !std_.per_channel || std_.channel.size() == 1 ||
            std_.channel.size() == static_cast<size_t>(channels),
        "std array length must be 1 or match the image channel count");
    LMFLOW_RET_CHECK_MSG(context, !bgr_to_rgb_ || channels >= 3,
                         "bgr_to_rgb requires at least three channels");

    const int64_t output_shape[3] = {nchw_ ? channels : height,
                                     nchw_ ? height : width,
                                     nchw_ ? width : channels};
    size_t output_elements = 0;
    LMFLOW_RET_CHECK_MSG(
        context, CheckedShapeElements(output_shape, 3, sizeof(float), &output_elements),
        "ImageToTensor output shape is too large");
    LMFlowBuffer output{};
    lmflow::Packet packet =
        lmflow::Packet::NewBufferUninitialized(3, output_shape, LMFLOW_DTYPE_F32, &output);
    LMFLOW_RET_CHECK_MSG(context, !packet.IsEmpty() && output.data != nullptr,
                         "failed to allocate ImageToTensor output buffer");

    auto* output_data = static_cast<float*>(output.data);
    for (int64_t y = 0; y < height; ++y) {
      for (int64_t x = 0; x < width; ++x) {
        for (int64_t channel = 0; channel < channels; ++channel) {
          int64_t source_channel = channel;
          if (bgr_to_rgb_ && channel < 3) {
            source_channel = channel == 0 ? 2 : (channel == 2 ? 0 : channel);
          }
          const double value = (static_cast<double>(
                                   HwcValue(source, y, x, source_channel)) -
                               mean_.At(static_cast<size_t>(channel))) /
                               std_.At(static_cast<size_t>(channel));
          LMFLOW_RET_CHECK_MSG(context, std::isfinite(value),
                               "normalization produced a non-finite tensor value");
          const int64_t offset = nchw_ ? (channel * height + y) * width + x
                                       : (y * width + x) * channels + channel;
          const float tensor_value = static_cast<float>(value);
          LMFLOW_RET_CHECK_MSG(context, std::isfinite(tensor_value),
                               "normalization produced a non-finite tensor value");
          output_data[offset] = tensor_value;
        }
      }
    }

    lmflow::Status meta_status = ForwardMetadata(context, input, &packet);
    if (!meta_status.ok()) return meta_status;

    context.CounterAdd("image_to_tensor.images_processed", 1);
    context.Emit(0, std::move(packet));
    return lmflow::Status::Ok();
  }

  lmflow::Status EndRun(lmflow::Context&) override { return lmflow::Status::Ok(); }
  lmflow::Status Shutdown(lmflow::Context&) override { return lmflow::Status::Ok(); }

  static void GetContract(lmflow::Contract& contract) {
    contract.InputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
    contract.OutputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
  }

 private:
  bool nchw_ = true;
  bool bgr_to_rgb_ = false;
  NormalizationValues mean_;
  NormalizationValues std_;
};

}  // namespace lmflow_image
