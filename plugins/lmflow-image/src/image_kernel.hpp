#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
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

inline bool IsLetterboxMetadataKey(std::string_view key) {
  return key == "scale" || key == "scaled_width" || key == "scaled_height" ||
         key == "pad_left" || key == "pad_top" || key == "pad_right" || key == "pad_bottom" ||
         key == "orig_width" || key == "orig_height";
}

inline lmflow::Status ForwardMetadata(lmflow::Context& context,
                                      const lmflow::Packet& source,
                                      lmflow::Packet* destination,
                                      bool skip_letterbox_keys = false) {
  for (const std::string& key : source.MetadataKeys()) {
    if (skip_letterbox_keys && IsLetterboxMetadataKey(key)) continue;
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

struct LetterboxGeometry {
  double scale = 1.0;
  int64_t scaled_width = 0;
  int64_t scaled_height = 0;
  int64_t pad_left = 0;
  int64_t pad_top = 0;
  int64_t pad_right = 0;
  int64_t pad_bottom = 0;
};

inline LetterboxGeometry ComputeLetterboxGeometry(int64_t input_width, int64_t input_height,
                                                  int64_t target_width, int64_t target_height) {
  LetterboxGeometry geom{};
  geom.scale = std::min(static_cast<double>(target_width) / input_width,
                        static_cast<double>(target_height) / input_height);
  const long double scaled_width = static_cast<long double>(input_width) * geom.scale;
  const long double scaled_height = static_cast<long double>(input_height) * geom.scale;
  geom.scaled_width = scaled_width >= target_width
                          ? target_width
                          : std::max<int64_t>(1, static_cast<int64_t>(scaled_width + 0.5L));
  geom.scaled_height = scaled_height >= target_height
                           ? target_height
                           : std::max<int64_t>(1, static_cast<int64_t>(scaled_height + 0.5L));
  geom.pad_left = (target_width - geom.scaled_width) / 2;
  geom.pad_top = (target_height - geom.scaled_height) / 2;
  geom.pad_right = target_width - geom.scaled_width - geom.pad_left;
  geom.pad_bottom = target_height - geom.scaled_height - geom.pad_top;
  return geom;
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
    const LetterboxGeometry geom =
        ComputeLetterboxGeometry(input_width, input_height, target_width_, target_height_);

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

    std::vector<BilinearAxisSample> x_samples(static_cast<size_t>(geom.scaled_width));
    for (int64_t x = 0; x < geom.scaled_width; ++x) {
      x_samples[static_cast<size_t>(x)] =
          ComputeBilinearAxis(x, geom.scaled_width, input_width);
    }
    for (int64_t y = 0; y < geom.scaled_height; ++y) {
      const BilinearAxisSample y_sample =
          ComputeBilinearAxis(y, geom.scaled_height, input_height);
      for (int64_t x = 0; x < geom.scaled_width; ++x) {
        const BilinearAxisSample& x_sample = x_samples[static_cast<size_t>(x)];
        uint8_t* destination =
            output_data + ((geom.pad_top + y) * target_width_ + geom.pad_left + x) * channels;
        for (int64_t channel = 0; channel < channels; ++channel) {
          destination[channel] = InterpolateChannel(source, y_sample, x_sample, channel);
        }
      }
    }

    lmflow::Status fwd_status =
        ForwardMetadata(context, input, &packet, /*skip_letterbox_keys=*/emit_metadata_);
    if (!fwd_status.ok()) return fwd_status;

    if (emit_metadata_) {
      LMFLOW_RET_CHECK_MSG(context, packet.SetMetadata("orig_width", input_width) == LMFLOW_OK,
                           "failed to attach letterbox orig_width metadata");
      LMFLOW_RET_CHECK_MSG(context, packet.SetMetadata("orig_height", input_height) == LMFLOW_OK,
                           "failed to attach letterbox orig_height metadata");
      LMFLOW_RET_CHECK_MSG(context, packet.SetMetadata("scale", geom.scale) == LMFLOW_OK,
                           "failed to attach letterbox scale metadata");
      LMFLOW_RET_CHECK_MSG(
          context, packet.SetMetadata("scaled_width", geom.scaled_width) == LMFLOW_OK,
          "failed to attach letterbox scaled_width metadata");
      LMFLOW_RET_CHECK_MSG(
          context, packet.SetMetadata("scaled_height", geom.scaled_height) == LMFLOW_OK,
          "failed to attach letterbox scaled_height metadata");
      LMFLOW_RET_CHECK_MSG(context, packet.SetMetadata("pad_left", geom.pad_left) == LMFLOW_OK,
                           "failed to attach letterbox pad_left metadata");
      LMFLOW_RET_CHECK_MSG(context, packet.SetMetadata("pad_top", geom.pad_top) == LMFLOW_OK,
                           "failed to attach letterbox pad_top metadata");
      LMFLOW_RET_CHECK_MSG(context, packet.SetMetadata("pad_right", geom.pad_right) == LMFLOW_OK,
                           "failed to attach letterbox pad_right metadata");
      LMFLOW_RET_CHECK_MSG(context, packet.SetMetadata("pad_bottom", geom.pad_bottom) == LMFLOW_OK,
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

namespace unletterbox_detail {

inline size_t ElementSize(int32_t dtype) {
  switch (dtype) {
    case LMFLOW_DTYPE_U8:
      return sizeof(uint8_t);
    case LMFLOW_DTYPE_F32:
      return sizeof(float);
    case LMFLOW_DTYPE_I32:
      return sizeof(int32_t);
    default:
      return 0;
  }
}

inline lmflow::Status ValidateBuffer(lmflow::Context& context, const LMFlowBuffer& buffer,
                                     bool check_dtype, const char* label) {
  LMFLOW_RET_CHECK_MSG(context, buffer.data != nullptr,
                       (std::string(label) + " buffer data is null").c_str());
  LMFLOW_RET_CHECK_MSG(context, buffer.device == LMFLOW_DEVICE_CPU,
                       (std::string(label) + " buffer device must be CPU").c_str());
  LMFLOW_RET_CHECK_MSG(context, buffer.ndim >= 2 && buffer.ndim <= 4,
                       (std::string(label) + " buffer ndim must be 2, 3, or 4").c_str());
  size_t elem_size = 1;
  if (check_dtype) {
    elem_size = ElementSize(buffer.dtype);
    LMFLOW_RET_CHECK_MSG(context, elem_size > 0,
                         (std::string(label) + " buffer dtype must be U8, F32, or I32").c_str());
  }
  uint64_t max_offset = 0;
  const uint64_t max_valid_offset =
      static_cast<uint64_t>(std::numeric_limits<std::ptrdiff_t>::max()) - elem_size;
  for (int32_t i = 0; i < buffer.ndim; ++i) {
    LMFLOW_RET_CHECK_MSG(context, buffer.shape[i] > 0,
                         (std::string(label) + " buffer dimensions must be positive").c_str());
    LMFLOW_RET_CHECK_MSG(context, buffer.strides[i] >= 0,
                         (std::string(label) + " buffer strides must be non-negative byte strides")
                             .c_str());
    const uint64_t span = static_cast<uint64_t>(buffer.shape[i] - 1);
    const uint64_t stride = static_cast<uint64_t>(buffer.strides[i]);
    if (span > 0 && stride > max_valid_offset / span) {
      return context.Fail(
          (std::string(label) + " buffer byte stride overflows addressable range").c_str());
    }
    const uint64_t dim_bytes = span * stride;
    if (dim_bytes > max_valid_offset - max_offset) {
      return context.Fail(
          (std::string(label) + " buffer byte extent overflows addressable range").c_str());
    }
    max_offset += dim_bytes;
  }
  return lmflow::Status::Ok();
}

inline BilinearAxisSample ComputeBilinearRoiAxis(int64_t dst_index, int64_t dst_length,
                                                 double crop_start, double crop_length,
                                                 int64_t src_length) {
  const double src = crop_start +
                     (static_cast<double>(dst_index) + 0.5) * crop_length /
                         static_cast<double>(dst_length) -
                     0.5;
  const double max_valid = static_cast<double>(src_length - 1);
  double lo = std::clamp(crop_start, 0.0, max_valid);
  double hi = std::clamp(crop_start + crop_length - 1.0, 0.0, max_valid);
  if (hi < lo) {
    const double mid = std::clamp(crop_start + 0.5 * crop_length - 0.5, 0.0, max_valid);
    lo = hi = mid;
  }
  const double clamped = std::clamp(src, lo, hi);
  const int64_t i0 = static_cast<int64_t>(std::floor(clamped));
  const int64_t max_i1 = std::min<int64_t>(src_length - 1, static_cast<int64_t>(std::ceil(hi)));
  const int64_t i1 = std::min<int64_t>(i0 + 1, max_i1);
  return {i0, i1, clamped - static_cast<double>(i0)};
}

inline int64_t ComputeNearestRoiAxis(int64_t dst_index, int64_t dst_length, double crop_start,
                                     double crop_length, int64_t src_length) {
  const double pos =
      crop_start +
      (static_cast<double>(dst_index) + 0.5) * crop_length / static_cast<double>(dst_length);
  const int64_t min_i =
      std::clamp<int64_t>(static_cast<int64_t>(std::floor(crop_start)), 0, src_length - 1);
  const int64_t max_i = std::clamp<int64_t>(
      static_cast<int64_t>(std::ceil(crop_start + crop_length)) - 1, min_i, src_length - 1);
  const int64_t idx = static_cast<int64_t>(std::floor(pos));
  return std::clamp<int64_t>(idx, min_i, max_i);
}

inline float ReadF32At(const uint8_t* base, int64_t byte_offset) {
  float value = 0.0f;
  std::memcpy(&value, base + byte_offset, sizeof(float));
  return value;
}

inline int32_t ReadI32At(const uint8_t* base, int64_t byte_offset) {
  int32_t value = 0;
  std::memcpy(&value, base + byte_offset, sizeof(int32_t));
  return value;
}

inline bool HasLetterboxMetadata(const lmflow::Packet& pkt) {
  return pkt.HasMetadata("pad_left") && pkt.HasMetadata("pad_top");
}

}  // namespace unletterbox_detail

// Inverse of LetterboxResize: removes letterbox padding and resizes the active region back to
// original spatial dimensions for 2D/3D/4D CPU U8, F32, or I32 images/masks/tensors.
// Supports:
// - 1-input mode [letterboxed]: reads letterbox geometry from packet metadata or explicit options.
// - 2-input mode [letterboxed, reference]: accepts either the original un-letterboxed image as
//   reference (recovering target dimensions and recomputing centered letterbox padding if metadata
//   was stripped) or a letterbox metadata carrier packet.
class UnletterboxKernel final : public lmflow::Kernel {
 public:
  enum class Layout { kAuto, kHw, kHwc, kChw, kNhwc, kNchw };
  enum class Interpolation { kAuto, kBilinear, kNearest };

  lmflow::Status Initialize(lmflow::Context& context) override {
    const size_t num_inputs = context.NumInputs();
    LMFLOW_RET_CHECK_MSG(
        context, num_inputs == 1 || num_inputs == 2,
        "Unletterbox expects 1 input [letterboxed] or 2 inputs [letterboxed, reference]");

    has_target_size_ = false;
    target_width_ = 0;
    target_height_ = 0;
    has_explicit_pad_ = false;
    pad_left_ = 0;
    pad_top_ = 0;
    pad_right_ = 0;
    pad_bottom_ = 0;
    layout_ = Layout::kAuto;
    interpolation_ = Interpolation::kAuto;
    strip_metadata_ = true;

    const bool has_w = context.HasOption("width");
    const bool has_h = context.HasOption("height");
    LMFLOW_RET_CHECK_MSG(context, has_w == has_h,
                         "Unletterbox width and height options must be specified together");
    if (has_w) {
      LMFLOW_RET_CHECK_MSG(context, context.RequireOption("width", &target_width_) == LMFLOW_OK,
                           "width must be an integer");
      LMFLOW_RET_CHECK_MSG(context, context.RequireOption("height", &target_height_) == LMFLOW_OK,
                           "height must be an integer");
      LMFLOW_RET_CHECK_MSG(context, target_width_ > 0 && target_height_ > 0,
                           "width and height must be positive");
      has_target_size_ = true;
    }

    auto parse_opt_pad = [&](const char* name, int64_t* out) -> lmflow::Status {
      if (!context.HasOption(name)) return lmflow::Status::Ok();
      int64_t v = 0;
      LMFLOW_RET_CHECK_MSG(context, context.RequireOption(name, &v) == LMFLOW_OK,
                           (std::string(name) + " must be an integer").c_str());
      LMFLOW_RET_CHECK_MSG(context, v >= 0,
                           (std::string(name) + " must be non-negative").c_str());
      *out = v;
      has_explicit_pad_ = true;
      return lmflow::Status::Ok();
    };
    lmflow::Status st = parse_opt_pad("pad_left", &pad_left_);
    if (!st.ok()) return st;
    st = parse_opt_pad("pad_top", &pad_top_);
    if (!st.ok()) return st;
    st = parse_opt_pad("pad_right", &pad_right_);
    if (!st.ok()) return st;
    st = parse_opt_pad("pad_bottom", &pad_bottom_);
    if (!st.ok()) return st;

    if (context.HasOption("layout")) {
      const char* raw = nullptr;
      LMFLOW_RET_CHECK_MSG(context, context.RequireOption("layout", &raw) == LMFLOW_OK,
                           "layout must be a string");
      std::string s = raw;
      for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
      if (s == "auto") {
        layout_ = Layout::kAuto;
      } else if (s == "hw") {
        layout_ = Layout::kHw;
      } else if (s == "hwc") {
        layout_ = Layout::kHwc;
      } else if (s == "chw") {
        layout_ = Layout::kChw;
      } else if (s == "nhwc") {
        layout_ = Layout::kNhwc;
      } else if (s == "nchw") {
        layout_ = Layout::kNchw;
      } else {
        return context.Fail("layout must be 'auto', 'hw', 'hwc', 'chw', 'nhwc', or 'nchw'");
      }
    }

    if (context.HasOption("interpolation")) {
      const char* raw = nullptr;
      LMFLOW_RET_CHECK_MSG(context, context.RequireOption("interpolation", &raw) == LMFLOW_OK,
                           "interpolation must be a string");
      std::string s = raw;
      for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
      if (s == "auto") {
        interpolation_ = Interpolation::kAuto;
      } else if (s == "bilinear") {
        interpolation_ = Interpolation::kBilinear;
      } else if (s == "nearest") {
        interpolation_ = Interpolation::kNearest;
      } else {
        return context.Fail("interpolation must be 'auto', 'bilinear', or 'nearest'");
      }
    }

    if (context.HasOption("strip_metadata")) {
      LMFLOW_RET_CHECK_MSG(
          context, context.RequireOption("strip_metadata", &strip_metadata_) == LMFLOW_OK,
          "strip_metadata must be a boolean");
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status BeginRun(lmflow::Context&) override { return lmflow::Status::Ok(); }

  lmflow::Status Process(lmflow::Context& context) override {
    const size_t num_inputs = context.NumInputs();
    LMFLOW_RET_CHECK_MSG(
        context, num_inputs == 1 || num_inputs == 2,
        "Unletterbox expects 1 input [letterboxed] or 2 inputs [letterboxed, reference]");

    lmflow::Packet input_pkt = context.TakeInput(0);
    LMFlowBuffer source{};
    LMFLOW_RET_CHECK_MSG(context, input_pkt.AsBuffer(&source),
                         "Unletterbox input 0 must be a Buffer packet");
    lmflow::Status st =
        unletterbox_detail::ValidateBuffer(context, source, /*check_dtype=*/true, "Unletterbox");
    if (!st.ok()) return st;

    const bool has_ref = (num_inputs == 2);
    lmflow::Packet ref_pkt;
    LMFlowBuffer ref_buf{};
    if (has_ref) {
      ref_pkt = context.TakeInput(1);
      LMFLOW_RET_CHECK_MSG(context, ref_pkt.AsBuffer(&ref_buf),
                           "Unletterbox input 1 (reference) must be a Buffer packet");
      st = unletterbox_detail::ValidateBuffer(context, ref_buf, /*check_dtype=*/false,
                                              "Unletterbox reference");
      if (!st.ok()) return st;
    }

    const bool in0_has_lb = unletterbox_detail::HasLetterboxMetadata(input_pkt);
    const bool ref_has_lb = has_ref && unletterbox_detail::HasLetterboxMetadata(ref_pkt);
    const lmflow::Packet* lb_meta_pkt = in0_has_lb ? &input_pkt : (ref_has_lb ? &ref_pkt : nullptr);

    // Inspect optional metadata canvas dimensions to disambiguate 3D/4D auto layouts.
    bool has_meta_canvas = false;
    int64_t meta_canvas_w = 0;
    int64_t meta_canvas_h = 0;
    int64_t meta_pad_left = 0;
    int64_t meta_pad_top = 0;
    int64_t meta_pad_right = 0;
    int64_t meta_pad_bottom = 0;
    int64_t meta_scaled_w = 0;
    int64_t meta_scaled_h = 0;
    bool meta_has_pad_rb = false;
    bool meta_has_scaled = false;

    if (lb_meta_pkt != nullptr) {
      LMFLOW_RET_CHECK_MSG(context,
                           lb_meta_pkt->Metadata("pad_left", &meta_pad_left) &&
                               lb_meta_pkt->Metadata("pad_top", &meta_pad_top) &&
                               meta_pad_left >= 0 && meta_pad_top >= 0,
                           "Unletterbox letterbox metadata pad_left/pad_top must be non-negative i64");
      if (lb_meta_pkt->HasMetadata("pad_right") || lb_meta_pkt->HasMetadata("pad_bottom")) {
        LMFLOW_RET_CHECK_MSG(
            context,
            lb_meta_pkt->Metadata("pad_right", &meta_pad_right) &&
                lb_meta_pkt->Metadata("pad_bottom", &meta_pad_bottom) &&
                meta_pad_right >= 0 && meta_pad_bottom >= 0,
            "Unletterbox letterbox metadata pad_right/pad_bottom must be non-negative i64");
        meta_has_pad_rb = true;
      }
      if (lb_meta_pkt->HasMetadata("scaled_width") || lb_meta_pkt->HasMetadata("scaled_height")) {
        LMFLOW_RET_CHECK_MSG(
            context,
            lb_meta_pkt->Metadata("scaled_width", &meta_scaled_w) &&
                lb_meta_pkt->Metadata("scaled_height", &meta_scaled_h) &&
                meta_scaled_w > 0 && meta_scaled_h > 0,
            "Unletterbox letterbox metadata scaled_width/scaled_height must be positive i64");
        meta_has_scaled = true;
      }
      if (meta_has_scaled && meta_has_pad_rb) {
        constexpr int64_t kMaxI64 = std::numeric_limits<int64_t>::max();
        LMFLOW_RET_CHECK_MSG(
            context,
            meta_pad_left <= kMaxI64 - meta_scaled_w &&
                meta_pad_left + meta_scaled_w <= kMaxI64 - meta_pad_right &&
                meta_pad_top <= kMaxI64 - meta_scaled_h &&
                meta_pad_top + meta_scaled_h <= kMaxI64 - meta_pad_bottom,
            "Unletterbox letterbox metadata canvas dimensions overflow");
        meta_canvas_w = meta_pad_left + meta_scaled_w + meta_pad_right;
        meta_canvas_h = meta_pad_top + meta_scaled_h + meta_pad_bottom;
        has_meta_canvas = true;
      }
    }

    // Resolve input tensor axes (N, C, H, W).
    int axis_n = -1;
    int axis_c = -1;
    int axis_h = 0;
    int axis_w = 1;
    if (source.ndim == 2) {
      LMFLOW_RET_CHECK_MSG(context, layout_ == Layout::kAuto || layout_ == Layout::kHw,
                           "Unletterbox 2D buffer requires layout 'auto' or 'hw'");
      axis_h = 0;
      axis_w = 1;
    } else if (source.ndim == 3) {
      bool is_chw = false;
      if (layout_ == Layout::kHwc) {
        is_chw = false;
      } else if (layout_ == Layout::kChw) {
        is_chw = true;
      } else if (layout_ == Layout::kAuto) {
        bool decided = false;
        if (has_meta_canvas) {
          const bool hwc_match =
              (source.shape[0] == meta_canvas_h && source.shape[1] == meta_canvas_w);
          const bool chw_match =
              (source.shape[1] == meta_canvas_h && source.shape[2] == meta_canvas_w);
          if (hwc_match != chw_match) {
            is_chw = chw_match;
            decided = true;
          }
        }
        if (!decided) {
          if (source.dtype == LMFLOW_DTYPE_U8) {
            is_chw = false;
          } else if (source.shape[2] <= 4 && source.shape[0] > 4 && source.shape[1] > 4) {
            is_chw = false;
          } else if (source.shape[0] <= 4 && source.shape[1] > 4 && source.shape[2] > 4) {
            is_chw = true;
          } else if (source.shape[2] == 1) {
            is_chw = false;
          } else if (source.shape[0] == 1) {
            is_chw = true;
          } else {
            is_chw = false;
          }
        }
      } else {
        return context.Fail("Unletterbox 3D buffer requires layout 'auto', 'hwc', or 'chw'");
      }
      if (is_chw) {
        axis_c = 0;
        axis_h = 1;
        axis_w = 2;
      } else {
        axis_h = 0;
        axis_w = 1;
        axis_c = 2;
      }
    } else {  // source.ndim == 4
      bool is_nhwc = false;
      if (layout_ == Layout::kNhwc) {
        is_nhwc = true;
      } else if (layout_ == Layout::kNchw) {
        is_nhwc = false;
      } else if (layout_ == Layout::kAuto) {
        bool decided = false;
        if (has_meta_canvas) {
          const bool nhwc_match =
              (source.shape[1] == meta_canvas_h && source.shape[2] == meta_canvas_w);
          const bool nchw_match =
              (source.shape[2] == meta_canvas_h && source.shape[3] == meta_canvas_w);
          if (nhwc_match != nchw_match) {
            is_nhwc = nhwc_match;
            decided = true;
          }
        }
        if (!decided) {
          is_nhwc = (source.shape[3] <= 4 && source.shape[1] > 4 && source.shape[2] > 4);
        }
      } else {
        return context.Fail("Unletterbox 4D buffer requires layout 'auto', 'nchw', or 'nhwc'");
      }
      axis_n = 0;
      if (is_nhwc) {
        axis_h = 1;
        axis_w = 2;
        axis_c = 3;
      } else {
        axis_c = 1;
        axis_h = 2;
        axis_w = 3;
      }
    }

    const int64_t batch = (axis_n >= 0) ? source.shape[axis_n] : 1;
    const int64_t channels = (axis_c >= 0) ? source.shape[axis_c] : 1;
    const int64_t in_h = source.shape[axis_h];
    const int64_t in_w = source.shape[axis_w];

    // Resolve output spatial size (out_w, out_h).
    int64_t out_w = 0;
    int64_t out_h = 0;
    if (has_target_size_) {
      out_w = target_width_;
      out_h = target_height_;
    } else if (has_ref && !ref_has_lb) {
      if (ref_buf.ndim == 2 || ref_buf.ndim == 3) {
        out_h = ref_buf.shape[0];
        out_w = ref_buf.shape[1];
      } else {
        const bool ref_nhwc =
            (ref_buf.shape[3] <= 4 && ref_buf.shape[1] > 4 && ref_buf.shape[2] > 4);
        out_h = ref_nhwc ? ref_buf.shape[1] : ref_buf.shape[2];
        out_w = ref_nhwc ? ref_buf.shape[2] : ref_buf.shape[3];
      }
    } else {
      const lmflow::Packet* orig_meta_pkt =
          (input_pkt.HasMetadata("orig_width") && input_pkt.HasMetadata("orig_height"))
              ? &input_pkt
              : ((has_ref && ref_pkt.HasMetadata("orig_width") &&
                  ref_pkt.HasMetadata("orig_height"))
                     ? &ref_pkt
                     : nullptr);
      if (orig_meta_pkt != nullptr) {
        LMFLOW_RET_CHECK_MSG(
            context,
            orig_meta_pkt->Metadata("orig_width", &out_w) &&
                orig_meta_pkt->Metadata("orig_height", &out_h) && out_w > 0 && out_h > 0,
            "Unletterbox orig_width/orig_height metadata must be positive i64");
      } else if (lb_meta_pkt != nullptr && meta_has_scaled && lb_meta_pkt->HasMetadata("scale")) {
        double scale = 0.0;
        LMFLOW_RET_CHECK_MSG(
            context,
            lb_meta_pkt->Metadata("scale", &scale) && std::isfinite(scale) && scale > 0.0,
            "Unletterbox scale metadata must be a finite positive number");
        const double est_w = static_cast<double>(meta_scaled_w) / scale;
        const double est_h = static_cast<double>(meta_scaled_h) / scale;
        LMFLOW_RET_CHECK_MSG(
            context,
            std::isfinite(est_w) && std::isfinite(est_h) && est_w > 0.0 && est_h > 0.0 &&
                est_w <= static_cast<double>(std::numeric_limits<int64_t>::max() / 2) &&
                est_h <= static_cast<double>(std::numeric_limits<int64_t>::max() / 2),
            "Unletterbox derived target dimensions overflow");
        out_w = std::max<int64_t>(1, static_cast<int64_t>(std::llround(est_w)));
        out_h = std::max<int64_t>(1, static_cast<int64_t>(std::llround(est_h)));
      } else {
        return context.Fail(
            "Unletterbox requires orig_width/orig_height or scale metadata, a reference image "
            "input, or explicit width and height options");
      }
    }

    // Resolve active crop ROI inside input [0, in_w) x [0, in_h).
    double crop_x0 = 0.0;
    double crop_y0 = 0.0;
    double crop_w = 0.0;
    double crop_h = 0.0;
    if (has_explicit_pad_) {
      LMFLOW_RET_CHECK_MSG(
          context,
          pad_left_ < in_w && pad_right_ < in_w - pad_left_ && pad_top_ < in_h &&
              pad_bottom_ < in_h - pad_top_,
          "Unletterbox explicit pad_* options leave no active pixels");
      crop_x0 = static_cast<double>(pad_left_);
      crop_y0 = static_cast<double>(pad_top_);
      crop_w = static_cast<double>(in_w - pad_left_ - pad_right_);
      crop_h = static_cast<double>(in_h - pad_top_ - pad_bottom_);
    } else if (lb_meta_pkt != nullptr) {
      if (has_meta_canvas) {
        if (in_w == meta_canvas_w) {
          crop_x0 = static_cast<double>(meta_pad_left);
          crop_w = static_cast<double>(meta_scaled_w);
        } else {
          const double rx = static_cast<double>(in_w) / static_cast<double>(meta_canvas_w);
          crop_x0 = static_cast<double>(meta_pad_left) * rx;
          crop_w = static_cast<double>(meta_scaled_w) * rx;
        }
        if (in_h == meta_canvas_h) {
          crop_y0 = static_cast<double>(meta_pad_top);
          crop_h = static_cast<double>(meta_scaled_h);
        } else {
          const double ry = static_cast<double>(in_h) / static_cast<double>(meta_canvas_h);
          crop_y0 = static_cast<double>(meta_pad_top) * ry;
          crop_h = static_cast<double>(meta_scaled_h) * ry;
        }
      } else if (meta_has_scaled) {
        LMFLOW_RET_CHECK_MSG(
            context,
            meta_pad_left < in_w && meta_scaled_w <= in_w - meta_pad_left &&
                meta_pad_top < in_h && meta_scaled_h <= in_h - meta_pad_top,
            "Unletterbox metadata pad + scaled dimensions exceed input buffer dimensions");
        crop_x0 = static_cast<double>(meta_pad_left);
        crop_y0 = static_cast<double>(meta_pad_top);
        crop_w = static_cast<double>(meta_scaled_w);
        crop_h = static_cast<double>(meta_scaled_h);
      } else if (meta_has_pad_rb) {
        LMFLOW_RET_CHECK_MSG(
            context,
            meta_pad_left < in_w && meta_pad_right < in_w - meta_pad_left &&
                meta_pad_top < in_h && meta_pad_bottom < in_h - meta_pad_top,
            "Unletterbox metadata pad_* dimensions leave no active pixels");
        crop_x0 = static_cast<double>(meta_pad_left);
        crop_y0 = static_cast<double>(meta_pad_top);
        crop_w = static_cast<double>(in_w - meta_pad_left - meta_pad_right);
        crop_h = static_cast<double>(in_h - meta_pad_top - meta_pad_bottom);
      } else {
        return context.Fail(
            "Unletterbox letterbox metadata must include scaled_width/scaled_height or "
            "pad_right/pad_bottom");
      }
    } else {
      const LetterboxGeometry geom = ComputeLetterboxGeometry(out_w, out_h, in_w, in_h);
      crop_x0 = static_cast<double>(geom.pad_left);
      crop_y0 = static_cast<double>(geom.pad_top);
      crop_w = static_cast<double>(geom.scaled_width);
      crop_h = static_cast<double>(geom.scaled_height);
    }

    LMFLOW_RET_CHECK_MSG(context,
                         std::isfinite(crop_x0) && std::isfinite(crop_y0) &&
                             std::isfinite(crop_w) && std::isfinite(crop_h) && crop_w > 0.0 &&
                             crop_h > 0.0,
                         "Unletterbox computed invalid active crop region");

    bool use_nearest = false;
    if (interpolation_ == Interpolation::kAuto) {
      use_nearest = (source.dtype == LMFLOW_DTYPE_I32);
    } else if (interpolation_ == Interpolation::kNearest) {
      use_nearest = true;
    } else {
      LMFLOW_RET_CHECK_MSG(
          context, source.dtype != LMFLOW_DTYPE_I32,
          "Unletterbox bilinear interpolation is not supported for I32 tensors; use 'nearest' or 'auto'");
      use_nearest = false;
    }

    int64_t out_shape[4] = {0, 0, 0, 0};
    for (int32_t i = 0; i < source.ndim; ++i) out_shape[i] = source.shape[i];
    out_shape[axis_h] = out_h;
    out_shape[axis_w] = out_w;

    const size_t elem_size = unletterbox_detail::ElementSize(source.dtype);
    size_t out_elements = 0;
    LMFLOW_RET_CHECK_MSG(
        context, CheckedShapeElements(out_shape, source.ndim, elem_size, &out_elements),
        "Unletterbox output shape is too large");

    LMFlowBuffer output{};
    lmflow::Packet out_pkt =
        lmflow::Packet::NewBufferUninitialized(source.ndim, out_shape, source.dtype, &output);
    LMFLOW_RET_CHECK_MSG(context, !out_pkt.IsEmpty() && output.data != nullptr,
                         "failed to allocate Unletterbox output buffer");

    // Compute element strides for contiguous destination layout.
    int64_t out_elem_strides[4] = {0, 0, 0, 0};
    int64_t running_stride = 1;
    for (int32_t i = source.ndim - 1; i >= 0; --i) {
      out_elem_strides[i] = running_stride;
      running_stride *= out_shape[i];
    }
    const int64_t src_sn = (axis_n >= 0) ? source.strides[axis_n] : 0;
    const int64_t src_sc = (axis_c >= 0) ? source.strides[axis_c] : 0;
    const int64_t src_sy = source.strides[axis_h];
    const int64_t src_sx = source.strides[axis_w];

    const int64_t dst_sn = (axis_n >= 0) ? out_elem_strides[axis_n] : 0;
    const int64_t dst_sc = (axis_c >= 0) ? out_elem_strides[axis_c] : 0;
    const int64_t dst_sy = out_elem_strides[axis_h];
    const int64_t dst_sx = out_elem_strides[axis_w];

    const auto* src_bytes = static_cast<const uint8_t*>(source.data);

    auto validate_f32_roi = [&](int64_t y_lo, int64_t y_hi, int64_t x_lo,
                                int64_t x_hi) -> lmflow::Status {
      for (int64_t n = 0; n < batch; ++n) {
        const int64_t n_off = n * src_sn;
        for (int64_t y = y_lo; y <= y_hi; ++y) {
          const int64_t ny_off = n_off + y * src_sy;
          for (int64_t x = x_lo; x <= x_hi; ++x) {
            const int64_t nyx_off = ny_off + x * src_sx;
            for (int64_t c = 0; c < channels; ++c) {
              const float v = unletterbox_detail::ReadF32At(src_bytes, nyx_off + c * src_sc);
              LMFLOW_RET_CHECK_MSG(context, std::isfinite(v),
                                   "Unletterbox F32 input contains non-finite value");
            }
          }
        }
      }
      return lmflow::Status::Ok();
    };

    if (use_nearest) {
      std::vector<int64_t> x_idx(static_cast<size_t>(out_w));
      std::vector<int64_t> y_idx(static_cast<size_t>(out_h));
      int64_t x_lo = in_w - 1;
      int64_t x_hi = 0;
      int64_t y_lo = in_h - 1;
      int64_t y_hi = 0;
      for (int64_t x = 0; x < out_w; ++x) {
        const int64_t idx =
            unletterbox_detail::ComputeNearestRoiAxis(x, out_w, crop_x0, crop_w, in_w);
        x_idx[static_cast<size_t>(x)] = idx;
        x_lo = std::min(x_lo, idx);
        x_hi = std::max(x_hi, idx);
      }
      for (int64_t y = 0; y < out_h; ++y) {
        const int64_t idx =
            unletterbox_detail::ComputeNearestRoiAxis(y, out_h, crop_y0, crop_h, in_h);
        y_idx[static_cast<size_t>(y)] = idx;
        y_lo = std::min(y_lo, idx);
        y_hi = std::max(y_hi, idx);
      }
      if (source.dtype == LMFLOW_DTYPE_F32) {
        st = validate_f32_roi(y_lo, y_hi, x_lo, x_hi);
        if (!st.ok()) return st;
      }

      if (source.dtype == LMFLOW_DTYPE_U8) {
        auto* dst = static_cast<uint8_t*>(output.data);
        for (int64_t n = 0; n < batch; ++n) {
          const int64_t sn_off = n * src_sn;
          const int64_t dn_off = n * dst_sn;
          for (int64_t y = 0; y < out_h; ++y) {
            const int64_t sy_off = sn_off + y_idx[static_cast<size_t>(y)] * src_sy;
            const int64_t dy_off = dn_off + y * dst_sy;
            for (int64_t x = 0; x < out_w; ++x) {
              const int64_t sx_off = sy_off + x_idx[static_cast<size_t>(x)] * src_sx;
              const int64_t dx_off = dy_off + x * dst_sx;
              for (int64_t c = 0; c < channels; ++c) {
                dst[dx_off + c * dst_sc] = src_bytes[sx_off + c * src_sc];
              }
            }
          }
        }
      } else if (source.dtype == LMFLOW_DTYPE_F32) {
        auto* dst = static_cast<float*>(output.data);
        for (int64_t n = 0; n < batch; ++n) {
          const int64_t sn_off = n * src_sn;
          const int64_t dn_off = n * dst_sn;
          for (int64_t y = 0; y < out_h; ++y) {
            const int64_t sy_off = sn_off + y_idx[static_cast<size_t>(y)] * src_sy;
            const int64_t dy_off = dn_off + y * dst_sy;
            for (int64_t x = 0; x < out_w; ++x) {
              const int64_t sx_off = sy_off + x_idx[static_cast<size_t>(x)] * src_sx;
              const int64_t dx_off = dy_off + x * dst_sx;
              for (int64_t c = 0; c < channels; ++c) {
                dst[dx_off + c * dst_sc] =
                    unletterbox_detail::ReadF32At(src_bytes, sx_off + c * src_sc);
              }
            }
          }
        }
      } else {  // LMFLOW_DTYPE_I32
        auto* dst = static_cast<int32_t*>(output.data);
        for (int64_t n = 0; n < batch; ++n) {
          const int64_t sn_off = n * src_sn;
          const int64_t dn_off = n * dst_sn;
          for (int64_t y = 0; y < out_h; ++y) {
            const int64_t sy_off = sn_off + y_idx[static_cast<size_t>(y)] * src_sy;
            const int64_t dy_off = dn_off + y * dst_sy;
            for (int64_t x = 0; x < out_w; ++x) {
              const int64_t sx_off = sy_off + x_idx[static_cast<size_t>(x)] * src_sx;
              const int64_t dx_off = dy_off + x * dst_sx;
              for (int64_t c = 0; c < channels; ++c) {
                dst[dx_off + c * dst_sc] =
                    unletterbox_detail::ReadI32At(src_bytes, sx_off + c * src_sc);
              }
            }
          }
        }
      }
    } else {
      std::vector<BilinearAxisSample> x_samples(static_cast<size_t>(out_w));
      std::vector<BilinearAxisSample> y_samples(static_cast<size_t>(out_h));
      int64_t x_lo = in_w - 1;
      int64_t x_hi = 0;
      int64_t y_lo = in_h - 1;
      int64_t y_hi = 0;
      for (int64_t x = 0; x < out_w; ++x) {
        const BilinearAxisSample s =
            unletterbox_detail::ComputeBilinearRoiAxis(x, out_w, crop_x0, crop_w, in_w);
        x_samples[static_cast<size_t>(x)] = s;
        x_lo = std::min(x_lo, s.i0);
        x_hi = std::max(x_hi, s.i1);
      }
      for (int64_t y = 0; y < out_h; ++y) {
        const BilinearAxisSample s =
            unletterbox_detail::ComputeBilinearRoiAxis(y, out_h, crop_y0, crop_h, in_h);
        y_samples[static_cast<size_t>(y)] = s;
        y_lo = std::min(y_lo, s.i0);
        y_hi = std::max(y_hi, s.i1);
      }
      if (source.dtype == LMFLOW_DTYPE_F32) {
        st = validate_f32_roi(y_lo, y_hi, x_lo, x_hi);
        if (!st.ok()) return st;
      }

      if (source.dtype == LMFLOW_DTYPE_U8) {
        auto* dst = static_cast<uint8_t*>(output.data);
        for (int64_t n = 0; n < batch; ++n) {
          const int64_t sn_off = n * src_sn;
          const int64_t dn_off = n * dst_sn;
          for (int64_t y = 0; y < out_h; ++y) {
            const BilinearAxisSample& ys = y_samples[static_cast<size_t>(y)];
            const int64_t sy0 = sn_off + ys.i0 * src_sy;
            const int64_t sy1 = sn_off + ys.i1 * src_sy;
            const int64_t dy_off = dn_off + y * dst_sy;
            const double wy0 = 1.0 - ys.weight;
            const double wy1 = ys.weight;
            for (int64_t x = 0; x < out_w; ++x) {
              const BilinearAxisSample& xs = x_samples[static_cast<size_t>(x)];
              const int64_t x0 = xs.i0 * src_sx;
              const int64_t x1 = xs.i1 * src_sx;
              const int64_t dx_off = dy_off + x * dst_sx;
              const double wx0 = 1.0 - xs.weight;
              const double wx1 = xs.weight;
              for (int64_t c = 0; c < channels; ++c) {
                const int64_t coff = c * src_sc;
                const double top = wx0 * src_bytes[sy0 + x0 + coff] +
                                   wx1 * src_bytes[sy0 + x1 + coff];
                const double bot = wx0 * src_bytes[sy1 + x0 + coff] +
                                   wx1 * src_bytes[sy1 + x1 + coff];
                const double v = std::round(wy0 * top + wy1 * bot);
                dst[dx_off + c * dst_sc] = static_cast<uint8_t>(std::clamp(v, 0.0, 255.0));
              }
            }
          }
        }
      } else {  // LMFLOW_DTYPE_F32
        auto* dst = static_cast<float*>(output.data);
        for (int64_t n = 0; n < batch; ++n) {
          const int64_t sn_off = n * src_sn;
          const int64_t dn_off = n * dst_sn;
          for (int64_t y = 0; y < out_h; ++y) {
            const BilinearAxisSample& ys = y_samples[static_cast<size_t>(y)];
            const int64_t sy0 = sn_off + ys.i0 * src_sy;
            const int64_t sy1 = sn_off + ys.i1 * src_sy;
            const int64_t dy_off = dn_off + y * dst_sy;
            const double wy0 = 1.0 - ys.weight;
            const double wy1 = ys.weight;
            for (int64_t x = 0; x < out_w; ++x) {
              const BilinearAxisSample& xs = x_samples[static_cast<size_t>(x)];
              const int64_t x0 = xs.i0 * src_sx;
              const int64_t x1 = xs.i1 * src_sx;
              const int64_t dx_off = dy_off + x * dst_sx;
              const double wx0 = 1.0 - xs.weight;
              const double wx1 = xs.weight;
              for (int64_t c = 0; c < channels; ++c) {
                const int64_t coff = c * src_sc;
                const double v00 = unletterbox_detail::ReadF32At(src_bytes, sy0 + x0 + coff);
                const double v01 = unletterbox_detail::ReadF32At(src_bytes, sy0 + x1 + coff);
                const double v10 = unletterbox_detail::ReadF32At(src_bytes, sy1 + x0 + coff);
                const double v11 = unletterbox_detail::ReadF32At(src_bytes, sy1 + x1 + coff);
                const double top = wx0 * v00 + wx1 * v01;
                const double bot = wx0 * v10 + wx1 * v11;
                dst[dx_off + c * dst_sc] = static_cast<float>(wy0 * top + wy1 * bot);
              }
            }
          }
        }
      }
    }

    if (has_ref) {
      st = ForwardMetadata(context, ref_pkt, &out_pkt, strip_metadata_);
      if (!st.ok()) return st;
    }
    st = ForwardMetadata(context, input_pkt, &out_pkt, strip_metadata_);
    if (!st.ok()) return st;

    context.CounterAdd("unletterbox.images_processed", 1);
    context.Emit(0, std::move(out_pkt));
    return lmflow::Status::Ok();
  }

  lmflow::Status EndRun(lmflow::Context&) override { return lmflow::Status::Ok(); }
  lmflow::Status Shutdown(lmflow::Context&) override { return lmflow::Status::Ok(); }

  static void GetContract(lmflow::Contract& contract) {
    contract.InputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
    if (contract.NumInputs() >= 2) {
      contract.InputSetBuiltin(1, LMFLOW_TYPE_BUFFER);
    }
    contract.OutputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
  }

 private:
  bool has_target_size_ = false;
  int64_t target_width_ = 0;
  int64_t target_height_ = 0;
  bool has_explicit_pad_ = false;
  int64_t pad_left_ = 0;
  int64_t pad_top_ = 0;
  int64_t pad_right_ = 0;
  int64_t pad_bottom_ = 0;
  Layout layout_ = Layout::kAuto;
  Interpolation interpolation_ = Interpolation::kAuto;
  bool strip_metadata_ = true;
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
