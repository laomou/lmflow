// to_tensor.cc —— OpenCL 图像转推理张量融合算子(注册名 "OclToTensor")。
//
// 在单次 GPU dispatch 内完成 dtype 转换(U8/F32 -> F32)、可选 R/B 通道交换、缩放、
// 逐通道减均值/除标准差归一化以及布局重排(HWC -> NCHW / CHW / NHWC / HWC):
//   out[c, y, x] = (float(in[y, x, src_c]) * scale - mean[c]) / std[c]
//
// 选项:
//   - layout:  可选字符串(默认 "nchw",不区分大小写):"nchw" [1,C,H,W] / "chw" [C,H,W] /
//              "nhwc" [1,H,W,C] / "hwc" [H,W,C]。
//   - scale:   可选有限浮点数(默认 1.0)。
//   - mean:    可选有限浮点数或长度 1..4 的浮点数组(默认 0.0)。
//   - std:     可选有限正浮点数或长度 1..4 的正浮点数组(默认 1.0)。
//   - swap_rb: 可选布尔值(默认 false),为 true 时交换通道 0 与 2(要求输入 C >= 3)。
//
// 输入:ocl::Image(LMFLOW_DTYPE_U8 或 LMFLOW_DTYPE_F32,2D [H, W] 或 3D [H, W, C],1 <= C <= 4)。
// 输出:ocl::Image(LMFLOW_DTYPE_F32)。
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <locale>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include <lmflow/opencl.hpp>

namespace {

const char* kToTensorSource = R"CLC(
__kernel void to_tensor_u8_to_f32(__global const uchar* src, __global float* dst,
                                  const int height, const int width, const int channels,
                                  const int planar, const int swap_rb,
                                  const float scale, const float4 mean, const float4 inv_std) {
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if (x >= width || y >= height) return;

  const float m[4] = { mean.s0, mean.s1, mean.s2, mean.s3 };
  const float inv[4] = { inv_std.s0, inv_std.s1, inv_std.s2, inv_std.s3 };
  const long pixel = (long)y * width + x;
  const long hw = (long)height * width;
  const long src_base = pixel * channels;

  for (int c = 0; c < channels; ++c) {
    int src_c = c;
    if (swap_rb && c < 3) {
      src_c = (c == 0) ? 2 : ((c == 2) ? 0 : c);
    }
    const float val = ((float)src[src_base + src_c] * scale - m[c]) * inv[c];
    const long dst_idx = planar ? ((long)c * hw + pixel) : (src_base + c);
    dst[dst_idx] = val;
  }
}

__kernel void to_tensor_f32_to_f32(__global const float* src, __global float* dst,
                                   const int height, const int width, const int channels,
                                   const int planar, const int swap_rb,
                                   const float scale, const float4 mean, const float4 inv_std) {
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if (x >= width || y >= height) return;

  const float m[4] = { mean.s0, mean.s1, mean.s2, mean.s3 };
  const float inv[4] = { inv_std.s0, inv_std.s1, inv_std.s2, inv_std.s3 };
  const long pixel = (long)y * width + x;
  const long hw = (long)height * width;
  const long src_base = pixel * channels;

  for (int c = 0; c < channels; ++c) {
    int src_c = c;
    if (swap_rb && c < 3) {
      src_c = (c == 0) ? 2 : ((c == 2) ? 0 : c);
    }
    const float val = (src[src_base + src_c] * scale - m[c]) * inv[c];
    const long dst_idx = planar ? ((long)c * hw + pixel) : (src_base + c);
    dst[dst_idx] = val;
  }
}
)CLC";

enum class TensorLayout {
  kNchw,
  kChw,
  kNhwc,
  kHwc,
};

struct ChannelParams {
  bool per_channel = false;
  double scalar = 0.0;
  std::vector<double> values;

  double At(int channel) const {
    if (!per_channel) return scalar;
    return values.size() == 1 ? values[0] : values[static_cast<size_t>(channel)];
  }
};

// Strict JSON reader for top-level scalar or numeric-array options so malformed entries
// (strings, booleans, nulls, empty arrays) are rejected instead of coerced to 0.0.
class StrictJsonOptionReader {
 public:
  explicit StrictJsonOptionReader(std::string_view text) : text_(text) {}

  enum class Result { kNotFound, kOk, kInvalid };

  Result Extract(std::string_view key_name, ChannelParams* out) {
    pos_ = 0;
    SkipWs();
    if (!Consume('{')) return Result::kInvalid;
    SkipWs();
    if (Consume('}')) return Result::kNotFound;

    while (true) {
      std::string key;
      if (!ParseString(&key)) return Result::kInvalid;
      SkipWs();
      if (!Consume(':')) return Result::kInvalid;
      SkipWs();

      if (key == key_name) {
        if (pos_ >= text_.size()) return Result::kInvalid;
        if (text_[pos_] == '[') {
          if (!ParseNumberArray(&out->values) || out->values.empty()) return Result::kInvalid;
          out->per_channel = true;
          return Result::kOk;
        }
        double scalar = 0.0;
        if (!ParseNumber(&scalar)) return Result::kInvalid;
        out->per_channel = false;
        out->scalar = scalar;
        out->values.clear();
        return Result::kOk;
      }

      if (!SkipValue(0)) return Result::kInvalid;
      SkipWs();
      if (Consume('}')) return Result::kNotFound;
      if (!Consume(',')) return Result::kInvalid;
      SkipWs();
    }
  }

 private:
  void SkipWs() {
    while (pos_ < text_.size()) {
      const char c = text_[pos_];
      if (c != ' ' && c != '\t' && c != '\r' && c != '\n') break;
      ++pos_;
    }
  }

  bool Consume(char expected) {
    if (pos_ >= text_.size() || text_[pos_] != expected) return false;
    ++pos_;
    return true;
  }

  bool ParseHex4(uint32_t* value) {
    if (pos_ + 4 > text_.size()) return false;
    *value = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = text_[pos_++];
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
    while (pos_ < text_.size()) {
      const unsigned char c = static_cast<unsigned char>(text_[pos_++]);
      if (c == '"') return true;
      if (c < 0x20) return false;
      if (c != '\\') {
        if (out) out->push_back(static_cast<char>(c));
        continue;
      }
      if (pos_ >= text_.size()) return false;
      const char esc = text_[pos_++];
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
            if (pos_ + 2 > text_.size() || text_[pos_] != '\\' || text_[pos_ + 1] != 'u') {
              return false;
            }
            pos_ += 2;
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
    const size_t start = pos_;
    if (pos_ < text_.size() && text_[pos_] == '-') ++pos_;
    if (pos_ >= text_.size()) return false;
    if (text_[pos_] == '0') {
      ++pos_;
    } else if (text_[pos_] >= '1' && text_[pos_] <= '9') {
      while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') ++pos_;
    } else {
      return false;
    }
    if (pos_ < text_.size() && text_[pos_] == '.') {
      ++pos_;
      const size_t frac = pos_;
      while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') ++pos_;
      if (pos_ == frac) return false;
    }
    if (pos_ < text_.size() && (text_[pos_] == 'e' || text_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < text_.size() && (text_[pos_] == '+' || text_[pos_] == '-')) ++pos_;
      const size_t exp = pos_;
      while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') ++pos_;
      if (pos_ == exp) return false;
    }
    if (out) {
      std::istringstream iss(std::string(text_.substr(start, pos_ - start)));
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
    SkipWs();
    if (Consume(']')) return true;
    while (true) {
      double value = 0.0;
      if (!ParseNumber(&value)) return false;
      out->push_back(value);
      SkipWs();
      if (Consume(']')) return true;
      if (!Consume(',')) return false;
      SkipWs();
    }
  }

  bool ParseLiteral(std::string_view lit) {
    if (text_.substr(pos_, lit.size()) != lit) return false;
    pos_ += lit.size();
    return true;
  }

  bool SkipValue(unsigned depth) {
    if (depth > 128 || pos_ >= text_.size()) return false;
    switch (text_[pos_]) {
      case '"':
        return ParseString(nullptr);
      case '{': {
        ++pos_;
        SkipWs();
        if (Consume('}')) return true;
        while (true) {
          if (!ParseString(nullptr)) return false;
          SkipWs();
          if (!Consume(':')) return false;
          SkipWs();
          if (!SkipValue(depth + 1)) return false;
          SkipWs();
          if (Consume('}')) return true;
          if (!Consume(',')) return false;
          SkipWs();
        }
      }
      case '[': {
        ++pos_;
        SkipWs();
        if (Consume(']')) return true;
        while (true) {
          if (!SkipValue(depth + 1)) return false;
          SkipWs();
          if (Consume(']')) return true;
          if (!Consume(',')) return false;
          SkipWs();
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
  size_t pos_ = 0;
};

lmflow::Status ParseChannelOption(lmflow::Context& cc, const char* name, double default_val,
                                  bool require_positive, ChannelParams* out) {
  out->per_channel = false;
  out->scalar = default_val;
  out->values.clear();
  if (!cc.HasOption(name)) return lmflow::Status::Ok();

  auto fail_opt = [&](const char* detail) {
    const std::string msg = std::string("OclToTensor option ") + name + detail;
    return cc.Fail(msg.c_str());
  };

  const char* json = cc.OptionsJson();
  if (!json) return cc.Fail("OclToTensor failed to inspect options JSON");
  StrictJsonOptionReader reader(json);
  if (reader.Extract(name, out) != StrictJsonOptionReader::Result::kOk) {
    return fail_opt(" must be a finite number or non-empty numeric array");
  }
  if (out->per_channel) {
    if (out->values.size() > 4) {
      return fail_opt(" supports at most 4 channels");
    }
    for (double v : out->values) {
      if (!std::isfinite(v) || !std::isfinite(static_cast<float>(v))) {
        return fail_opt(" values must be finite f32");
      }
      if (require_positive && (v <= 0.0 || !std::isfinite(static_cast<float>(1.0 / v)))) {
        return fail_opt(" values must be > 0");
      }
    }
  } else {
    if (!std::isfinite(out->scalar) || !std::isfinite(static_cast<float>(out->scalar))) {
      return fail_opt(" must be finite f32");
    }
    if (require_positive &&
        (out->scalar <= 0.0 || !std::isfinite(static_cast<float>(1.0 / out->scalar)))) {
      return fail_opt(" must be > 0");
    }
  }
  return lmflow::Status::Ok();
}

class OclToTensorKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSet<lmflow::ocl::Image>(0);
    c.OutputSet<lmflow::ocl::Image>(0);
  }

  lmflow::Status Initialize(lmflow::Context& cc) override {
    layout_ = TensorLayout::kNchw;
    scale_ = 1.0f;
    swap_rb_ = false;

    if (cc.HasOption("layout")) {
      const char* raw = nullptr;
      if (cc.RequireOption("layout", &raw) != LMFLOW_OK || raw == nullptr) {
        return cc.Fail("OclToTensor option layout must be a string");
      }
      std::string lowered(raw);
      for (char& ch : lowered) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
      }
      if (lowered == "nchw") {
        layout_ = TensorLayout::kNchw;
      } else if (lowered == "chw") {
        layout_ = TensorLayout::kChw;
      } else if (lowered == "nhwc") {
        layout_ = TensorLayout::kNhwc;
      } else if (lowered == "hwc") {
        layout_ = TensorLayout::kHwc;
      } else {
        return cc.Fail("OclToTensor layout must be one of nchw, chw, nhwc, hwc");
      }
    }

    if (cc.HasOption("scale")) {
      double raw_scale = 1.0;
      if (cc.RequireOption("scale", &raw_scale) != LMFLOW_OK) {
        return cc.Fail("OclToTensor option scale must be a number");
      }
      if (!std::isfinite(raw_scale) || !std::isfinite(static_cast<float>(raw_scale))) {
        return cc.Fail("OclToTensor option scale must be finite f32");
      }
      scale_ = static_cast<float>(raw_scale);
    }

    if (cc.HasOption("swap_rb")) {
      if (cc.RequireOption("swap_rb", &swap_rb_) != LMFLOW_OK) {
        return cc.Fail("OclToTensor option swap_rb must be a boolean");
      }
    }

    lmflow::Status s = ParseChannelOption(cc, "mean", 0.0, false, &mean_);
    if (!s.ok()) return s;
    s = ParseChannelOption(cc, "std", 1.0, true, &std_);
    if (!s.ok()) return s;

    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    lmflow::Packet input = cc.TakeInput(0);
    const lmflow::ocl::Image* image = input.TryGet<lmflow::ocl::Image>();
    if (!image || !image->valid()) {
      return cc.Fail("OclToTensor expects a valid ocl::Image input");
    }

    const int32_t dtype = image->dtype();
    if (dtype != LMFLOW_DTYPE_U8 && dtype != LMFLOW_DTYPE_F32) {
      return cc.Fail("OclToTensor supports LMFLOW_DTYPE_U8 and LMFLOW_DTYPE_F32 inputs only");
    }

    const int ndim = image->ndim();
    if (ndim != 2 && ndim != 3) {
      return cc.Fail("OclToTensor expects a 2D [H,W] or 3D [H,W,C] image");
    }

    const int64_t h64 = image->shape(0);
    const int64_t w64 = image->shape(1);
    const int64_t c64 = (ndim == 3) ? image->shape(2) : 1;
    constexpr int64_t kMaxDim = std::numeric_limits<int32_t>::max();
    if (h64 <= 0 || w64 <= 0 || h64 > kMaxDim || w64 > kMaxDim) {
      return cc.Fail("OclToTensor height and width must be within [1, INT32_MAX]");
    }
    if (c64 < 1 || c64 > 4) {
      return cc.Fail("OclToTensor channel count must be within [1, 4]");
    }
    if (swap_rb_ && c64 < 3) {
      return cc.Fail("OclToTensor swap_rb requires at least 3 channels");
    }
    if (mean_.per_channel && mean_.values.size() != 1 &&
        mean_.values.size() != static_cast<size_t>(c64)) {
      return cc.Fail("OclToTensor mean array length must be 1 or match input channel count");
    }
    if (std_.per_channel && std_.values.size() != 1 &&
        std_.values.size() != static_cast<size_t>(c64)) {
      return cc.Fail("OclToTensor std array length must be 1 or match input channel count");
    }

    const int32_t height = static_cast<int32_t>(h64);
    const int32_t width = static_cast<int32_t>(w64);
    const int32_t channels = static_cast<int32_t>(c64);
    const int32_t planar =
        (layout_ == TensorLayout::kNchw || layout_ == TensorLayout::kChw) ? 1 : 0;
    const int32_t swap_rb = swap_rb_ ? 1 : 0;
    const float scale = scale_;

    cl_float4 mean_vec{};
    cl_float4 inv_std_vec{};
    for (int c = 0; c < 4; ++c) {
      if (c < channels) {
        mean_vec.s[c] = static_cast<cl_float>(mean_.At(c));
        inv_std_vec.s[c] = static_cast<cl_float>(1.0 / std_.At(c));
      } else {
        mean_vec.s[c] = 0.0f;
        inv_std_vec.s[c] = 1.0f;
      }
    }

    int64_t out_shape[4] = {0, 0, 0, 0};
    lmflow::ocl::DispatchSpec spec;
    spec.dtype = LMFLOW_DTYPE_F32;
    switch (layout_) {
      case TensorLayout::kNchw:
        spec.ndim = 4;
        out_shape[0] = 1;
        out_shape[1] = c64;
        out_shape[2] = h64;
        out_shape[3] = w64;
        break;
      case TensorLayout::kChw:
        spec.ndim = 3;
        out_shape[0] = c64;
        out_shape[1] = h64;
        out_shape[2] = w64;
        break;
      case TensorLayout::kNhwc:
        spec.ndim = 4;
        out_shape[0] = 1;
        out_shape[1] = h64;
        out_shape[2] = w64;
        out_shape[3] = c64;
        break;
      case TensorLayout::kHwc:
        spec.ndim = 3;
        out_shape[0] = h64;
        out_shape[1] = w64;
        out_shape[2] = c64;
        break;
    }
    spec.shape = out_shape;
    spec.work_dim = 2;
    spec.global[0] = static_cast<size_t>(width);
    spec.global[1] = static_cast<size_t>(height);

    const char* entry =
        (dtype == LMFLOW_DTYPE_U8) ? "to_tensor_u8_to_f32" : "to_tensor_f32_to_f32";

    lmflow::ocl::Image output = lmflow::ocl::Enqueue(
        *image, spec, kToTensorSource, entry, [&](cl_kernel kernel) {
          int idx = 2;
          lmflow::ocl::Check(clSetKernelArg(kernel, idx++, sizeof height, &height), "arg height");
          lmflow::ocl::Check(clSetKernelArg(kernel, idx++, sizeof width, &width), "arg width");
          lmflow::ocl::Check(clSetKernelArg(kernel, idx++, sizeof channels, &channels),
                             "arg channels");
          lmflow::ocl::Check(clSetKernelArg(kernel, idx++, sizeof planar, &planar), "arg planar");
          lmflow::ocl::Check(clSetKernelArg(kernel, idx++, sizeof swap_rb, &swap_rb),
                             "arg swap_rb");
          lmflow::ocl::Check(clSetKernelArg(kernel, idx++, sizeof scale, &scale), "arg scale");
          lmflow::ocl::Check(clSetKernelArg(kernel, idx++, sizeof mean_vec, &mean_vec), "arg mean");
          lmflow::ocl::Check(clSetKernelArg(kernel, idx++, sizeof inv_std_vec, &inv_std_vec),
                             "arg inv_std");
        });

    cc.Emit(0, lmflow::Packet::Make<lmflow::ocl::Image>(std::move(output)));
    return lmflow::Status::Ok();
  }

 private:
  TensorLayout layout_ = TensorLayout::kNchw;
  float scale_ = 1.0f;
  bool swap_rb_ = false;
  ChannelParams mean_{};
  ChannelParams std_{};
};

}  // namespace

LMFLOW_REGISTER_KERNEL_AS(OclToTensorKernel, "OclToTensor")
