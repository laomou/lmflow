#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <lmflow/flow.hpp>

#include "image_kernel.hpp"

namespace lmflow_image {

namespace matting_detail {

inline size_t DtypeSize(int32_t dtype) {
  switch (dtype) {
    case LMFLOW_DTYPE_U8:
      return sizeof(uint8_t);
    case LMFLOW_DTYPE_F32:
      return sizeof(float);
    default:
      return 0;
  }
}

inline lmflow::Status ValidateImageBuffer(lmflow::Context& context, const LMFlowBuffer& buffer,
                                          bool allow_ndim_2, bool allow_f32,
                                          int64_t min_channels, int64_t max_channels,
                                          const char* label) {
  LMFLOW_RET_CHECK_MSG(context, buffer.data != nullptr,
                       (std::string(label) + " buffer data is null").c_str());
  LMFLOW_RET_CHECK_MSG(context, buffer.device == LMFLOW_DEVICE_CPU,
                       (std::string(label) + " buffer device must be CPU").c_str());
  const bool valid_ndim = (buffer.ndim == 3) || (allow_ndim_2 && buffer.ndim == 2);
  LMFLOW_RET_CHECK_MSG(context, valid_ndim,
                       (std::string(label) + " buffer has unsupported ndim").c_str());
  const bool valid_dtype =
      (buffer.dtype == LMFLOW_DTYPE_U8) || (allow_f32 && buffer.dtype == LMFLOW_DTYPE_F32);
  LMFLOW_RET_CHECK_MSG(context, valid_dtype,
                       (std::string(label) + " buffer has unsupported dtype").c_str());

  const size_t elem_size = DtypeSize(buffer.dtype);
  LMFLOW_RET_CHECK_MSG(context, elem_size > 0,
                       (std::string(label) + " buffer has unsupported element size").c_str());

  uint64_t max_offset = 0;
  const uint64_t max_valid_offset =
      static_cast<uint64_t>(std::numeric_limits<std::ptrdiff_t>::max()) - elem_size;
  for (int i = 0; i < buffer.ndim; ++i) {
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

  if (buffer.ndim == 3) {
    LMFLOW_RET_CHECK_MSG(
        context, buffer.shape[2] >= min_channels && buffer.shape[2] <= max_channels,
        (std::string(label) + " buffer channel count is out of supported range").c_str());
  }
  return lmflow::Status::Ok();
}

inline uint8_t ReadU8(const LMFlowBuffer& buffer, int64_t y, int64_t x, int64_t c = 0) {
  const auto* base = static_cast<const uint8_t*>(buffer.data);
  const int64_t offset =
      y * buffer.strides[0] + x * buffer.strides[1] + (buffer.ndim == 3 ? c * buffer.strides[2] : 0);
  return base[offset];
}

inline float ReadF32(const LMFlowBuffer& buffer, int64_t y, int64_t x, int64_t c = 0) {
  const auto* base = static_cast<const uint8_t*>(buffer.data);
  const int64_t offset =
      y * buffer.strides[0] + x * buffer.strides[1] + (buffer.ndim == 3 ? c * buffer.strides[2] : 0);
  float value = 0.0f;
  std::memcpy(&value, base + offset, sizeof(float));
  return value;
}

inline uint8_t DoubleToU8(double value) {
  const double clamped = std::clamp(value, 0.0, 255.0);
  return static_cast<uint8_t>(std::round(clamped));
}

inline uint8_t UnitDoubleToU8(double value) {
  const double clamped = std::clamp(value, 0.0, 1.0);
  return static_cast<uint8_t>(std::round(clamped * 255.0));
}

inline lmflow::Status ParseStrictFiniteNumber(lmflow::Context& context, const char* name,
                                              double default_value, double* out) {
  *out = default_value;
  if (!context.HasOption(name)) return lmflow::Status::Ok();
  const char* options_json = context.OptionsJson();
  LMFLOW_RET_CHECK_MSG(context, options_json != nullptr, "failed to inspect options JSON");
  OptionsJsonNumericParser parser(options_json);
  NormalizationValues parsed;
  const auto res = parser.ExtractNormalization(name, &parsed);
  LMFLOW_RET_CHECK_MSG(context,
                       res == OptionsJsonNumericParser::ParseResult::kOk && !parsed.per_channel &&
                           std::isfinite(parsed.scalar),
                       (std::string(name) + " must be a finite number").c_str());
  *out = parsed.scalar;
  return lmflow::Status::Ok();
}

inline lmflow::Status ParseOptionalRgbColor(lmflow::Context& context, const char* name,
                                            bool* present, std::array<uint8_t, 3>* rgb) {
  *present = false;
  *rgb = {0, 0, 0};
  if (!context.HasOption(name)) return lmflow::Status::Ok();
  const char* options_json = context.OptionsJson();
  LMFLOW_RET_CHECK_MSG(context, options_json != nullptr, "failed to inspect options JSON");
  OptionsJsonNumericParser parser(options_json);
  NormalizationValues parsed;
  const auto res = parser.ExtractNormalization(name, &parsed);
  LMFLOW_RET_CHECK_MSG(context,
                       res == OptionsJsonNumericParser::ParseResult::kOk && parsed.per_channel &&
                           parsed.channel.size() == 3,
                       (std::string(name) + " must be a 3-element integer array [R, G, B]")
                           .c_str());
  for (size_t i = 0; i < 3; ++i) {
    const double v = parsed.channel[i];
    LMFLOW_RET_CHECK_MSG(
        context, std::isfinite(v) && std::floor(v) == v && v >= 0.0 && v <= 255.0,
        (std::string(name) + " channels must be integers in [0, 255]").c_str());
    (*rgb)[i] = static_cast<uint8_t>(v);
  }
  *present = true;
  return lmflow::Status::Ok();
}

// Drift-free O(H*W) separable box mean with edge-clamp padding in double precision.
// Uses horizontal 1D prefix sums and cache-tiled vertical prefix sums so radius >= H or W
// remains exact without cumulative floating-point drift.
inline void BoxMean(const std::vector<double>& src, int64_t height, int64_t width, int64_t radius,
                    std::vector<double>* tmp, std::vector<double>* dst) {
  const size_t n = static_cast<size_t>(height * width);
  tmp->resize(n);
  dst->resize(n);
  if (radius <= 0) {
    *dst = src;
    return;
  }

  const double inv_win = 1.0 / static_cast<double>(2 * radius + 1);

  // Horizontal pass.
  std::vector<double> row_prefix(static_cast<size_t>(width) + 1, 0.0);
  for (int64_t y = 0; y < height; ++y) {
    const double* row = src.data() + y * width;
    double* out_row = tmp->data() + y * width;
    row_prefix[0] = 0.0;
    for (int64_t x = 0; x < width; ++x) {
      row_prefix[static_cast<size_t>(x + 1)] = row_prefix[static_cast<size_t>(x)] + row[x];
    }
    const double first_val = row[0];
    const double last_val = row[width - 1];
    for (int64_t x = 0; x < width; ++x) {
      const int64_t left = x - radius;
      const int64_t right = x + radius;
      const int64_t cl = std::max<int64_t>(0, left);
      const int64_t cr = std::min<int64_t>(width - 1, right);
      double sum = row_prefix[static_cast<size_t>(cr + 1)] - row_prefix[static_cast<size_t>(cl)];
      if (left < 0) sum += static_cast<double>(-left) * first_val;
      if (right >= width) sum += static_cast<double>(right - (width - 1)) * last_val;
      out_row[x] = sum * inv_win;
    }
  }

  // Vertical pass in L1-friendly column tiles of 64.
  constexpr int64_t kTileWidth = 64;
  std::vector<double> col_prefix(static_cast<size_t>(height + 1) * static_cast<size_t>(kTileWidth),
                                 0.0);
  for (int64_t x0 = 0; x0 < width; x0 += kTileWidth) {
    const int64_t tw = std::min<int64_t>(kTileWidth, width - x0);
    std::fill_n(col_prefix.data(), static_cast<size_t>(tw), 0.0);
    for (int64_t y = 0; y < height; ++y) {
      const double* prev = col_prefix.data() + static_cast<size_t>(y) * static_cast<size_t>(tw);
      double* curr = col_prefix.data() + static_cast<size_t>(y + 1) * static_cast<size_t>(tw);
      const double* src_row = tmp->data() + y * width + x0;
      for (int64_t tx = 0; tx < tw; ++tx) {
        curr[tx] = prev[tx] + src_row[tx];
      }
    }
    const double* top_row = tmp->data() + x0;
    const double* bot_row = tmp->data() + (height - 1) * width + x0;
    for (int64_t y = 0; y < height; ++y) {
      const int64_t top = y - radius;
      const int64_t bot = y + radius;
      const int64_t ct = std::max<int64_t>(0, top);
      const int64_t cb = std::min<int64_t>(height - 1, bot);
      const double w_top = top < 0 ? static_cast<double>(-top) : 0.0;
      const double w_bot = bot >= height ? static_cast<double>(bot - (height - 1)) : 0.0;
      const double* p_hi =
          col_prefix.data() + static_cast<size_t>(cb + 1) * static_cast<size_t>(tw);
      const double* p_lo = col_prefix.data() + static_cast<size_t>(ct) * static_cast<size_t>(tw);
      double* out_row = dst->data() + y * width + x0;
      for (int64_t tx = 0; tx < tw; ++tx) {
        const double sum = (p_hi[tx] - p_lo[tx]) + w_top * top_row[tx] + w_bot * bot_row[tx];
        out_row[tx] = sum * inv_win;
      }
    }
  }
}

inline void BilinearResizePlane(const std::vector<double>& src, int64_t src_h, int64_t src_w,
                                int64_t dst_h, int64_t dst_w, std::vector<double>* dst) {
  dst->resize(static_cast<size_t>(dst_h * dst_w));
  if (src_h == dst_h && src_w == dst_w) {
    *dst = src;
    return;
  }
  std::vector<BilinearAxisSample> x_samples(static_cast<size_t>(dst_w));
  for (int64_t x = 0; x < dst_w; ++x) {
    x_samples[static_cast<size_t>(x)] = ComputeBilinearAxis(x, dst_w, src_w);
  }
  for (int64_t y = 0; y < dst_h; ++y) {
    const BilinearAxisSample ys = ComputeBilinearAxis(y, dst_h, src_h);
    const double* row0 = src.data() + ys.i0 * src_w;
    const double* row1 = src.data() + ys.i1 * src_w;
    double* out_row = dst->data() + y * dst_w;
    const double wy0 = 1.0 - ys.weight;
    const double wy1 = ys.weight;
    for (int64_t x = 0; x < dst_w; ++x) {
      const BilinearAxisSample& xs = x_samples[static_cast<size_t>(x)];
      const double top = (1.0 - xs.weight) * row0[xs.i0] + xs.weight * row0[xs.i1];
      const double bot = (1.0 - xs.weight) * row1[xs.i0] + xs.weight * row1[xs.i1];
      out_row[x] = wy0 * top + wy1 * bot;
    }
  }
}

inline lmflow::Status ReadMaskNormalized(lmflow::Context& context, const LMFlowBuffer& mask,
                                         std::vector<double>* out) {
  const int64_t h = mask.shape[0];
  const int64_t w = mask.shape[1];
  size_t elements = 0;
  const int64_t shape2[2] = {h, w};
  LMFLOW_RET_CHECK_MSG(context, CheckedShapeElements(shape2, 2, sizeof(double), &elements),
                       "mask dimensions are too large");
  out->resize(elements);
  if (mask.dtype == LMFLOW_DTYPE_U8) {
    constexpr double kInv255 = 1.0 / 255.0;
    for (int64_t y = 0; y < h; ++y) {
      double* row = out->data() + y * w;
      for (int64_t x = 0; x < w; ++x) {
        row[x] = static_cast<double>(ReadU8(mask, y, x, 0)) * kInv255;
      }
    }
    return lmflow::Status::Ok();
  }

  for (int64_t y = 0; y < h; ++y) {
    double* row = out->data() + y * w;
    for (int64_t x = 0; x < w; ++x) {
      const float v = ReadF32(mask, y, x, 0);
      LMFLOW_RET_CHECK_MSG(context, std::isfinite(v),
                           "mask F32 buffer contains non-finite value (NaN or Inf)");
      row[x] = std::clamp(static_cast<double>(v), 0.0, 1.0);
    }
  }
  return lmflow::Status::Ok();
}

}  // namespace matting_detail

// Full 3x3 RGB covariance / 1-channel Guided Filter (He, Sun & Tang 2013) with optional
// fast guided filter subsampling (He & Sun 2015).
class GuidedFilterKernel final : public lmflow::Kernel {
 public:
  enum class OutputDtype { kAuto, kU8, kF32 };

  lmflow::Status Initialize(lmflow::Context& context) override {
    radius_ = 4;
    eps_ = 1e-4;
    subsample_ = 1;
    auto_resize_mask_ = true;
    output_dtype_ = OutputDtype::kAuto;

    if (context.HasOption("radius")) {
      int64_t r = 0;
      LMFLOW_RET_CHECK_MSG(context, context.RequireOption("radius", &r) == LMFLOW_OK,
                           "radius must be an integer");
      LMFLOW_RET_CHECK_MSG(context, r >= 0, "radius must be non-negative");
      radius_ = r;
    }

    lmflow::Status eps_status =
        matting_detail::ParseStrictFiniteNumber(context, "eps", 1e-4, &eps_);
    if (!eps_status.ok()) return eps_status;
    LMFLOW_RET_CHECK_MSG(context, eps_ > 0.0, "eps must be finite and positive");

    if (context.HasOption("subsample")) {
      int64_t s = 0;
      LMFLOW_RET_CHECK_MSG(context, context.RequireOption("subsample", &s) == LMFLOW_OK,
                           "subsample must be an integer");
      LMFLOW_RET_CHECK_MSG(context, s >= 1, "subsample must be >= 1");
      subsample_ = s;
    }

    if (context.HasOption("auto_resize_mask")) {
      LMFLOW_RET_CHECK_MSG(
          context, context.RequireOption("auto_resize_mask", &auto_resize_mask_) == LMFLOW_OK,
          "auto_resize_mask must be a boolean");
    }

    if (context.HasOption("output_dtype")) {
      const char* raw = nullptr;
      LMFLOW_RET_CHECK_MSG(context, context.RequireOption("output_dtype", &raw) == LMFLOW_OK,
                           "output_dtype must be a string");
      std::string dtype = raw ? raw : "";
      for (char& ch : dtype) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
      }
      if (dtype == "auto") {
        output_dtype_ = OutputDtype::kAuto;
      } else if (dtype == "u8" || dtype == "uint8") {
        output_dtype_ = OutputDtype::kU8;
      } else if (dtype == "f32" || dtype == "float32") {
        output_dtype_ = OutputDtype::kF32;
      } else {
        return context.Fail("output_dtype must be 'auto', 'u8', or 'f32'");
      }
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status BeginRun(lmflow::Context&) override { return lmflow::Status::Ok(); }

  lmflow::Status Process(lmflow::Context& context) override {
    lmflow::Packet guide_pkt = context.TakeInput(0);
    lmflow::Packet mask_pkt = context.TakeInput(1);

    LMFlowBuffer guide{};
    LMFLOW_RET_CHECK_MSG(context, guide_pkt.AsBuffer(&guide),
                         "GuidedFilter input 0 (guide) must be a Buffer packet");
    LMFlowBuffer mask{};
    LMFLOW_RET_CHECK_MSG(context, mask_pkt.AsBuffer(&mask),
                         "GuidedFilter input 1 (mask) must be a Buffer packet");

    lmflow::Status st = matting_detail::ValidateImageBuffer(
        context, guide, /*allow_ndim_2=*/true, /*allow_f32=*/false, 1, 4, "GuidedFilter guide");
    if (!st.ok()) return st;
    const int64_t guide_channels = guide.ndim == 3 ? guide.shape[2] : 1;
    LMFLOW_RET_CHECK_MSG(
        context, guide_channels == 1 || guide_channels == 3 || guide_channels == 4,
        "GuidedFilter guide must have 1, 3, or 4 channels");

    st = matting_detail::ValidateImageBuffer(
        context, mask, /*allow_ndim_2=*/true, /*allow_f32=*/true, 1, 1, "GuidedFilter mask");
    if (!st.ok()) return st;

    const int64_t height = guide.shape[0];
    const int64_t width = guide.shape[1];
    const int64_t mask_h = mask.shape[0];
    const int64_t mask_w = mask.shape[1];

    LMFLOW_RET_CHECK_MSG(
        context, (mask_h == height && mask_w == width) || auto_resize_mask_,
        "GuidedFilter mask spatial dimensions do not match guide and auto_resize_mask is false");

    size_t n_pixels = 0;
    const int64_t spatial_shape[2] = {height, width};
    LMFLOW_RET_CHECK_MSG(context, CheckedShapeElements(spatial_shape, 2, sizeof(double), &n_pixels),
                         "GuidedFilter image dimensions are too large");

    std::vector<double> mask_raw;
    st = matting_detail::ReadMaskNormalized(context, mask, &mask_raw);
    if (!st.ok()) return st;

    std::vector<double> p_full;
    if (mask_h == height && mask_w == width) {
      p_full = std::move(mask_raw);
    } else {
      matting_detail::BilinearResizePlane(mask_raw, mask_h, mask_w, height, width, &p_full);
    }

    std::vector<double> refined;
    if (radius_ == 0) {
      refined = std::move(p_full);
    } else if (guide_channels == 1) {
      refined = RunGrayscaleGuidedFilter(guide, p_full, height, width);
    } else {
      refined = RunColorGuidedFilter(guide, p_full, height, width);
    }

    const int32_t out_dtype =
        (output_dtype_ == OutputDtype::kU8)
            ? LMFLOW_DTYPE_U8
            : ((output_dtype_ == OutputDtype::kF32) ? LMFLOW_DTYPE_F32 : mask.dtype);
    const int32_t out_ndim = mask.ndim;
    const int64_t out_shape[3] = {height, width, 1};
    size_t out_elements = 0;
    LMFLOW_RET_CHECK_MSG(
        context,
        CheckedShapeElements(out_shape, out_ndim, matting_detail::DtypeSize(out_dtype),
                             &out_elements),
        "GuidedFilter output shape is too large");

    LMFlowBuffer output{};
    lmflow::Packet out_pkt =
        lmflow::Packet::NewBufferUninitialized(out_ndim, out_shape, out_dtype, &output);
    LMFLOW_RET_CHECK_MSG(context, !out_pkt.IsEmpty() && output.data != nullptr,
                         "failed to allocate GuidedFilter output buffer");

    if (out_dtype == LMFLOW_DTYPE_U8) {
      auto* dst = static_cast<uint8_t*>(output.data);
      for (size_t i = 0; i < n_pixels; ++i) {
        dst[i] = matting_detail::UnitDoubleToU8(refined[i]);
      }
    } else {
      auto* dst = static_cast<float*>(output.data);
      for (size_t i = 0; i < n_pixels; ++i) {
        dst[i] = static_cast<float>(std::clamp(refined[i], 0.0, 1.0));
      }
    }

    st = ForwardMetadata(context, guide_pkt, &out_pkt);
    if (!st.ok()) return st;
    st = ForwardMetadata(context, mask_pkt, &out_pkt);
    if (!st.ok()) return st;

    context.CounterAdd("guided_filter.images_processed", 1);
    context.Emit(0, std::move(out_pkt));
    return lmflow::Status::Ok();
  }

  lmflow::Status EndRun(lmflow::Context&) override { return lmflow::Status::Ok(); }
  lmflow::Status Shutdown(lmflow::Context&) override { return lmflow::Status::Ok(); }

  static void GetContract(lmflow::Contract& contract) {
    contract.InputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
    contract.InputSetBuiltin(1, LMFLOW_TYPE_BUFFER);
    contract.OutputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
  }

 private:
  std::vector<double> RunGrayscaleGuidedFilter(const LMFlowBuffer& guide,
                                               const std::vector<double>& p_full, int64_t height,
                                               int64_t width) const {
    const size_t n_full = static_cast<size_t>(height * width);
    constexpr double kInv255 = 1.0 / 255.0;
    std::vector<double> i_full(n_full);
    for (int64_t y = 0; y < height; ++y) {
      double* row = i_full.data() + y * width;
      for (int64_t x = 0; x < width; ++x) {
        row[x] = static_cast<double>(matting_detail::ReadU8(guide, y, x, 0)) * kInv255;
      }
    }

    const bool use_sub = subsample_ > 1 && height >= 2 * subsample_ && width >= 2 * subsample_;
    const int64_t work_h = use_sub ? std::max<int64_t>(1, height / subsample_) : height;
    const int64_t work_w = use_sub ? std::max<int64_t>(1, width / subsample_) : width;
    const int64_t work_r = use_sub ? std::max<int64_t>(1, radius_ / subsample_) : radius_;
    const size_t n_work = static_cast<size_t>(work_h * work_w);

    std::vector<double> i_work;
    std::vector<double> p_work;
    if (use_sub) {
      matting_detail::BilinearResizePlane(i_full, height, width, work_h, work_w, &i_work);
      matting_detail::BilinearResizePlane(p_full, height, width, work_h, work_w, &p_work);
    }
    const std::vector<double>& iw = use_sub ? i_work : i_full;
    const std::vector<double>& pw = use_sub ? p_work : p_full;

    std::vector<double> tmp, prod(n_work);
    std::vector<double> mean_i, mean_p, mean_ii, mean_ip;
    matting_detail::BoxMean(iw, work_h, work_w, work_r, &tmp, &mean_i);
    matting_detail::BoxMean(pw, work_h, work_w, work_r, &tmp, &mean_p);
    for (size_t k = 0; k < n_work; ++k) prod[k] = iw[k] * iw[k];
    matting_detail::BoxMean(prod, work_h, work_w, work_r, &tmp, &mean_ii);
    for (size_t k = 0; k < n_work; ++k) prod[k] = iw[k] * pw[k];
    matting_detail::BoxMean(prod, work_h, work_w, work_r, &tmp, &mean_ip);

    std::vector<double> a(n_work), b(n_work);
    for (size_t k = 0; k < n_work; ++k) {
      const double var_i = std::max(0.0, mean_ii[k] - mean_i[k] * mean_i[k]);
      const double cov_ip = mean_ip[k] - mean_i[k] * mean_p[k];
      a[k] = cov_ip / (var_i + eps_);
      b[k] = mean_p[k] - a[k] * mean_i[k];
    }

    std::vector<double> mean_a_work, mean_b_work;
    matting_detail::BoxMean(a, work_h, work_w, work_r, &tmp, &mean_a_work);
    matting_detail::BoxMean(b, work_h, work_w, work_r, &tmp, &mean_b_work);

    std::vector<double> mean_a_full, mean_b_full;
    if (use_sub) {
      matting_detail::BilinearResizePlane(mean_a_work, work_h, work_w, height, width, &mean_a_full);
      matting_detail::BilinearResizePlane(mean_b_work, work_h, work_w, height, width, &mean_b_full);
    }
    const std::vector<double>& ma = use_sub ? mean_a_full : mean_a_work;
    const std::vector<double>& mb = use_sub ? mean_b_full : mean_b_work;

    std::vector<double> q(n_full);
    for (size_t k = 0; k < n_full; ++k) {
      q[k] = std::clamp(ma[k] * i_full[k] + mb[k], 0.0, 1.0);
    }
    return q;
  }

  std::vector<double> RunColorGuidedFilter(const LMFlowBuffer& guide,
                                           const std::vector<double>& p_full, int64_t height,
                                           int64_t width) const {
    const size_t n_full = static_cast<size_t>(height * width);
    constexpr double kInv255 = 1.0 / 255.0;
    std::vector<double> ir_full(n_full), ig_full(n_full), ib_full(n_full);
    for (int64_t y = 0; y < height; ++y) {
      const size_t row_off = static_cast<size_t>(y * width);
      for (int64_t x = 0; x < width; ++x) {
        const size_t idx = row_off + static_cast<size_t>(x);
        ir_full[idx] = static_cast<double>(matting_detail::ReadU8(guide, y, x, 0)) * kInv255;
        ig_full[idx] = static_cast<double>(matting_detail::ReadU8(guide, y, x, 1)) * kInv255;
        ib_full[idx] = static_cast<double>(matting_detail::ReadU8(guide, y, x, 2)) * kInv255;
      }
    }

    const bool use_sub = subsample_ > 1 && height >= 2 * subsample_ && width >= 2 * subsample_;
    const int64_t work_h = use_sub ? std::max<int64_t>(1, height / subsample_) : height;
    const int64_t work_w = use_sub ? std::max<int64_t>(1, width / subsample_) : width;
    const int64_t work_r = use_sub ? std::max<int64_t>(1, radius_ / subsample_) : radius_;
    const size_t n_work = static_cast<size_t>(work_h * work_w);

    std::vector<double> ir_sub, ig_sub, ib_sub, p_sub;
    if (use_sub) {
      matting_detail::BilinearResizePlane(ir_full, height, width, work_h, work_w, &ir_sub);
      matting_detail::BilinearResizePlane(ig_full, height, width, work_h, work_w, &ig_sub);
      matting_detail::BilinearResizePlane(ib_full, height, width, work_h, work_w, &ib_sub);
      matting_detail::BilinearResizePlane(p_full, height, width, work_h, work_w, &p_sub);
    }
    const std::vector<double>& ir = use_sub ? ir_sub : ir_full;
    const std::vector<double>& ig = use_sub ? ig_sub : ig_full;
    const std::vector<double>& ib = use_sub ? ib_sub : ib_full;
    const std::vector<double>& pw = use_sub ? p_sub : p_full;

    std::vector<double> tmp, prod(n_work);
    std::vector<double> mr, mg, mb, mp;
    matting_detail::BoxMean(ir, work_h, work_w, work_r, &tmp, &mr);
    matting_detail::BoxMean(ig, work_h, work_w, work_r, &tmp, &mg);
    matting_detail::BoxMean(ib, work_h, work_w, work_r, &tmp, &mb);
    matting_detail::BoxMean(pw, work_h, work_w, work_r, &tmp, &mp);

    // Cross-covariances cov(I_c, p) = mean(I_c * p) - mean(I_c) * mean(p)
    std::vector<double> cov_rp, cov_gp, cov_bp;
    for (size_t k = 0; k < n_work; ++k) prod[k] = ir[k] * pw[k];
    matting_detail::BoxMean(prod, work_h, work_w, work_r, &tmp, &cov_rp);
    for (size_t k = 0; k < n_work; ++k) cov_rp[k] -= mr[k] * mp[k];

    for (size_t k = 0; k < n_work; ++k) prod[k] = ig[k] * pw[k];
    matting_detail::BoxMean(prod, work_h, work_w, work_r, &tmp, &cov_gp);
    for (size_t k = 0; k < n_work; ++k) cov_gp[k] -= mg[k] * mp[k];

    for (size_t k = 0; k < n_work; ++k) prod[k] = ib[k] * pw[k];
    matting_detail::BoxMean(prod, work_h, work_w, work_r, &tmp, &cov_bp);
    for (size_t k = 0; k < n_work; ++k) cov_bp[k] -= mb[k] * mp[k];

    // Symmetric 3x3 covariance Sigma + eps * I: (s_rr, s_rg, s_rb, s_gg, s_gb, s_bb)
    std::vector<double> s_rr, s_rg, s_rb, s_gg, s_gb, s_bb;
    for (size_t k = 0; k < n_work; ++k) prod[k] = ir[k] * ir[k];
    matting_detail::BoxMean(prod, work_h, work_w, work_r, &tmp, &s_rr);
    for (size_t k = 0; k < n_work; ++k) s_rr[k] = std::max(0.0, s_rr[k] - mr[k] * mr[k]) + eps_;

    for (size_t k = 0; k < n_work; ++k) prod[k] = ir[k] * ig[k];
    matting_detail::BoxMean(prod, work_h, work_w, work_r, &tmp, &s_rg);
    for (size_t k = 0; k < n_work; ++k) s_rg[k] -= mr[k] * mg[k];

    for (size_t k = 0; k < n_work; ++k) prod[k] = ir[k] * ib[k];
    matting_detail::BoxMean(prod, work_h, work_w, work_r, &tmp, &s_rb);
    for (size_t k = 0; k < n_work; ++k) s_rb[k] -= mr[k] * mb[k];

    for (size_t k = 0; k < n_work; ++k) prod[k] = ig[k] * ig[k];
    matting_detail::BoxMean(prod, work_h, work_w, work_r, &tmp, &s_gg);
    for (size_t k = 0; k < n_work; ++k) s_gg[k] = std::max(0.0, s_gg[k] - mg[k] * mg[k]) + eps_;

    for (size_t k = 0; k < n_work; ++k) prod[k] = ig[k] * ib[k];
    matting_detail::BoxMean(prod, work_h, work_w, work_r, &tmp, &s_gb);
    for (size_t k = 0; k < n_work; ++k) s_gb[k] -= mg[k] * mb[k];

    for (size_t k = 0; k < n_work; ++k) prod[k] = ib[k] * ib[k];
    matting_detail::BoxMean(prod, work_h, work_w, work_r, &tmp, &s_bb);
    for (size_t k = 0; k < n_work; ++k) s_bb[k] = std::max(0.0, s_bb[k] - mb[k] * mb[k]) + eps_;

    // Solve (Sigma + eps * I) * a = cov(I, p) per pixel via exact symmetric 3x3 adjugate.
    std::vector<double> ar(n_work), ag(n_work), ab(n_work), b(n_work);
    for (size_t k = 0; k < n_work; ++k) {
      const double rr = s_rr[k];
      const double rg = s_rg[k];
      const double rb = s_rb[k];
      const double gg = s_gg[k];
      const double gb = s_gb[k];
      const double bb = s_bb[k];

      const double c00 = gg * bb - gb * gb;
      const double c01 = rb * gb - rg * bb;
      const double c02 = rg * gb - rb * gg;
      const double c11 = rr * bb - rb * rb;
      const double c12 = rg * rb - rr * gb;
      const double c22 = rr * gg - rg * rg;
      const double det = rr * c00 + rg * c01 + rb * c02;

      double a0 = 0.0;
      double a1 = 0.0;
      double a2 = 0.0;
      if (std::isfinite(det) && std::fabs(det) > 1e-30) {
        const double inv_det = 1.0 / det;
        a0 = (c00 * cov_rp[k] + c01 * cov_gp[k] + c02 * cov_bp[k]) * inv_det;
        a1 = (c01 * cov_rp[k] + c11 * cov_gp[k] + c12 * cov_bp[k]) * inv_det;
        a2 = (c02 * cov_rp[k] + c12 * cov_gp[k] + c22 * cov_bp[k]) * inv_det;
      }
      ar[k] = a0;
      ag[k] = a1;
      ab[k] = a2;
      b[k] = mp[k] - a0 * mr[k] - a1 * mg[k] - a2 * mb[k];
    }

    // Release covariance planes before smoothing linear coefficients.
    s_rr.clear(); s_rg.clear(); s_rb.clear(); s_gg.clear(); s_gb.clear(); s_bb.clear();
    cov_rp.clear(); cov_gp.clear(); cov_bp.clear();
    mr.clear(); mg.clear(); mb.clear(); mp.clear(); prod.clear();

    std::vector<double> mean_ar, mean_ag, mean_ab, mean_b;
    matting_detail::BoxMean(ar, work_h, work_w, work_r, &tmp, &mean_ar);
    matting_detail::BoxMean(ag, work_h, work_w, work_r, &tmp, &mean_ag);
    matting_detail::BoxMean(ab, work_h, work_w, work_r, &tmp, &mean_ab);
    matting_detail::BoxMean(b, work_h, work_w, work_r, &tmp, &mean_b);

    std::vector<double> up_ar, up_ag, up_ab, up_b;
    if (use_sub) {
      matting_detail::BilinearResizePlane(mean_ar, work_h, work_w, height, width, &up_ar);
      matting_detail::BilinearResizePlane(mean_ag, work_h, work_w, height, width, &up_ag);
      matting_detail::BilinearResizePlane(mean_ab, work_h, work_w, height, width, &up_ab);
      matting_detail::BilinearResizePlane(mean_b, work_h, work_w, height, width, &up_b);
    }
    const std::vector<double>& far = use_sub ? up_ar : mean_ar;
    const std::vector<double>& fag = use_sub ? up_ag : mean_ag;
    const std::vector<double>& fab = use_sub ? up_ab : mean_ab;
    const std::vector<double>& fb = use_sub ? up_b : mean_b;

    std::vector<double> q(n_full);
    for (size_t k = 0; k < n_full; ++k) {
      q[k] = std::clamp(far[k] * ir_full[k] + fag[k] * ig_full[k] + fab[k] * ib_full[k] + fb[k],
                        0.0, 1.0);
    }
    return q;
  }

  int64_t radius_ = 4;
  double eps_ = 1e-4;
  int64_t subsample_ = 1;
  bool auto_resize_mask_ = true;
  OutputDtype output_dtype_ = OutputDtype::kAuto;
};

// Separable 2D Gaussian blur with edge-clamp padding for 2D/3D CPU U8 or F32 buffers.
class GaussianBlurKernel final : public lmflow::Kernel {
 public:
  lmflow::Status Initialize(lmflow::Context& context) override {
    sigma_ = 0.0;
    kernel_radius_ = 0;

    lmflow::Status st = matting_detail::ParseStrictFiniteNumber(context, "sigma", 0.0, &sigma_);
    if (!st.ok()) return st;
    LMFLOW_RET_CHECK_MSG(context, sigma_ >= 0.0, "sigma must be finite and non-negative");

    if (context.HasOption("kernel_radius")) {
      int64_t r = 0;
      LMFLOW_RET_CHECK_MSG(context, context.RequireOption("kernel_radius", &r) == LMFLOW_OK,
                           "kernel_radius must be an integer");
      LMFLOW_RET_CHECK_MSG(context, r >= 0, "kernel_radius must be non-negative");
      kernel_radius_ = r;
    }

    weights_.clear();
    if (sigma_ > 0.0) {
      const int64_t radius =
          kernel_radius_ > 0
              ? kernel_radius_
              : std::max<int64_t>(1, static_cast<int64_t>(std::ceil(3.0 * sigma_)));
      LMFLOW_RET_CHECK_MSG(context, radius <= 4096, "GaussianBlur kernel_radius exceeds 4096");
      effective_radius_ = radius;
      weights_.resize(static_cast<size_t>(2 * radius + 1));
      const double inv_two_sigma2 = 0.5 / (sigma_ * sigma_);
      double sum = 0.0;
      for (int64_t k = -radius; k <= radius; ++k) {
        const double w = std::exp(-static_cast<double>(k * k) * inv_two_sigma2);
        weights_[static_cast<size_t>(k + radius)] = w;
        sum += w;
      }
      const double inv_sum = 1.0 / sum;
      for (double& w : weights_) w *= inv_sum;
    } else {
      effective_radius_ = 0;
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status BeginRun(lmflow::Context&) override { return lmflow::Status::Ok(); }

  lmflow::Status Process(lmflow::Context& context) override {
    lmflow::Packet input = context.TakeInput(0);
    LMFlowBuffer source{};
    LMFLOW_RET_CHECK_MSG(context, input.AsBuffer(&source),
                         "GaussianBlur input must be a Buffer packet");
    lmflow::Status st = matting_detail::ValidateImageBuffer(
        context, source, /*allow_ndim_2=*/true, /*allow_f32=*/true, 1, 64, "GaussianBlur");
    if (!st.ok()) return st;

    const int64_t height = source.shape[0];
    const int64_t width = source.shape[1];
    const int64_t channels = source.ndim == 3 ? source.shape[2] : 1;

    if (sigma_ == 0.0) {
      if (source.dtype == LMFLOW_DTYPE_F32) {
        for (int64_t y = 0; y < height; ++y) {
          for (int64_t x = 0; x < width; ++x) {
            for (int64_t c = 0; c < channels; ++c) {
              LMFLOW_RET_CHECK_MSG(context,
                                   std::isfinite(matting_detail::ReadF32(source, y, x, c)),
                                   "GaussianBlur F32 input contains non-finite value");
            }
          }
        }
      }
      context.CounterAdd("gaussian_blur.images_processed", 1);
      context.Emit(0, std::move(input));
      return lmflow::Status::Ok();
    }

    const int64_t shape3[3] = {height, width, channels};
    size_t elements = 0;
    LMFLOW_RET_CHECK_MSG(context, CheckedShapeElements(shape3, 3, sizeof(double), &elements),
                         "GaussianBlur buffer dimensions are too large");

    LMFlowBuffer output{};
    lmflow::Packet out_pkt = lmflow::Packet::NewBufferUninitialized(
        source.ndim, source.shape, source.dtype, &output);
    LMFLOW_RET_CHECK_MSG(context, !out_pkt.IsEmpty() && output.data != nullptr,
                         "failed to allocate GaussianBlur output buffer");

    std::vector<double> tmp(elements, 0.0);
    const int64_t r = effective_radius_;

    // Horizontal pass with edge-clamp padding.
    if (source.dtype == LMFLOW_DTYPE_U8) {
      for (int64_t y = 0; y < height; ++y) {
        for (int64_t x = 0; x < width; ++x) {
          double* dst = tmp.data() + (y * width + x) * channels;
          for (int64_t k = -r; k <= r; ++k) {
            const int64_t sx = std::clamp<int64_t>(x + k, 0, width - 1);
            const double w = weights_[static_cast<size_t>(k + r)];
            for (int64_t c = 0; c < channels; ++c) {
              dst[c] += w * static_cast<double>(matting_detail::ReadU8(source, y, sx, c));
            }
          }
        }
      }
    } else {
      // Validate finite inputs once in a dense staging pass so we read each element once.
      std::vector<double> src_dense(elements);
      for (int64_t y = 0; y < height; ++y) {
        for (int64_t x = 0; x < width; ++x) {
          double* dst = src_dense.data() + (y * width + x) * channels;
          for (int64_t c = 0; c < channels; ++c) {
            const float v = matting_detail::ReadF32(source, y, x, c);
            LMFLOW_RET_CHECK_MSG(context, std::isfinite(v),
                                 "GaussianBlur F32 input contains non-finite value");
            dst[c] = static_cast<double>(v);
          }
        }
      }
      for (int64_t y = 0; y < height; ++y) {
        const double* row_in = src_dense.data() + y * width * channels;
        for (int64_t x = 0; x < width; ++x) {
          double* dst = tmp.data() + (y * width + x) * channels;
          for (int64_t k = -r; k <= r; ++k) {
            const int64_t sx = std::clamp<int64_t>(x + k, 0, width - 1);
            const double w = weights_[static_cast<size_t>(k + r)];
            const double* s = row_in + sx * channels;
            for (int64_t c = 0; c < channels; ++c) {
              dst[c] += w * s[c];
            }
          }
        }
      }
    }

    // Vertical pass directly into destination buffer.
    if (source.dtype == LMFLOW_DTYPE_U8) {
      auto* dst_u8 = static_cast<uint8_t*>(output.data);
      for (int64_t y = 0; y < height; ++y) {
        for (int64_t x = 0; x < width; ++x) {
          uint8_t* out_px = dst_u8 + (y * width + x) * channels;
          for (int64_t c = 0; c < channels; ++c) {
            double acc = 0.0;
            for (int64_t k = -r; k <= r; ++k) {
              const int64_t sy = std::clamp<int64_t>(y + k, 0, height - 1);
              acc += weights_[static_cast<size_t>(k + r)] *
                     tmp[(sy * width + x) * channels + c];
            }
            out_px[c] = matting_detail::DoubleToU8(acc);
          }
        }
      }
    } else {
      auto* dst_f32 = static_cast<float*>(output.data);
      for (int64_t y = 0; y < height; ++y) {
        for (int64_t x = 0; x < width; ++x) {
          float* out_px = dst_f32 + (y * width + x) * channels;
          for (int64_t c = 0; c < channels; ++c) {
            double acc = 0.0;
            for (int64_t k = -r; k <= r; ++k) {
              const int64_t sy = std::clamp<int64_t>(y + k, 0, height - 1);
              acc += weights_[static_cast<size_t>(k + r)] *
                     tmp[(sy * width + x) * channels + c];
            }
            out_px[c] = static_cast<float>(acc);
          }
        }
      }
    }

    st = ForwardMetadata(context, input, &out_pkt);
    if (!st.ok()) return st;

    context.CounterAdd("gaussian_blur.images_processed", 1);
    context.Emit(0, std::move(out_pkt));
    return lmflow::Status::Ok();
  }

  lmflow::Status EndRun(lmflow::Context&) override { return lmflow::Status::Ok(); }
  lmflow::Status Shutdown(lmflow::Context&) override { return lmflow::Status::Ok(); }

  static void GetContract(lmflow::Contract& contract) {
    contract.InputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
    contract.OutputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
  }

 private:
  double sigma_ = 0.0;
  int64_t kernel_radius_ = 0;
  int64_t effective_radius_ = 0;
  std::vector<double> weights_;
};

// General-purpose alpha composition kernel supporting:
// - 1-input silhouette mode: [alpha] -> RGBA U8 [H, W, 4] (or RGB U8 [H, W, 3] with background_color)
//   painted with fill_color (defaults to solid black [0, 0, 0]).
// - 2-input foreground cutout / solid-background compose mode: [image, alpha] -> RGBA cutout or RGB
//   composite over background_color, preserving existing RGBA transparency when preserve_input_alpha
//   is true.
// - 3-input background-image compose mode: [foreground, alpha, background] -> composites foreground
//   (or fill_color) over a background image (supporting background replacement and portrait bokeh
//   when background comes from GaussianBlur). Fits mismatched background dimensions via
//   background_fit (cover | stretch | contain | none). Emits RGB U8 [H, W, 3] for opaque backgrounds
//   (or when background_color is set / preserve_input_alpha is false), or RGBA U8 [H, W, 4] via
//   Porter-Duff source-over when background is 4-channel RGBA and preserve_input_alpha is true.
class AlphaComposeKernel final : public lmflow::Kernel {
 public:
  enum class BackgroundFit { kCover, kStretch, kContain, kNone };

  lmflow::Status Initialize(lmflow::Context& context) override {
    const size_t num_inputs = context.NumInputs();
    LMFLOW_RET_CHECK_MSG(
        context, num_inputs >= 1 && num_inputs <= 3,
        "AlphaCompose expects 1 input [alpha], 2 inputs [image, alpha], or 3 inputs "
        "[foreground, alpha, background]");

    has_fill_color_ = false;
    fill_color_ = {0, 0, 0};
    has_background_color_ = false;
    background_color_ = {0, 0, 0};
    background_fit_ = BackgroundFit::kCover;
    invert_ = false;
    has_threshold_ = false;
    threshold_ = 0.0;
    preserve_input_alpha_ = true;
    premultiply_ = false;
    auto_resize_mask_ = true;

    lmflow::Status st =
        matting_detail::ParseOptionalRgbColor(context, "fill_color", &has_fill_color_, &fill_color_);
    if (!st.ok()) return st;
    st = matting_detail::ParseOptionalRgbColor(context, "background_color", &has_background_color_,
                                               &background_color_);
    if (!st.ok()) return st;

    if (context.HasOption("background_fit")) {
      const char* raw = nullptr;
      LMFLOW_RET_CHECK_MSG(context, context.RequireOption("background_fit", &raw) == LMFLOW_OK,
                           "background_fit must be a string");
      std::string mode = raw;
      for (char& ch : mode) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
      }
      if (mode == "cover") {
        background_fit_ = BackgroundFit::kCover;
      } else if (mode == "stretch") {
        background_fit_ = BackgroundFit::kStretch;
      } else if (mode == "contain") {
        background_fit_ = BackgroundFit::kContain;
      } else if (mode == "none") {
        background_fit_ = BackgroundFit::kNone;
      } else {
        return context.Fail("background_fit must be 'cover', 'stretch', 'contain', or 'none'");
      }
    }

    if (context.HasOption("invert")) {
      LMFLOW_RET_CHECK_MSG(context, context.RequireOption("invert", &invert_) == LMFLOW_OK,
                           "invert must be a boolean");
    }
    if (context.HasOption("threshold")) {
      st = matting_detail::ParseStrictFiniteNumber(context, "threshold", 0.0, &threshold_);
      if (!st.ok()) return st;
      LMFLOW_RET_CHECK_MSG(context, threshold_ >= 0.0 && threshold_ <= 1.0,
                           "threshold must be in [0.0, 1.0]");
      has_threshold_ = true;
    }
    if (context.HasOption("preserve_input_alpha")) {
      LMFLOW_RET_CHECK_MSG(
          context,
          context.RequireOption("preserve_input_alpha", &preserve_input_alpha_) == LMFLOW_OK,
          "preserve_input_alpha must be a boolean");
    }
    if (context.HasOption("premultiply")) {
      LMFLOW_RET_CHECK_MSG(
          context, context.RequireOption("premultiply", &premultiply_) == LMFLOW_OK,
          "premultiply must be a boolean");
    }
    if (context.HasOption("auto_resize_mask")) {
      LMFLOW_RET_CHECK_MSG(
          context, context.RequireOption("auto_resize_mask", &auto_resize_mask_) == LMFLOW_OK,
          "auto_resize_mask must be a boolean");
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status BeginRun(lmflow::Context&) override { return lmflow::Status::Ok(); }

  lmflow::Status Process(lmflow::Context& context) override {
    const size_t num_inputs = context.NumInputs();
    LMFLOW_RET_CHECK_MSG(
        context, num_inputs >= 1 && num_inputs <= 3,
        "AlphaCompose expects 1 input [alpha], 2 inputs [image, alpha], or 3 inputs "
        "[foreground, alpha, background]");

    const bool has_fg = (num_inputs >= 2);
    const bool has_bg_img = (num_inputs == 3);
    lmflow::Packet image_pkt;
    lmflow::Packet alpha_pkt;
    lmflow::Packet bg_pkt;
    LMFlowBuffer image{};
    LMFlowBuffer alpha{};
    LMFlowBuffer bg{};

    if (has_fg) {
      image_pkt = context.TakeInput(0);
      alpha_pkt = context.TakeInput(1);
      LMFLOW_RET_CHECK_MSG(context, image_pkt.AsBuffer(&image),
                           "AlphaCompose input 0 (image) must be a Buffer packet");
      LMFLOW_RET_CHECK_MSG(context, alpha_pkt.AsBuffer(&alpha),
                           "AlphaCompose input 1 (alpha) must be a Buffer packet");
      lmflow::Status st = matting_detail::ValidateImageBuffer(
          context, image, /*allow_ndim_2=*/false, /*allow_f32=*/false, 1, 4, "AlphaCompose image");
      if (!st.ok()) return st;
      LMFLOW_RET_CHECK_MSG(
          context, image.shape[2] == 1 || image.shape[2] == 3 || image.shape[2] == 4,
          "AlphaCompose image must have 1, 3, or 4 channels");
      if (has_bg_img) {
        bg_pkt = context.TakeInput(2);
        LMFLOW_RET_CHECK_MSG(context, bg_pkt.AsBuffer(&bg),
                             "AlphaCompose input 2 (background) must be a Buffer packet");
        st = matting_detail::ValidateImageBuffer(context, bg, /*allow_ndim_2=*/true,
                                                 /*allow_f32=*/false, 1, 4,
                                                 "AlphaCompose background");
        if (!st.ok()) return st;
        const int64_t bg_c = (bg.ndim == 3) ? bg.shape[2] : 1;
        LMFLOW_RET_CHECK_MSG(context, bg_c == 1 || bg_c == 3 || bg_c == 4,
                             "AlphaCompose background must have 1, 3, or 4 channels");
      }
    } else {
      alpha_pkt = context.TakeInput(0);
      LMFLOW_RET_CHECK_MSG(context, alpha_pkt.AsBuffer(&alpha),
                           "AlphaCompose input 0 (alpha) must be a Buffer packet");
    }

    lmflow::Status st = matting_detail::ValidateImageBuffer(
        context, alpha, /*allow_ndim_2=*/true, /*allow_f32=*/true, 1, 1, "AlphaCompose alpha");
    if (!st.ok()) return st;

    const int64_t height = has_fg ? image.shape[0] : alpha.shape[0];
    const int64_t width = has_fg ? image.shape[1] : alpha.shape[1];
    const int64_t alpha_h = alpha.shape[0];
    const int64_t alpha_w = alpha.shape[1];
    const bool needs_resize = (alpha_h != height || alpha_w != width);
    LMFLOW_RET_CHECK_MSG(
        context, !needs_resize || auto_resize_mask_,
        "AlphaCompose alpha dimensions do not match image and auto_resize_mask is false");

    std::vector<double> resized_alpha;
    if (needs_resize) {
      std::vector<double> raw_alpha;
      st = matting_detail::ReadMaskNormalized(context, alpha, &raw_alpha);
      if (!st.ok()) return st;
      matting_detail::BilinearResizePlane(raw_alpha, alpha_h, alpha_w, height, width,
                                          &resized_alpha);
    }

    // Precompute background sampling axes when compositing over a 3rd background image input.
    bool bg_needs_resize = false;
    bool bg_has_alpha = false;
    bool bg_is_gray = false;
    std::vector<BilinearAxisSample> bg_x_samples;
    std::vector<BilinearAxisSample> bg_y_samples;
    if (has_bg_img) {
      const int64_t bg_h = bg.shape[0];
      const int64_t bg_w = bg.shape[1];
      const int64_t bg_c = (bg.ndim == 3) ? bg.shape[2] : 1;
      bg_has_alpha = (bg_c == 4);
      bg_is_gray = (bg_c == 1);
      bg_needs_resize = (bg_h != height || bg_w != width);
      if (bg_needs_resize) {
        LMFLOW_RET_CHECK_MSG(
            context, background_fit_ != BackgroundFit::kNone,
            "AlphaCompose background dimensions do not match foreground and background_fit is 'none'");
        bg_x_samples.resize(static_cast<size_t>(width));
        bg_y_samples.resize(static_cast<size_t>(height));
        if (background_fit_ == BackgroundFit::kStretch) {
          for (int64_t x = 0; x < width; ++x) {
            bg_x_samples[static_cast<size_t>(x)] = ComputeBilinearAxis(x, width, bg_w);
          }
          for (int64_t y = 0; y < height; ++y) {
            bg_y_samples[static_cast<size_t>(y)] = ComputeBilinearAxis(y, height, bg_h);
          }
        } else if (background_fit_ == BackgroundFit::kCover) {
          const double scale = std::max(static_cast<double>(width) / bg_w,
                                        static_cast<double>(height) / bg_h);
          const double max_x = static_cast<double>(bg_w - 1);
          const double max_y = static_cast<double>(bg_h - 1);
          for (int64_t x = 0; x < width; ++x) {
            const double src = (static_cast<double>(x) + 0.5 - 0.5 * static_cast<double>(width)) /
                                   scale +
                               0.5 * static_cast<double>(bg_w) - 0.5;
            const double clamped = std::clamp(src, 0.0, max_x);
            const int64_t i0 = static_cast<int64_t>(std::floor(clamped));
            const int64_t i1 = std::min(i0 + 1, bg_w - 1);
            bg_x_samples[static_cast<size_t>(x)] = {i0, i1, clamped - static_cast<double>(i0)};
          }
          for (int64_t y = 0; y < height; ++y) {
            const double src = (static_cast<double>(y) + 0.5 - 0.5 * static_cast<double>(height)) /
                                   scale +
                               0.5 * static_cast<double>(bg_h) - 0.5;
            const double clamped = std::clamp(src, 0.0, max_y);
            const int64_t i0 = static_cast<int64_t>(std::floor(clamped));
            const int64_t i1 = std::min(i0 + 1, bg_h - 1);
            bg_y_samples[static_cast<size_t>(y)] = {i0, i1, clamped - static_cast<double>(i0)};
          }
        } else {  // BackgroundFit::kContain
          const LetterboxGeometry geom = ComputeLetterboxGeometry(bg_w, bg_h, width, height);
          for (int64_t x = 0; x < width; ++x) {
            if (x < geom.pad_left || x >= geom.pad_left + geom.scaled_width) {
              bg_x_samples[static_cast<size_t>(x)] = {-1, -1, 0.0};
            } else {
              bg_x_samples[static_cast<size_t>(x)] =
                  ComputeBilinearAxis(x - geom.pad_left, geom.scaled_width, bg_w);
            }
          }
          for (int64_t y = 0; y < height; ++y) {
            if (y < geom.pad_top || y >= geom.pad_top + geom.scaled_height) {
              bg_y_samples[static_cast<size_t>(y)] = {-1, -1, 0.0};
            } else {
              bg_y_samples[static_cast<size_t>(y)] =
                  ComputeBilinearAxis(y - geom.pad_top, geom.scaled_height, bg_h);
            }
          }
        }
      }
    }

    const bool bg_emit_rgba =
        has_bg_img && bg_has_alpha && preserve_input_alpha_ && !has_background_color_;
    const int64_t out_channels =
        has_bg_img ? (bg_emit_rgba ? 4 : 3) : (has_background_color_ ? 3 : 4);
    const int64_t out_shape[3] = {height, width, out_channels};
    size_t out_elements = 0;
    LMFLOW_RET_CHECK_MSG(context, CheckedShapeElements(out_shape, 3, sizeof(uint8_t), &out_elements),
                         "AlphaCompose output shape is too large");

    LMFlowBuffer output{};
    lmflow::Packet out_pkt =
        lmflow::Packet::NewBufferUninitialized(3, out_shape, LMFLOW_DTYPE_U8, &output);
    LMFLOW_RET_CHECK_MSG(context, !out_pkt.IsEmpty() && output.data != nullptr,
                         "failed to allocate AlphaCompose output buffer");

    auto* dst = static_cast<uint8_t*>(output.data);
    constexpr double kInv255 = 1.0 / 255.0;
    const bool use_fill = !has_fg || has_fill_color_;
    const bool img_has_alpha = has_fg && (image.shape[2] == 4);
    const bool img_is_gray = has_fg && (image.shape[2] == 1);

    auto sample_bg_opaque = [&](int64_t y, int64_t x, int64_t ch) -> double {
      if (!bg_needs_resize) {
        return static_cast<double>(matting_detail::ReadU8(bg, y, x, ch));
      }
      const BilinearAxisSample& ys = bg_y_samples[static_cast<size_t>(y)];
      const BilinearAxisSample& xs = bg_x_samples[static_cast<size_t>(x)];
      const double top = (1.0 - xs.weight) * matting_detail::ReadU8(bg, ys.i0, xs.i0, ch) +
                         xs.weight * matting_detail::ReadU8(bg, ys.i0, xs.i1, ch);
      const double bot = (1.0 - xs.weight) * matting_detail::ReadU8(bg, ys.i1, xs.i0, ch) +
                         xs.weight * matting_detail::ReadU8(bg, ys.i1, xs.i1, ch);
      return (1.0 - ys.weight) * top + ys.weight * bot;
    };

    for (int64_t y = 0; y < height; ++y) {
      const bool y_pad = has_bg_img && bg_needs_resize && bg_y_samples[static_cast<size_t>(y)].i0 < 0;
      for (int64_t x = 0; x < width; ++x) {
        double a = 0.0;
        if (needs_resize) {
          a = resized_alpha[static_cast<size_t>(y * width + x)];
        } else if (alpha.dtype == LMFLOW_DTYPE_U8) {
          a = static_cast<double>(matting_detail::ReadU8(alpha, y, x, 0)) * kInv255;
        } else {
          const float raw = matting_detail::ReadF32(alpha, y, x, 0);
          LMFLOW_RET_CHECK_MSG(context, std::isfinite(raw),
                               "AlphaCompose alpha F32 buffer contains non-finite value");
          a = std::clamp(static_cast<double>(raw), 0.0, 1.0);
        }

        if (invert_) a = 1.0 - a;
        if (has_threshold_) a = (a >= threshold_) ? 1.0 : 0.0;
        if (img_has_alpha && preserve_input_alpha_) {
          a *= static_cast<double>(matting_detail::ReadU8(image, y, x, 3)) * kInv255;
        }
        a = std::clamp(a, 0.0, 1.0);

        uint8_t fg_r = fill_color_[0];
        uint8_t fg_g = fill_color_[1];
        uint8_t fg_b = fill_color_[2];
        if (!use_fill) {
          if (img_is_gray) {
            const uint8_t g = matting_detail::ReadU8(image, y, x, 0);
            fg_r = fg_g = fg_b = g;
          } else {
            fg_r = matting_detail::ReadU8(image, y, x, 0);
            fg_g = matting_detail::ReadU8(image, y, x, 1);
            fg_b = matting_detail::ReadU8(image, y, x, 2);
          }
        }

        uint8_t* out_px = dst + (y * width + x) * out_channels;
        if (has_bg_img) {
          const bool is_border =
              y_pad || (bg_needs_resize && bg_x_samples[static_cast<size_t>(x)].i0 < 0);
          double bg_pr = 0.0;
          double bg_pg = 0.0;
          double bg_pb = 0.0;
          double bg_a = 1.0;

          if (is_border) {
            if (has_background_color_) {
              bg_pr = background_color_[0];
              bg_pg = background_color_[1];
              bg_pb = background_color_[2];
              bg_a = 1.0;
            } else if (bg_emit_rgba) {
              bg_pr = bg_pg = bg_pb = 0.0;
              bg_a = 0.0;
            } else {
              bg_pr = bg_pg = bg_pb = 0.0;
              bg_a = 1.0;
            }
          } else if (bg_has_alpha && preserve_input_alpha_) {
            if (!bg_needs_resize) {
              bg_a = static_cast<double>(matting_detail::ReadU8(bg, y, x, 3)) * kInv255;
              bg_pr = static_cast<double>(matting_detail::ReadU8(bg, y, x, 0)) * bg_a;
              bg_pg = static_cast<double>(matting_detail::ReadU8(bg, y, x, 1)) * bg_a;
              bg_pb = static_cast<double>(matting_detail::ReadU8(bg, y, x, 2)) * bg_a;
            } else {
              // Premultiplied bilinear sampling prevents dark fringes around transparent edges.
              const BilinearAxisSample& ys = bg_y_samples[static_cast<size_t>(y)];
              const BilinearAxisSample& xs = bg_x_samples[static_cast<size_t>(x)];
              const double w00 = (1.0 - ys.weight) * (1.0 - xs.weight);
              const double w01 = (1.0 - ys.weight) * xs.weight;
              const double w10 = ys.weight * (1.0 - xs.weight);
              const double w11 = ys.weight * xs.weight;
              const double a00 = static_cast<double>(matting_detail::ReadU8(bg, ys.i0, xs.i0, 3)) * kInv255;
              const double a01 = static_cast<double>(matting_detail::ReadU8(bg, ys.i0, xs.i1, 3)) * kInv255;
              const double a10 = static_cast<double>(matting_detail::ReadU8(bg, ys.i1, xs.i0, 3)) * kInv255;
              const double a11 = static_cast<double>(matting_detail::ReadU8(bg, ys.i1, xs.i1, 3)) * kInv255;
              bg_a = w00 * a00 + w01 * a01 + w10 * a10 + w11 * a11;
              const double pa00 = w00 * a00;
              const double pa01 = w01 * a01;
              const double pa10 = w10 * a10;
              const double pa11 = w11 * a11;
              bg_pr = pa00 * matting_detail::ReadU8(bg, ys.i0, xs.i0, 0) +
                      pa01 * matting_detail::ReadU8(bg, ys.i0, xs.i1, 0) +
                      pa10 * matting_detail::ReadU8(bg, ys.i1, xs.i0, 0) +
                      pa11 * matting_detail::ReadU8(bg, ys.i1, xs.i1, 0);
              bg_pg = pa00 * matting_detail::ReadU8(bg, ys.i0, xs.i0, 1) +
                      pa01 * matting_detail::ReadU8(bg, ys.i0, xs.i1, 1) +
                      pa10 * matting_detail::ReadU8(bg, ys.i1, xs.i0, 1) +
                      pa11 * matting_detail::ReadU8(bg, ys.i1, xs.i1, 1);
              bg_pb = pa00 * matting_detail::ReadU8(bg, ys.i0, xs.i0, 2) +
                      pa01 * matting_detail::ReadU8(bg, ys.i0, xs.i1, 2) +
                      pa10 * matting_detail::ReadU8(bg, ys.i1, xs.i0, 2) +
                      pa11 * matting_detail::ReadU8(bg, ys.i1, xs.i1, 2);
            }
            if (has_background_color_) {
              const double inv_bg_a = 1.0 - bg_a;
              bg_pr += background_color_[0] * inv_bg_a;
              bg_pg += background_color_[1] * inv_bg_a;
              bg_pb += background_color_[2] * inv_bg_a;
              bg_a = 1.0;
            }
          } else {
            if (bg_is_gray) {
              const double g = sample_bg_opaque(y, x, 0);
              bg_pr = bg_pg = bg_pb = g;
            } else {
              bg_pr = sample_bg_opaque(y, x, 0);
              bg_pg = sample_bg_opaque(y, x, 1);
              bg_pb = sample_bg_opaque(y, x, 2);
            }
            bg_a = 1.0;
          }

          const double inv_a = 1.0 - a;
          if (bg_emit_rgba) {
            const double out_a = std::clamp(a + bg_a * inv_a, 0.0, 1.0);
            const double pr = fg_r * a + bg_pr * inv_a;
            const double pg = fg_g * a + bg_pg * inv_a;
            const double pb = fg_b * a + bg_pb * inv_a;
            if (premultiply_) {
              out_px[0] = matting_detail::DoubleToU8(pr);
              out_px[1] = matting_detail::DoubleToU8(pg);
              out_px[2] = matting_detail::DoubleToU8(pb);
            } else if (out_a > 1e-12) {
              const double inv_out_a = 1.0 / out_a;
              out_px[0] = matting_detail::DoubleToU8(pr * inv_out_a);
              out_px[1] = matting_detail::DoubleToU8(pg * inv_out_a);
              out_px[2] = matting_detail::DoubleToU8(pb * inv_out_a);
            } else {
              out_px[0] = 0;
              out_px[1] = 0;
              out_px[2] = 0;
            }
            out_px[3] = matting_detail::UnitDoubleToU8(out_a);
          } else {
            out_px[0] = matting_detail::DoubleToU8(fg_r * a + bg_pr * inv_a);
            out_px[1] = matting_detail::DoubleToU8(fg_g * a + bg_pg * inv_a);
            out_px[2] = matting_detail::DoubleToU8(fg_b * a + bg_pb * inv_a);
          }
        } else if (has_background_color_) {
          const double inv_a = 1.0 - a;
          out_px[0] = matting_detail::DoubleToU8(fg_r * a + background_color_[0] * inv_a);
          out_px[1] = matting_detail::DoubleToU8(fg_g * a + background_color_[1] * inv_a);
          out_px[2] = matting_detail::DoubleToU8(fg_b * a + background_color_[2] * inv_a);
        } else {
          if (premultiply_) {
            out_px[0] = matting_detail::DoubleToU8(fg_r * a);
            out_px[1] = matting_detail::DoubleToU8(fg_g * a);
            out_px[2] = matting_detail::DoubleToU8(fg_b * a);
          } else {
            out_px[0] = fg_r;
            out_px[1] = fg_g;
            out_px[2] = fg_b;
          }
          out_px[3] = matting_detail::UnitDoubleToU8(a);
        }
      }
    }

    if (has_bg_img) {
      st = ForwardMetadata(context, bg_pkt, &out_pkt);
      if (!st.ok()) return st;
    }
    if (has_fg) {
      st = ForwardMetadata(context, image_pkt, &out_pkt);
      if (!st.ok()) return st;
    }
    st = ForwardMetadata(context, alpha_pkt, &out_pkt);
    if (!st.ok()) return st;

    context.CounterAdd("alpha_compose.images_processed", 1);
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
    if (contract.NumInputs() >= 3) {
      contract.InputSetBuiltin(2, LMFLOW_TYPE_BUFFER);
    }
    contract.OutputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
  }

 private:
  bool has_fill_color_ = false;
  std::array<uint8_t, 3> fill_color_ = {0, 0, 0};
  bool has_background_color_ = false;
  std::array<uint8_t, 3> background_color_ = {0, 0, 0};
  BackgroundFit background_fit_ = BackgroundFit::kCover;
  bool invert_ = false;
  bool has_threshold_ = false;
  double threshold_ = 0.0;
  bool preserve_input_alpha_ = true;
  bool premultiply_ = false;
  bool auto_resize_mask_ = true;
};

}  // namespace lmflow_image
