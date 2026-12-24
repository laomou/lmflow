#include "vision_kernel.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>

namespace lmflow_ios_vision {
namespace {

constexpr int kRoiGridX = 8;
constexpr int kRoiGridY = 6;

inline uint8_t ClampU8(int value) noexcept {
  if (value < 0) return 0;
  if (value > 255) return 255;
  return static_cast<uint8_t>(value);
}

inline uint8_t ApplyContrast(uint8_t luma, double contrast) noexcept {
  if (std::abs(contrast - 1.0) < 1e-6) return luma;
  const double centered = (static_cast<double>(luma) - 128.0) * contrast + 128.0;
  return ClampU8(static_cast<int>(std::lround(centered)));
}

inline void ThermalPalette(uint8_t v, uint8_t* r, uint8_t* g, uint8_t* b) noexcept {
  // Smooth 4-stop ironbow palette: deep navy -> magenta -> amber -> white.
  if (v < 64) {
    *r = static_cast<uint8_t>(v * 2);
    *g = static_cast<uint8_t>(v / 2);
    *b = static_cast<uint8_t>(96 + v * 2);
  } else if (v < 128) {
    const int t = v - 64;
    *r = static_cast<uint8_t>(128 + t * 2);
    *g = static_cast<uint8_t>(32 + t / 2);
    *b = static_cast<uint8_t>(224 - t * 2);
  } else if (v < 192) {
    const int t = v - 128;
    *r = 255;
    *g = static_cast<uint8_t>(64 + t * 3);
    *b = static_cast<uint8_t>(std::max(0, 96 - t * 3 / 2));
  } else {
    const int t = v - 192;
    *r = 255;
    *g = 255;
    *b = static_cast<uint8_t>(std::min(255, t * 4));
  }
}

std::string FormatMetricsJson(const VisionFrameMetrics& m) {
  char buf[384];
  std::snprintf(
      buf, sizeof(buf),
      "{\"width\":%d,\"height\":%d,\"channels\":%d,\"timestamp_us\":%lld,"
      "\"mode\":\"%s\",\"mean_luma\":%.2f,\"edge_ratio\":%.4f,"
      "\"motion_score\":%.4f,\"roi_peak_x\":%d,\"roi_peak_y\":%d}",
      m.width, m.height, m.channels, static_cast<long long>(m.timestamp_us),
      m.mode, m.mean_luma, m.edge_ratio, m.motion_score, m.roi_peak_x,
      m.roi_peak_y);
  return std::string(buf);
}

}  // namespace

const char* VisionModeName(VisionMode mode) noexcept {
  switch (mode) {
    case VisionMode::kEdges:
      return "edges";
    case VisionMode::kMotion:
      return "motion";
    case VisionMode::kThermal:
      return "thermal";
    case VisionMode::kLuma:
      return "luma";
    case VisionMode::kPassthrough:
      return "passthrough";
  }
  return "edges";
}

bool ParseVisionMode(const char* name, VisionMode* out) noexcept {
  if (!name || !out) return false;
  if (std::strcmp(name, "edges") == 0) {
    *out = VisionMode::kEdges;
    return true;
  }
  if (std::strcmp(name, "motion") == 0) {
    *out = VisionMode::kMotion;
    return true;
  }
  if (std::strcmp(name, "thermal") == 0) {
    *out = VisionMode::kThermal;
    return true;
  }
  if (std::strcmp(name, "luma") == 0) {
    *out = VisionMode::kLuma;
    return true;
  }
  if (std::strcmp(name, "passthrough") == 0) {
    *out = VisionMode::kPassthrough;
    return true;
  }
  return false;
}

const char* ColorInputFormatName(ColorInputFormat format) noexcept {
  switch (format) {
    case ColorInputFormat::kBgra:
      return "bgra";
    case ColorInputFormat::kRgba:
      return "rgba";
  }
  return "bgra";
}

bool ParseColorInputFormat(const char* name, ColorInputFormat* out) noexcept {
  if (!name || !out) return false;
  if (std::strcmp(name, "bgra") == 0) {
    *out = ColorInputFormat::kBgra;
    return true;
  }
  if (std::strcmp(name, "rgba") == 0) {
    *out = ColorInputFormat::kRgba;
    return true;
  }
  return false;
}

void RegisterCameraVisionKernel() {
  static std::once_flag once;
  std::call_once(once, []() {
    lmflow::RegisterKernel<CameraVisionKernel>(kCameraVisionKernelName);
  });
}

void CameraVisionKernel::GetContract(lmflow::Contract& c) {
  c.InputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
  c.OutputSetBuiltin(0, LMFLOW_TYPE_STR);
  c.OutputSetBuiltin(1, LMFLOW_TYPE_BUFFER);
}

lmflow::Status CameraVisionKernel::ParseOptions(lmflow::Context& cc,
                                                VisionKernelOptions* out) const {
  VisionKernelOptions parsed{};

  if (cc.HasOption("mode")) {
    const char* mode_str = nullptr;
    if (cc.RequireOption("mode", &mode_str) != LMFLOW_OK ||
        !ParseVisionMode(mode_str, &parsed.mode)) {
      return cc.Fail(
          "CameraVisionKernel: options.mode must be one of "
          "edges|motion|thermal|luma|passthrough");
    }
  }

  if (cc.HasOption("edge_threshold")) {
    int64_t val = 0;
    if (cc.RequireOption("edge_threshold", &val) != LMFLOW_OK || val < 1 || val > 255) {
      return cc.Fail("CameraVisionKernel: options.edge_threshold must be in [1, 255]");
    }
    parsed.edge_threshold = static_cast<int>(val);
  }

  if (cc.HasOption("motion_threshold")) {
    int64_t val = 0;
    if (cc.RequireOption("motion_threshold", &val) != LMFLOW_OK || val < 1 || val > 255) {
      return cc.Fail("CameraVisionKernel: options.motion_threshold must be in [1, 255]");
    }
    parsed.motion_threshold = static_cast<int>(val);
  }

  if (cc.HasOption("overlay_alpha")) {
    int64_t val = 0;
    if (cc.RequireOption("overlay_alpha", &val) != LMFLOW_OK || val < 0 || val > 255) {
      return cc.Fail("CameraVisionKernel: options.overlay_alpha must be in [0, 255]");
    }
    parsed.overlay_alpha = static_cast<int>(val);
  }

  if (cc.HasOption("contrast")) {
    double val = 1.0;
    if (cc.RequireOption("contrast", &val) != LMFLOW_OK || !std::isfinite(val) ||
        val < 0.25 || val > 4.0) {
      return cc.Fail("CameraVisionKernel: options.contrast must be in [0.25, 4.0]");
    }
    parsed.contrast = val;
  }

  if (cc.HasOption("input_format")) {
    const char* fmt_str = nullptr;
    if (cc.RequireOption("input_format", &fmt_str) != LMFLOW_OK ||
        !ParseColorInputFormat(fmt_str, &parsed.input_format)) {
      return cc.Fail("CameraVisionKernel: options.input_format must be bgra or rgba");
    }
  }

  *out = parsed;
  return lmflow::Status::Ok();
}

lmflow::Status CameraVisionKernel::Initialize(lmflow::Context& cc) {
  VisionKernelOptions parsed{};
  lmflow::Status st = ParseOptions(cc, &parsed);
  if (!st.ok()) return st;
  options_ = parsed;
  return lmflow::Status::Ok();
}

lmflow::Status CameraVisionKernel::BeginRun(lmflow::Context& cc) {
  VisionKernelOptions parsed{};
  lmflow::Status st = ParseOptions(cc, &parsed);
  if (!st.ok()) return st;
  options_ = parsed;
  prev_luma_.clear();
  prev_width_ = 0;
  prev_height_ = 0;
  return lmflow::Status::Ok();
}

lmflow::Status CameraVisionKernel::OnOptionsUpdated(lmflow::Context& cc) {
  VisionKernelOptions parsed{};
  lmflow::Status st = ParseOptions(cc, &parsed);
  if (!st.ok()) {
    // Rejecting leaves options_ untouched so LMFlow rolls back atomically.
    return st;
  }
  options_ = parsed;
  return lmflow::Status::Ok();
}

lmflow::Status CameraVisionKernel::Process(lmflow::Context& cc) {
  const lmflow::Packet& input = cc.Input(0);
  LMFlowBuffer buf{};
  if (!input.AsBuffer(&buf)) {
    return cc.Fail("CameraVisionKernel: input must be a BUFFER packet");
  }
  if (buf.device != LMFLOW_DEVICE_CPU || buf.dtype != LMFLOW_DTYPE_U8) {
    return cc.Fail("CameraVisionKernel: input must be CPU U8");
  }
  if (buf.ndim != 2 && buf.ndim != 3) {
    return cc.Fail("CameraVisionKernel: input must be 2D [H,W] or 3D [H,W,C]");
  }
  if (!buf.data) {
    return cc.Fail("CameraVisionKernel: input data pointer is null");
  }

  const int64_t h64 = buf.shape[0];
  const int64_t w64 = buf.shape[1];
  const int64_t c64 = (buf.ndim == 2) ? 1 : buf.shape[2];
  if (h64 <= 0 || w64 <= 0 || h64 > 8192 || w64 > 8192 ||
      (c64 != 1 && c64 != 3 && c64 != 4)) {
    return cc.Fail("CameraVisionKernel: unsupported image dimensions or channel count");
  }

  const int height = static_cast<int>(h64);
  const int width = static_cast<int>(w64);
  const int channels = static_cast<int>(c64);
  const int64_t row_stride = buf.strides[0];
  const int64_t col_stride = buf.strides[1];
  const int64_t ch_stride = (buf.ndim == 2) ? 1 : buf.strides[2];
  if (row_stride <= 0 || col_stride <= 0 || ch_stride <= 0) {
    return cc.Fail("CameraVisionKernel: image strides must be positive");
  }

  // Determine channel ordering for 3/4-channel color frames: packet metadata overrides default.
  ColorInputFormat color_fmt = options_.input_format;
  if (channels >= 3) {
    const char* meta_fmt = nullptr;
    if (lmflow_packet_metadata_str(&input.Raw(), "pixel_format", &meta_fmt) && meta_fmt) {
      ParseColorInputFormat(meta_fmt, &color_fmt);
    }
  }
  const bool is_bgra = (color_fmt == ColorInputFormat::kBgra);

  const size_t pixel_count = static_cast<size_t>(width) * static_cast<size_t>(height);
  luma_scratch_.resize(pixel_count);

  const auto* src_base = static_cast<const uint8_t*>(buf.data);
  uint64_t luma_sum = 0;
  const double contrast = options_.contrast;

  for (int y = 0; y < height; ++y) {
    const uint8_t* row = src_base + static_cast<int64_t>(y) * row_stride;
    uint8_t* luma_row = luma_scratch_.data() + static_cast<size_t>(y) * static_cast<size_t>(width);
    if (channels == 1) {
      for (int x = 0; x < width; ++x) {
        const uint8_t yv = ApplyContrast(row[static_cast<int64_t>(x) * col_stride], contrast);
        luma_row[x] = yv;
        luma_sum += yv;
      }
    } else {
      const int r_idx = is_bgra ? 2 : 0;
      const int g_idx = 1;
      const int b_idx = is_bgra ? 0 : 2;
      for (int x = 0; x < width; ++x) {
        const uint8_t* px = row + static_cast<int64_t>(x) * col_stride;
        const int r = px[r_idx * ch_stride];
        const int g = px[g_idx * ch_stride];
        const int b = px[b_idx * ch_stride];
        const uint8_t raw_luma = static_cast<uint8_t>((77 * r + 150 * g + 29 * b) >> 8);
        const uint8_t yv = ApplyContrast(raw_luma, contrast);
        luma_row[x] = yv;
        luma_sum += yv;
      }
    }
  }

  const bool has_prev =
      (prev_width_ == width && prev_height_ == height && prev_luma_.size() == pixel_count);

  const int64_t out_shape[3] = {h64, w64, 4};
  LMFlowBuffer out_buf{};
  LMFlowPacket raw_out =
      lmflow_packet_new_buffer_uninit(3, out_shape, LMFLOW_DTYPE_U8, cc.InputTimestamp(), &out_buf);
  if (raw_out.type_id == 0 || !out_buf.data) {
    if (raw_out.type_id != 0) lmflow_packet_drop(&raw_out);
    return cc.Fail(lmflow_last_error());
  }
  lmflow::Packet overlay_pkt = lmflow::Packet::Adopt(raw_out);
  auto* dst = static_cast<uint8_t*>(out_buf.data);

  uint64_t edge_hits = 0;
  uint64_t motion_hits = 0;
  uint64_t roi_energy[kRoiGridX * kRoiGridY] = {};

  const int edge_thresh = options_.edge_threshold;
  const int motion_thresh = options_.motion_threshold;
  const int alpha = options_.overlay_alpha;
  const int inv_alpha = 255 - alpha;

  for (int y = 0; y < height; ++y) {
    const int y0 = std::max(0, y - 1);
    const int y2 = std::min(height - 1, y + 1);
    const uint8_t* r0 = luma_scratch_.data() + static_cast<size_t>(y0) * width;
    const uint8_t* r1 = luma_scratch_.data() + static_cast<size_t>(y) * width;
    const uint8_t* r2 = luma_scratch_.data() + static_cast<size_t>(y2) * width;
    const uint8_t* src_row = src_base + static_cast<int64_t>(y) * row_stride;
    const uint8_t* prev_row =
        has_prev ? (prev_luma_.data() + static_cast<size_t>(y) * width) : nullptr;
    uint8_t* out_row = dst + static_cast<size_t>(y) * static_cast<size_t>(width) * 4u;
    const int cell_y = std::min(kRoiGridY - 1, (y * kRoiGridY) / height);

    for (int x = 0; x < width; ++x) {
      const int x0 = std::max(0, x - 1);
      const int x2 = std::min(width - 1, x + 1);

      const int gx = -static_cast<int>(r0[x0]) + static_cast<int>(r0[x2]) -
                     2 * static_cast<int>(r1[x0]) + 2 * static_cast<int>(r1[x2]) -
                     static_cast<int>(r2[x0]) + static_cast<int>(r2[x2]);
      const int gy = -static_cast<int>(r0[x0]) - 2 * static_cast<int>(r0[x]) -
                     static_cast<int>(r0[x2]) + static_cast<int>(r2[x0]) +
                     2 * static_cast<int>(r2[x]) + static_cast<int>(r2[x2]);
      const int mag = std::min(255, (std::abs(gx) + std::abs(gy)) >> 2);
      const bool is_edge = mag >= edge_thresh;
      if (is_edge) ++edge_hits;

      int diff = 0;
      bool is_motion = false;
      if (prev_row) {
        diff = std::abs(static_cast<int>(r1[x]) - static_cast<int>(prev_row[x]));
        is_motion = diff >= motion_thresh;
        if (is_motion) ++motion_hits;
      }

      const int cell_x = std::min(kRoiGridX - 1, (x * kRoiGridX) / width);
      roi_energy[cell_y * kRoiGridX + cell_x] += static_cast<uint64_t>(mag + diff);

      uint8_t base_r = r1[x];
      uint8_t base_g = r1[x];
      uint8_t base_b = r1[x];
      if (channels >= 3) {
        const uint8_t* px = src_row + static_cast<int64_t>(x) * col_stride;
        base_r = ApplyContrast(px[(is_bgra ? 2 : 0) * ch_stride], contrast);
        base_g = ApplyContrast(px[1 * ch_stride], contrast);
        base_b = ApplyContrast(px[(is_bgra ? 0 : 2) * ch_stride], contrast);
      }

      uint8_t out_r = base_r;
      uint8_t out_g = base_g;
      uint8_t out_b = base_b;

      switch (options_.mode) {
        case VisionMode::kPassthrough:
          break;
        case VisionMode::kLuma:
          out_r = r1[x];
          out_g = r1[x];
          out_b = r1[x];
          break;
        case VisionMode::kThermal:
          ThermalPalette(r1[x], &out_r, &out_g, &out_b);
          break;
        case VisionMode::kEdges:
          if (is_edge) {
            // Cyan-green Sobel edge accent blended over the camera luminance/color base.
            out_r = static_cast<uint8_t>((base_r * inv_alpha + 24 * alpha) / 255);
            out_g = static_cast<uint8_t>((base_g * inv_alpha + 240 * alpha) / 255);
            out_b = static_cast<uint8_t>((base_b * inv_alpha + 210 * alpha) / 255);
          }
          break;
        case VisionMode::kMotion:
          if (is_motion) {
            // Coral-amber motion accent blended over the camera base.
            out_r = static_cast<uint8_t>((base_r * inv_alpha + 255 * alpha) / 255);
            out_g = static_cast<uint8_t>((base_g * inv_alpha + 96 * alpha) / 255);
            out_b = static_cast<uint8_t>((base_b * inv_alpha + 32 * alpha) / 255);
          }
          break;
      }

      uint8_t* dst_px = out_row + static_cast<size_t>(x) * 4u;
      dst_px[0] = out_r;
      dst_px[1] = out_g;
      dst_px[2] = out_b;
      dst_px[3] = 255;
    }
  }

  prev_luma_.swap(luma_scratch_);
  prev_width_ = width;
  prev_height_ = height;

  int peak_x = 0;
  int peak_y = 0;
  uint64_t peak_energy = 0;
  for (int cy = 0; cy < kRoiGridY; ++cy) {
    for (int cx = 0; cx < kRoiGridX; ++cx) {
      const uint64_t e = roi_energy[cy * kRoiGridX + cx];
      if (e > peak_energy) {
        peak_energy = e;
        peak_x = cx;
        peak_y = cy;
      }
    }
  }

  VisionFrameMetrics metrics{};
  metrics.width = width;
  metrics.height = height;
  metrics.channels = channels;
  metrics.timestamp_us = cc.InputTimestamp();
  metrics.mean_luma = static_cast<double>(luma_sum) / static_cast<double>(pixel_count);
  metrics.edge_ratio = static_cast<double>(edge_hits) / static_cast<double>(pixel_count);
  metrics.motion_score =
      has_prev ? (static_cast<double>(motion_hits) / static_cast<double>(pixel_count)) : 0.0;
  metrics.roi_peak_x = peak_x;
  metrics.roi_peak_y = peak_y;
  metrics.mode = VisionModeName(options_.mode);

  const std::string json = FormatMetricsJson(metrics);
  cc.Emit(0, lmflow::Packet::FromStr(json.c_str()).At(cc.InputTimestamp()));
  cc.Emit(1, std::move(overlay_pkt));
  cc.CounterAdd("vision_frames_processed");
  return lmflow::Status::Ok();
}

lmflow::Status CameraVisionKernel::EndRun(lmflow::Context& /*cc*/) {
  prev_luma_.clear();
  luma_scratch_.clear();
  prev_width_ = 0;
  prev_height_ = 0;
  return lmflow::Status::Ok();
}

}  // namespace lmflow_ios_vision
