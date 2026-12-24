#include "vision_kernel.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

namespace lmflow_harmonyos {
namespace {

bool CheckedMulI64(int64_t a, int64_t b, int64_t* out) {
  if (a < 0 || b < 0) return false;
  if (a != 0 && b > std::numeric_limits<int64_t>::max() / a) return false;
  *out = a * b;
  return true;
}

bool CheckedAddI64(int64_t a, int64_t b, int64_t* out) {
  if (a < 0 || b < 0 || a > std::numeric_limits<int64_t>::max() - b) return false;
  *out = a + b;
  return true;
}

inline uint8_t ClampU8(int v) {
  return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

void DrawRectRgba(uint8_t* rgba, int32_t w, int32_t h, int32_t x0, int32_t y0,
                  int32_t x1, int32_t y1, uint8_t r, uint8_t g, uint8_t b,
                  uint8_t a, int32_t thickness) {
  x0 = std::max<int32_t>(0, std::min<int32_t>(x0, w - 1));
  x1 = std::max<int32_t>(0, std::min<int32_t>(x1, w - 1));
  y0 = std::max<int32_t>(0, std::min<int32_t>(y0, h - 1));
  y1 = std::max<int32_t>(0, std::min<int32_t>(y1, h - 1));
  if (x1 <= x0 || y1 <= y0) return;

  auto paint = [&](int32_t x, int32_t y) {
    if (x < 0 || x >= w || y < 0 || y >= h) return;
    uint8_t* dst = rgba + (static_cast<size_t>(y) * static_cast<size_t>(w) +
                           static_cast<size_t>(x)) * 4u;
    dst[0] = r;
    dst[1] = g;
    dst[2] = b;
    dst[3] = a;
  };

  for (int32_t t = 0; t < thickness; ++t) {
    for (int32_t x = x0; x <= x1; ++x) {
      paint(x, y0 + t);
      paint(x, y1 - t);
    }
    for (int32_t y = y0; y <= y1; ++y) {
      paint(x0 + t, y);
      paint(x1 - t, y);
    }
  }
}

}  // namespace

const char* VisionModeName(VisionMode mode) {
  switch (mode) {
    case VisionMode::kEdges:
      return "edges";
    case VisionMode::kMotion:
      return "motion";
    case VisionMode::kLuma:
      return "luma";
    case VisionMode::kPassthrough:
      return "passthrough";
  }
  return "edges";
}

bool ParseVisionMode(const char* name, VisionMode* out_mode) {
  if (!name || !out_mode) return false;
  if (std::strcmp(name, "edges") == 0) {
    *out_mode = VisionMode::kEdges;
    return true;
  }
  if (std::strcmp(name, "motion") == 0) {
    *out_mode = VisionMode::kMotion;
    return true;
  }
  if (std::strcmp(name, "luma") == 0) {
    *out_mode = VisionMode::kLuma;
    return true;
  }
  if (std::strcmp(name, "passthrough") == 0) {
    *out_mode = VisionMode::kPassthrough;
    return true;
  }
  return false;
}

void CameraVisionKernel::GetContract(lmflow::Contract& c) {
  c.InputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
  c.OutputSetBuiltin(0, LMFLOW_TYPE_STR);
  c.OutputSetBuiltin(1, LMFLOW_TYPE_BUFFER);
}

lmflow::Status CameraVisionKernel::ParseConfig(lmflow::Context& cc, Config* out) {
  Config next{};

  if (cc.HasOption("mode")) {
    const char* mode_str = nullptr;
    if (cc.RequireOption("mode", &mode_str) != LMFLOW_OK ||
        !ParseVisionMode(mode_str, &next.mode)) {
      return cc.Fail(
          "CameraVisionKernel: options.mode must be one of "
          "'edges', 'motion', 'luma', 'passthrough'");
    }
  }

  if (cc.HasOption("edge_threshold")) {
    int64_t val = 0;
    if (cc.RequireOption("edge_threshold", &val) != LMFLOW_OK || val < 1 || val > 1020) {
      return cc.Fail("CameraVisionKernel: options.edge_threshold must be an integer in [1, 1020]");
    }
    next.edge_threshold = static_cast<int32_t>(val);
  }

  if (cc.HasOption("motion_threshold")) {
    int64_t val = 0;
    if (cc.RequireOption("motion_threshold", &val) != LMFLOW_OK || val < 1 || val > 255) {
      return cc.Fail("CameraVisionKernel: options.motion_threshold must be an integer in [1, 255]");
    }
    next.motion_threshold = static_cast<int32_t>(val);
  }

  if (cc.HasOption("overlay_alpha")) {
    int64_t val = 0;
    if (cc.RequireOption("overlay_alpha", &val) != LMFLOW_OK || val < 0 || val > 255) {
      return cc.Fail("CameraVisionKernel: options.overlay_alpha must be an integer in [0, 255]");
    }
    next.overlay_alpha = static_cast<int32_t>(val);
  }

  if (cc.HasOption("roi_grid_x")) {
    int64_t val = 0;
    if (cc.RequireOption("roi_grid_x", &val) != LMFLOW_OK || val < 4 || val > 64) {
      return cc.Fail("CameraVisionKernel: options.roi_grid_x must be an integer in [4, 64]");
    }
    next.roi_grid_x = static_cast<int32_t>(val);
  }

  if (cc.HasOption("roi_grid_y")) {
    int64_t val = 0;
    if (cc.RequireOption("roi_grid_y", &val) != LMFLOW_OK || val < 4 || val > 64) {
      return cc.Fail("CameraVisionKernel: options.roi_grid_y must be an integer in [4, 64]");
    }
    next.roi_grid_y = static_cast<int32_t>(val);
  }

  *out = next;
  return lmflow::Status::Ok();
}

lmflow::Status CameraVisionKernel::Initialize(lmflow::Context& cc) {
  return ParseConfig(cc, &cfg_);
}

lmflow::Status CameraVisionKernel::BeginRun(lmflow::Context& cc) {
  lmflow::Status st = ParseConfig(cc, &cfg_);
  if (!st.ok()) return st;
  has_prev_luma_ = false;
  last_w_ = 0;
  last_h_ = 0;
  frame_index_ = 0;
  return lmflow::Status::Ok();
}

lmflow::Status CameraVisionKernel::OnOptionsUpdated(lmflow::Context& cc) {
  Config next{};
  lmflow::Status st = ParseConfig(cc, &next);
  if (!st.ok()) return st;
  cfg_ = next;
  return lmflow::Status::Ok();
}

lmflow::Status CameraVisionKernel::EndRun(lmflow::Context&) {
  has_prev_luma_ = false;
  return lmflow::Status::Ok();
}

lmflow::Status CameraVisionKernel::Process(lmflow::Context& cc) {
  const auto t0 = std::chrono::steady_clock::now();

  const lmflow::Packet input = cc.Input(0);
  LMFlowBuffer buf{};
  if (!input.AsBuffer(&buf)) {
    return cc.Fail("CameraVisionKernel: input must be a BUFFER packet");
  }
  if (buf.device != LMFLOW_DEVICE_CPU || buf.dtype != LMFLOW_DTYPE_U8 || !buf.data) {
    return cc.Fail("CameraVisionKernel: input must be a non-null CPU U8 buffer");
  }
  if (buf.ndim != 2 && buf.ndim != 3) {
    return cc.Fail("CameraVisionKernel: input must be 2D [H, W] or 3D [H, W, C]");
  }

  const int64_t h64 = buf.shape[0];
  const int64_t w64 = buf.shape[1];
  const int64_t c64 = (buf.ndim == 2) ? 1 : buf.shape[2];
  if (h64 < 4 || w64 < 4 || h64 > 8192 || w64 > 8192 ||
      (c64 != 1 && c64 != 3 && c64 != 4)) {
    return cc.Fail(
        "CameraVisionKernel: expected H,W in [4, 8192] and channels in {1, 3, 4}");
  }

  const int64_t row_stride = buf.strides[0];
  const int64_t col_stride = buf.strides[1];
  const int64_t ch_stride = (buf.ndim == 2) ? 1 : buf.strides[2];
  if (row_stride <= 0 || col_stride <= 0 || ch_stride <= 0) {
    return cc.Fail("CameraVisionKernel: strides must be positive");
  }

  int64_t row_ext = 0, col_ext = 0, rc_ext = 0, ch_ext = 0, total_ext = 0;
  if (!CheckedMulI64(h64 - 1, row_stride, &row_ext) ||
      !CheckedMulI64(w64 - 1, col_stride, &col_ext) ||
      !CheckedAddI64(row_ext, col_ext, &rc_ext) ||
      !CheckedMulI64(c64 - 1, ch_stride, &ch_ext) ||
      !CheckedAddI64(rc_ext, ch_ext, &total_ext)) {
    return cc.Fail("CameraVisionKernel: stride layout overflows address calculation");
  }

  const int32_t w = static_cast<int32_t>(w64);
  const int32_t h = static_cast<int32_t>(h64);
  const int32_t c = static_cast<int32_t>(c64);
  const size_t npix = static_cast<size_t>(w) * static_cast<size_t>(h);

  if (w != last_w_ || h != last_h_) {
    curr_luma_.resize(npix);
    prev_luma_.resize(npix);
    has_prev_luma_ = false;
    last_w_ = w;
    last_h_ = h;
  }

  const auto* src = static_cast<const uint8_t*>(buf.data);
  if (c == 1) {
    for (int32_t y = 0; y < h; ++y) {
      const uint8_t* row = src + static_cast<int64_t>(y) * row_stride;
      uint8_t* dst_row = curr_luma_.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
      if (col_stride == 1) {
        std::memcpy(dst_row, row, static_cast<size_t>(w));
      } else {
        for (int32_t x = 0; x < w; ++x) {
          dst_row[x] = row[static_cast<int64_t>(x) * col_stride];
        }
      }
    }
  } else {
    for (int32_t y = 0; y < h; ++y) {
      const uint8_t* row = src + static_cast<int64_t>(y) * row_stride;
      uint8_t* dst_row = curr_luma_.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
      for (int32_t x = 0; x < w; ++x) {
        const uint8_t* px = row + static_cast<int64_t>(x) * col_stride;
        const int r = px[0];
        const int g = px[ch_stride];
        const int b = px[ch_stride * 2];
        dst_row[x] = static_cast<uint8_t>((77 * r + 150 * g + 29 * b) >> 8);
      }
    }
  }

  const int64_t out_shape[3] = {h64, w64, 4};
  LMFlowBuffer out_buf{};
  LMFlowPacket raw_out = lmflow_packet_new_buffer_uninit(
      3, out_shape, LMFLOW_DTYPE_U8, cc.InputTimestamp(), &out_buf);
  if (!raw_out.owner || !out_buf.data) {
    return cc.Fail(lmflow_last_error());
  }
  lmflow::Packet overlay_pkt = lmflow::Packet::Adopt(raw_out);
  auto* overlay = static_cast<uint8_t*>(out_buf.data);

  const int32_t grid_x = cfg_.roi_grid_x;
  const int32_t grid_y = cfg_.roi_grid_y;
  cell_energy_.assign(static_cast<size_t>(grid_x) * static_cast<size_t>(grid_y), 0u);

  const uint8_t alpha = static_cast<uint8_t>(cfg_.overlay_alpha);
  const int32_t edge_thresh = cfg_.edge_threshold;
  const int32_t motion_thresh = cfg_.motion_threshold;

  uint64_t edge_pixels = 0;
  uint64_t motion_accum = 0;
  uint64_t motion_pixels = 0;

  for (int32_t y = 0; y < h; ++y) {
    const int32_t gy = std::min<int32_t>((y * grid_y) / h, grid_y - 1);
    const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(w);
    const bool border = (y == 0 || y == h - 1);

    for (int32_t x = 0; x < w; ++x) {
      const size_t idx = row_off + static_cast<size_t>(x);
      const uint8_t lum = curr_luma_[idx];
      const int diff = has_prev_luma_
                           ? std::abs(static_cast<int>(lum) - static_cast<int>(prev_luma_[idx]))
                           : 0;
      motion_accum += static_cast<uint64_t>(diff);
      if (diff >= motion_thresh) {
        ++motion_pixels;
      }

      int mag = 0;
      if (!border && x > 0 && x < w - 1) {
        const size_t r0 = static_cast<size_t>(y - 1) * static_cast<size_t>(w);
        const size_t r1 = row_off;
        const size_t r2 = static_cast<size_t>(y + 1) * static_cast<size_t>(w);
        const int gx_val = -static_cast<int>(curr_luma_[r0 + x - 1]) +
                           static_cast<int>(curr_luma_[r0 + x + 1]) -
                           2 * static_cast<int>(curr_luma_[r1 + x - 1]) +
                           2 * static_cast<int>(curr_luma_[r1 + x + 1]) -
                           static_cast<int>(curr_luma_[r2 + x - 1]) +
                           static_cast<int>(curr_luma_[r2 + x + 1]);
        const int gy_val = -static_cast<int>(curr_luma_[r0 + x - 1]) -
                           2 * static_cast<int>(curr_luma_[r0 + x]) -
                           static_cast<int>(curr_luma_[r0 + x + 1]) +
                           static_cast<int>(curr_luma_[r2 + x - 1]) +
                           2 * static_cast<int>(curr_luma_[r2 + x]) +
                           static_cast<int>(curr_luma_[r2 + x + 1]);
        mag = std::abs(gx_val) + std::abs(gy_val);
      }

      const bool is_edge = (mag >= edge_thresh);
      if (is_edge) {
        ++edge_pixels;
      }

      const int32_t gx = std::min<int32_t>((x * grid_x) / w, grid_x - 1);
      const size_t cell_idx = static_cast<size_t>(gy) * static_cast<size_t>(grid_x) +
                              static_cast<size_t>(gx);
      if (cfg_.mode == VisionMode::kMotion) {
        if (diff >= motion_thresh) {
          cell_energy_[cell_idx] += static_cast<uint32_t>(diff);
        }
      } else if (is_edge) {
        cell_energy_[cell_idx] += static_cast<uint32_t>(std::min(mag, 1020));
      }

      uint8_t* dst = overlay + idx * 4u;
      switch (cfg_.mode) {
        case VisionMode::kEdges: {
          if (is_edge) {
            const uint8_t boost = ClampU8(mag / 2);
            const bool strong_motion = (diff >= motion_thresh);
            dst[0] = strong_motion ? 255 : 0;
            dst[1] = strong_motion ? ClampU8(180 + boost / 3) : ClampU8(200 + boost / 5);
            dst[2] = strong_motion ? 48 : 255;
            dst[3] = alpha;
          } else {
            dst[0] = 0;
            dst[1] = 0;
            dst[2] = 0;
            dst[3] = 0;
          }
          break;
        }
        case VisionMode::kMotion: {
          if (diff >= motion_thresh) {
            const uint8_t intensity = ClampU8(diff * 3);
            dst[0] = 255;
            dst[1] = ClampU8(255 - intensity / 2);
            dst[2] = 32;
            dst[3] = alpha;
          } else {
            dst[0] = 0;
            dst[1] = 0;
            dst[2] = 0;
            dst[3] = 0;
          }
          break;
        }
        case VisionMode::kLuma: {
          dst[0] = lum;
          dst[1] = lum;
          dst[2] = lum;
          dst[3] = alpha;
          break;
        }
        case VisionMode::kPassthrough: {
          if (c == 1) {
            dst[0] = lum;
            dst[1] = lum;
            dst[2] = lum;
            dst[3] = alpha;
          } else {
            const uint8_t* px = src + static_cast<int64_t>(y) * row_stride +
                                static_cast<int64_t>(x) * col_stride;
            dst[0] = px[0];
            dst[1] = px[ch_stride];
            dst[2] = px[ch_stride * 2];
            dst[3] = alpha;
          }
          break;
        }
      }
    }
  }

  uint32_t max_energy = 0;
  uint64_t total_energy = 0;
  for (uint32_t e : cell_energy_) {
    total_energy += e;
    if (e > max_energy) max_energy = e;
  }

  const double mean_energy = cell_energy_.empty()
                                 ? 0.0
                                 : static_cast<double>(total_energy) /
                                       static_cast<double>(cell_energy_.size());
  const uint32_t roi_thresh =
      std::max<uint32_t>(128u, static_cast<uint32_t>(mean_energy * 1.35));

  bool roi_detected = false;
  int32_t min_gx = grid_x, min_gy = grid_y, max_gx = -1, max_gy = -1;
  if (max_energy >= roi_thresh) {
    for (int32_t gy = 0; gy < grid_y; ++gy) {
      for (int32_t gx = 0; gx < grid_x; ++gx) {
        if (cell_energy_[static_cast<size_t>(gy) * static_cast<size_t>(grid_x) +
                         static_cast<size_t>(gx)] >= roi_thresh) {
          roi_detected = true;
          min_gx = std::min(min_gx, gx);
          min_gy = std::min(min_gy, gy);
          max_gx = std::max(max_gx, gx);
          max_gy = std::max(max_gy, gy);
        }
      }
    }
  }

  double roi_x = 0.0, roi_y = 0.0, roi_w = 0.0, roi_h = 0.0;
  if (roi_detected) {
    roi_x = static_cast<double>(min_gx) / static_cast<double>(grid_x);
    roi_y = static_cast<double>(min_gy) / static_cast<double>(grid_y);
    roi_w = static_cast<double>(max_gx - min_gx + 1) / static_cast<double>(grid_x);
    roi_h = static_cast<double>(max_gy - min_gy + 1) / static_cast<double>(grid_y);
    const int32_t bx0 = static_cast<int32_t>(roi_x * w);
    const int32_t by0 = static_cast<int32_t>(roi_y * h);
    const int32_t bx1 = static_cast<int32_t>((roi_x + roi_w) * w) - 1;
    const int32_t by1 = static_cast<int32_t>((roi_y + roi_h) * h) - 1;
    DrawRectRgba(overlay, w, h, bx0, by0, bx1, by1, 56, 239, 125, 255, 2);
  }

  curr_luma_.swap(prev_luma_);
  has_prev_luma_ = true;
  ++frame_index_;

  const double edge_ratio = npix > 0 ? static_cast<double>(edge_pixels) / static_cast<double>(npix) : 0.0;
  const double motion_score = npix > 0 ? static_cast<double>(motion_accum) / (static_cast<double>(npix) * 255.0) : 0.0;
  const auto proc_us = std::chrono::duration_cast<std::chrono::microseconds>(
                           std::chrono::steady_clock::now() - t0)
                           .count();

  char json_buf[512];
  std::snprintf(
      json_buf, sizeof(json_buf),
      "{\"w\":%d,\"h\":%d,\"ch\":%d,\"frame\":%llu,\"mode\":\"%s\","
      "\"edge_ratio\":%.4f,\"motion_score\":%.4f,\"motion_pixels\":%llu,"
      "\"roi_detected\":%s,\"roi_x\":%.4f,\"roi_y\":%.4f,\"roi_w\":%.4f,\"roi_h\":%.4f,"
      "\"proc_us\":%lld,\"opt_ver\":%llu}",
      w, h, c, static_cast<unsigned long long>(frame_index_), VisionModeName(cfg_.mode),
      edge_ratio, motion_score, static_cast<unsigned long long>(motion_pixels),
      roi_detected ? "true" : "false", roi_x, roi_y, roi_w, roi_h,
      static_cast<long long>(proc_us),
      static_cast<unsigned long long>(cc.OptionsVersion()));

  cc.CounterAdd("vision_frames");
  cc.Emit(0, lmflow::Packet::FromStr(json_buf).At(cc.InputTimestamp()));
  cc.Emit(1, std::move(overlay_pkt));
  return lmflow::Status::Ok();
}

void EnsureVisionKernelRegistered() {
  static lmflow::KernelRegistration<CameraVisionKernel> kRegistration("CameraVisionKernel");
  (void)kRegistration;
}

}  // namespace lmflow_harmonyos
