#include "vision_kernel.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <lmflow/flow.hpp>

namespace lmflow_camerax {
namespace {

constexpr int kGridCols = 8;
constexpr int kGridRows = 6;

inline void DrawHorizontalSpan(
    uint8_t* rgba, int width, int height, int x0, int x1, int y,
    uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
  if (y < 0 || y >= height) return;
  x0 = std::max(0, x0);
  x1 = std::min(width - 1, x1);
  uint8_t* row = rgba + static_cast<size_t>(y) * static_cast<size_t>(width) * 4u;
  for (int x = x0; x <= x1; ++x) {
    uint8_t* px = row + static_cast<size_t>(x) * 4u;
    px[0] = r;
    px[1] = g;
    px[2] = b;
    px[3] = a;
  }
}

inline void DrawVerticalSpan(
    uint8_t* rgba, int width, int height, int x, int y0, int y1,
    uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
  if (x < 0 || x >= width) return;
  y0 = std::max(0, y0);
  y1 = std::min(height - 1, y1);
  for (int y = y0; y <= y1; ++y) {
    uint8_t* px = rgba + (static_cast<size_t>(y) * static_cast<size_t>(width) +
                          static_cast<size_t>(x)) * 4u;
    px[0] = r;
    px[1] = g;
    px[2] = b;
    px[3] = a;
  }
}

inline void DrawRect(
    uint8_t* rgba, int width, int height, int x0, int y0, int x1, int y1,
    uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
  for (int t = 0; t < 2; ++t) {
    DrawHorizontalSpan(rgba, width, height, x0, x1, y0 + t, r, g, b, a);
    DrawHorizontalSpan(rgba, width, height, x0, x1, y1 - t, r, g, b, a);
    DrawVerticalSpan(rgba, width, height, x0 + t, y0, y1, r, g, b, a);
    DrawVerticalSpan(rgba, width, height, x1 - t, y0, y1, r, g, b, a);
  }
}

// Real-time native vision kernel demonstrating:
//   1. Zero-copy LMFlowBuffer input inspection (supports arbitrary positive strides).
//   2. Per-run temporal state reset in BeginRun() across Graph::reset().
//   3. Pooled output allocation via Packet::NewBufferUninitialized() (backed by
//      buffer_pool_max_bytes in YAML — avoids per-frame heap churn).
//   4. Structured multi-port output: metrics_json (STR) + edge_rgba (BUFFER).
//
// Extension point: replace Process() with an ONNX Runtime or NCNN session loaded
// once in Initialize() while keeping the exact same GetContract() port types.
class CameraVisionKernel final : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
    c.OutputSetBuiltin(0, LMFLOW_TYPE_STR);
    c.OutputSetBuiltin(1, LMFLOW_TYPE_BUFFER);
  }

  lmflow::Status Initialize(lmflow::Context& ctx) override {
    auto st = LoadOptions(ctx, /*strict=*/false);
    if (!st.ok()) return st;

    char msg[128];
    std::snprintf(
        msg, sizeof(msg),
        "CameraVisionKernel initialized (edge_threshold=%d, overlay_alpha=%u)",
        edge_threshold_, static_cast<unsigned>(overlay_alpha_));
    ctx.LogInfo(msg);
    return lmflow::Status::Ok();
  }

  lmflow::Status OnOptionsUpdated(lmflow::Context& ctx) override {
    auto st = LoadOptions(ctx, /*strict=*/true);
    if (!st.ok()) return st;

    char msg[160];
    std::snprintf(
        msg, sizeof(msg),
        "CameraVisionKernel live options updated (v%llu: edge_threshold=%d, overlay_alpha=%u, enable_overlay=%d)",
        static_cast<unsigned long long>(ctx.OptionsVersion()),
        edge_threshold_, static_cast<unsigned>(overlay_alpha_),
        enable_overlay_ ? 1 : 0);
    ctx.LogInfo(msg);
    return lmflow::Status::Ok();
  }

  lmflow::Status BeginRun(lmflow::Context& ctx) override {
    // Reset temporal motion state cleanly across Activity pause/resume (Graph::reset).
    prev_luma_.clear();
    prev_width_ = 0;
    prev_height_ = 0;
    frames_in_run_ = 0;
    ctx.LogInfo("CameraVisionKernel run started");
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& ctx) override {
    const auto t0 = std::chrono::steady_clock::now();

    const lmflow::Packet in_pkt = ctx.Input(0);
    LMFlowBuffer in_buf{};
    if (!in_pkt.AsBuffer(&in_buf)) {
      return ctx.Fail("CameraVisionKernel input must be a BUFFER packet");
    }
    if (in_buf.device != LMFLOW_DEVICE_CPU || in_buf.dtype != LMFLOW_DTYPE_U8) {
      return ctx.Fail("CameraVisionKernel requires CPU U8 buffer");
    }
    if (in_buf.ndim != 3 || in_buf.shape[0] < 4 || in_buf.shape[1] < 4 ||
        (in_buf.shape[2] != 3 && in_buf.shape[2] != 4)) {
      return ctx.Fail("CameraVisionKernel requires [H>=4, W>=4, 3|4] U8 buffer");
    }
    if (in_buf.data == nullptr || in_buf.strides[0] <= 0 || in_buf.strides[1] <= 0 ||
        in_buf.strides[2] <= 0) {
      return ctx.Fail("CameraVisionKernel received invalid buffer pointer or strides");
    }

    const int height = static_cast<int>(in_buf.shape[0]);
    const int width = static_cast<int>(in_buf.shape[1]);
    const size_t pixel_count = static_cast<size_t>(width) * static_cast<size_t>(height);

    if (curr_luma_.size() != pixel_count) {
      curr_luma_.resize(pixel_count);
    }

    const auto* src = static_cast<const uint8_t*>(in_buf.data);
    const int64_t row_stride = in_buf.strides[0];
    const int64_t col_stride = in_buf.strides[1];
    const int64_t chan_stride = in_buf.strides[2];
    const bool packed_rgba =
        (col_stride == in_buf.shape[2] && chan_stride == 1 &&
         row_stride == in_buf.shape[1] * in_buf.shape[2]);

    uint64_t luma_sum = 0;
    if (packed_rgba) {
      const int ch = static_cast<int>(in_buf.shape[2]);
      const uint8_t* p = src;
      uint8_t* dst = curr_luma_.data();
      for (size_t i = 0; i < pixel_count; ++i, p += ch) {
        const uint8_t y = static_cast<uint8_t>(
            (77u * p[0] + 150u * p[1] + 29u * p[2]) >> 8);
        dst[i] = y;
        luma_sum += y;
      }
    } else {
      for (int y = 0; y < height; ++y) {
        const uint8_t* row = src + static_cast<int64_t>(y) * row_stride;
        uint8_t* dst_row = curr_luma_.data() + static_cast<size_t>(y) * static_cast<size_t>(width);
        for (int x = 0; x < width; ++x) {
          const uint8_t* px = row + static_cast<int64_t>(x) * col_stride;
          const uint8_t r = px[0];
          const uint8_t g = px[chan_stride];
          const uint8_t b = px[2 * chan_stride];
          const uint8_t lum = static_cast<uint8_t>((77u * r + 150u * g + 29u * b) >> 8);
          dst_row[x] = lum;
          luma_sum += lum;
        }
      }
    }

    const bool has_prev = (prev_width_ == width && prev_height_ == height &&
                           prev_luma_.size() == pixel_count);

    // Allocate pooled [H, W, 4] RGBA overlay buffer from LMFlow's buffer pool.
    const int64_t out_shape[3] = {height, width, 4};
    LMFlowBuffer out_buf{};
    lmflow::Packet overlay_pkt = lmflow::Packet::NewBufferUninitialized(
        3, out_shape, LMFLOW_DTYPE_U8, &out_buf);
    if (overlay_pkt.IsEmpty()) {
      return ctx.Fail(lmflow_last_error());
    }
    auto* overlay = static_cast<uint8_t*>(out_buf.data);
    std::memset(overlay, 0, pixel_count * 4u);

    uint64_t edge_pixels = 0;
    uint64_t motion_sum = 0;
    uint32_t cell_energy[kGridRows * kGridCols] = {0};

    const int thr = edge_threshold_;
    const uint8_t alpha = overlay_alpha_;
    const uint8_t* lum = curr_luma_.data();
    const uint8_t* prev = has_prev ? prev_luma_.data() : nullptr;

    for (int y = 1; y < height - 1; ++y) {
      const uint8_t* r0 = lum + static_cast<size_t>(y - 1) * static_cast<size_t>(width);
      const uint8_t* r1 = lum + static_cast<size_t>(y) * static_cast<size_t>(width);
      const uint8_t* r2 = lum + static_cast<size_t>(y + 1) * static_cast<size_t>(width);
      const uint8_t* pr1 = prev ? (prev + static_cast<size_t>(y) * static_cast<size_t>(width)) : nullptr;
      uint8_t* out_row = overlay + static_cast<size_t>(y) * static_cast<size_t>(width) * 4u;
      const int gy_cell = (y * kGridRows) / height;

      for (int x = 1; x < width - 1; ++x) {
        const int gx = -static_cast<int>(r0[x - 1]) + static_cast<int>(r0[x + 1])
                       - 2 * static_cast<int>(r1[x - 1]) + 2 * static_cast<int>(r1[x + 1])
                       - static_cast<int>(r2[x - 1]) + static_cast<int>(r2[x + 1]);
        const int gy = -static_cast<int>(r0[x - 1]) - 2 * static_cast<int>(r0[x]) - static_cast<int>(r0[x + 1])
                       + static_cast<int>(r2[x - 1]) + 2 * static_cast<int>(r2[x]) + static_cast<int>(r2[x + 1]);
        const int mag = (std::abs(gx) + std::abs(gy)) >> 2;
        const int diff = pr1 ? std::abs(static_cast<int>(r1[x]) - static_cast<int>(pr1[x])) : 0;
        motion_sum += static_cast<uint64_t>(diff);

        if (mag >= thr) {
          ++edge_pixels;
          const int gx_cell = (x * kGridCols) / width;
          cell_energy[gy_cell * kGridCols + gx_cell] += static_cast<uint32_t>(1 + (diff >= 18 ? 2 : 0));

          if (enable_overlay_) {
            uint8_t* px = out_row + static_cast<size_t>(x) * 4u;
            if (diff >= 18) {
              // High-motion edge: warm amber
              px[0] = 255;
              px[1] = 193;
              px[2] = 7;
              px[3] = alpha;
            } else {
              // Static structure edge: crisp cyan
              px[0] = 0;
              px[1] = 229;
              px[2] = 255;
              px[3] = alpha;
            }
          }
        }
      }
    }

    // Identify the highest-activity region (2x2 grid window) for ROI box overlay.
    uint32_t best_score = 0;
    int best_cx = 0;
    int best_cy = 0;
    for (int cy = 0; cy < kGridRows - 1; ++cy) {
      for (int cx = 0; cx < kGridCols - 1; ++cx) {
        const uint32_t score =
            cell_energy[cy * kGridCols + cx] +
            cell_energy[cy * kGridCols + (cx + 1)] +
            cell_energy[(cy + 1) * kGridCols + cx] +
            cell_energy[(cy + 1) * kGridCols + (cx + 1)];
        if (score > best_score) {
          best_score = score;
          best_cx = cx;
          best_cy = cy;
        }
      }
    }

    const double interior_pixels =
        static_cast<double>(std::max(1, (width - 2) * (height - 2)));
    const double edge_density = static_cast<double>(edge_pixels) / interior_pixels;
    const double mean_luma = static_cast<double>(luma_sum) / static_cast<double>(pixel_count);
    const double mean_motion = has_prev
        ? static_cast<double>(motion_sum) / interior_pixels
        : 0.0;

    double roi_x0 = 0.0, roi_y0 = 0.0, roi_x1 = 0.0, roi_y1 = 0.0;
    if (best_score >= 24 && edge_density >= 0.01) {
      const int x0 = (best_cx * width) / kGridCols;
      const int y0 = (best_cy * height) / kGridRows;
      const int x1 = std::min(width - 1, ((best_cx + 2) * width) / kGridCols - 1);
      const int y1 = std::min(height - 1, ((best_cy + 2) * height) / kGridRows - 1);
      roi_x0 = static_cast<double>(x0) / static_cast<double>(width);
      roi_y0 = static_cast<double>(y0) / static_cast<double>(height);
      roi_x1 = static_cast<double>(x1) / static_cast<double>(width);
      roi_y1 = static_cast<double>(y1) / static_cast<double>(height);
      if (enable_overlay_) {
        DrawRect(overlay, width, height, x0, y0, x1, y1, 52, 211, 153, 235);
      }
    }

    prev_luma_.swap(curr_luma_);
    prev_width_ = width;
    prev_height_ = height;
    ++frames_in_run_;

    const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - t0).count();

    char json[448];
    std::snprintf(
        json, sizeof(json),
        R"JSON({"ts_us":%lld,"width":%d,"height":%d,"luma":%.1f,"edge_density":%.4f,"motion":%.2f,"roi":[%.3f,%.3f,%.3f,%.3f],"edge_threshold":%d,"overlay_alpha":%u,"enable_overlay":%s,"options_version":%llu,"kernel_us":%lld,"frame_index":%llu})JSON",
        static_cast<long long>(ctx.InputTimestamp()),
        width, height, mean_luma, edge_density, mean_motion,
        roi_x0, roi_y0, roi_x1, roi_y1,
        edge_threshold_, static_cast<unsigned>(overlay_alpha_),
        enable_overlay_ ? "true" : "false",
        static_cast<unsigned long long>(ctx.OptionsVersion()),
        static_cast<long long>(elapsed_us),
        static_cast<unsigned long long>(frames_in_run_));

    const int64_t ts = ctx.InputTimestamp();
    ctx.Emit(0, lmflow::Packet::FromStr(json).At(ts));
    ctx.Emit(1, std::move(overlay_pkt).At(ts));
    ctx.CounterAdd("vision_frames");
    return lmflow::Status::Ok();
  }

  lmflow::Status EndRun(lmflow::Context& ctx) override {
    char msg[128];
    std::snprintf(
        msg, sizeof(msg),
        "CameraVisionKernel run ended (frames_in_run=%llu)",
        static_cast<unsigned long long>(frames_in_run_));
    ctx.LogInfo(msg);
    return lmflow::Status::Ok();
  }

 private:
  lmflow::Status LoadOptions(lmflow::Context& ctx, bool strict) {
    const int64_t thr = ctx.OptionI64("edge_threshold", 48);
    const int64_t alpha = ctx.OptionI64("overlay_alpha", 185);
    const bool enable = ctx.OptionBool("enable_overlay", true);
    if (strict) {
      if (thr < 8 || thr > 255) {
        return ctx.Fail("CameraVisionKernel options.edge_threshold must be in [8, 255]");
      }
      if (alpha < 0 || alpha > 255) {
        return ctx.Fail("CameraVisionKernel options.overlay_alpha must be in [0, 255]");
      }
    }
    edge_threshold_ = static_cast<int>(std::clamp<int64_t>(thr, 8, 255));
    overlay_alpha_ = static_cast<uint8_t>(std::clamp<int64_t>(alpha, 0, 255));
    enable_overlay_ = enable;
    return lmflow::Status::Ok();
  }

  int edge_threshold_ = 48;
  uint8_t overlay_alpha_ = 185;
  bool enable_overlay_ = true;

  std::vector<uint8_t> curr_luma_;
  std::vector<uint8_t> prev_luma_;
  int prev_width_ = 0;
  int prev_height_ = 0;
  uint64_t frames_in_run_ = 0;
};

}  // namespace

void RegisterCameraVisionKernels() {
  static std::once_flag once;
  std::call_once(once, []() {
    static_cast<void>(lmflow::RegisterKernel<CameraVisionKernel>("CameraVisionKernel"));
  });
}

}  // namespace lmflow_camerax
