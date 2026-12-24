#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "frame_adapter.hpp"
#include "vision_engine.hpp"
#include "vision_kernel.hpp"

namespace {

using lmflow_harmonyos::FrameLease;
using lmflow_harmonyos::FramePixelFormat;
using lmflow_harmonyos::OverlayPollStatus;
using lmflow_harmonyos::VisionEngine;
using lmflow_harmonyos::VisionMetrics;
using lmflow_harmonyos::YuvConversionPolicy;

struct LeaseTracker {
  std::atomic<int64_t> active{0};
  std::atomic<int64_t> released{0};

  static void OnRelease(void* ud) {
    auto* self = static_cast<LeaseTracker*>(ud);
    self->active.fetch_sub(1, std::memory_order_acq_rel);
    self->released.fetch_add(1, std::memory_order_acq_rel);
  }

  FrameLease Acquire() {
    active.fetch_add(1, std::memory_order_acq_rel);
    return FrameLease(&LeaseTracker::OnRelease, this);
  }
};

bool ReadFile(const std::string& path, std::string* out) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) return false;
  std::ostringstream ss;
  ss << ifs.rdbuf();
  *out = ss.str();
  return true;
}

int64_t SteadyUs() {
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

void FillSyntheticRgba(std::vector<uint8_t>* buf, int32_t w, int32_t h,
                       int32_t row_stride, int32_t frame_idx) {
  buf->assign(static_cast<size_t>(h) * static_cast<size_t>(row_stride), 0u);
  const int32_t box_x = (frame_idx * 11) % std::max<int32_t>(1, w - 96);
  const int32_t box_y = (frame_idx * 7) % std::max<int32_t>(1, h - 72);
  for (int32_t y = 0; y < h; ++y) {
    uint8_t* row = buf->data() + static_cast<size_t>(y) * static_cast<size_t>(row_stride);
    for (int32_t x = 0; x < w; ++x) {
      const bool in_box = (x >= box_x && x < box_x + 96 && y >= box_y && y < box_y + 72);
      row[x * 4 + 0] = in_box ? 240 : static_cast<uint8_t>((x * 255) / w);
      row[x * 4 + 1] = in_box ? 240 : static_cast<uint8_t>((y * 255) / h);
      row[x * 4 + 2] = in_box ? 240 : 40;
      row[x * 4 + 3] = 255;
    }
  }
}

void FillSyntheticYuv420Sp(std::vector<uint8_t>* y_plane, std::vector<uint8_t>* uv_plane,
                           int32_t w, int32_t h, int32_t y_row_stride,
                           int32_t uv_row_stride, bool is_nv21, int32_t frame_idx) {
  y_plane->assign(static_cast<size_t>(h) * static_cast<size_t>(y_row_stride), 16u);
  const int32_t uv_h = (h + 1) / 2;
  uv_plane->assign(static_cast<size_t>(uv_h) * static_cast<size_t>(uv_row_stride), 128u);

  const int32_t box_x = (frame_idx * 13) % std::max<int32_t>(1, w - 80);
  const int32_t box_y = (frame_idx * 9) % std::max<int32_t>(1, h - 60);
  for (int32_t y = 0; y < h; ++y) {
    uint8_t* row = y_plane->data() + static_cast<size_t>(y) * static_cast<size_t>(y_row_stride);
    for (int32_t x = 0; x < w; ++x) {
      const bool in_box = (x >= box_x && x < box_x + 80 && y >= box_y && y < box_y + 60);
      row[x] = in_box ? 235 : static_cast<uint8_t>(24 + ((x + y) & 0x3F));
    }
  }
  for (int32_t cy = 0; cy < uv_h; ++cy) {
    uint8_t* row = uv_plane->data() + static_cast<size_t>(cy) * static_cast<size_t>(uv_row_stride);
    for (int32_t cx = 0; cx < (w + 1) / 2; ++cx) {
      const uint8_t u = 90;
      const uint8_t v = 200;
      row[cx * 2 + 0] = is_nv21 ? v : u;
      row[cx * 2 + 1] = is_nv21 ? u : v;
    }
  }
}

#define CHECK(cond, msg)                                                           \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));       \
      return 1;                                                                    \
    }                                                                              \
  } while (0)

int RunTests(const std::string& yaml_text) {
  std::printf("==> Running HarmonyOS VisionEngine synthetic test suite\n");

  // 1. Standalone NV21 & NV12 -> RGBA explicit conversion accuracy + lease release check.
  {
    LeaseTracker tracker;
    const int32_t w = 16, h = 16, y_stride = 24, uv_stride = 24;
    std::vector<uint8_t> y_plane(static_cast<size_t>(h) * y_stride, 200u);
    std::vector<uint8_t> uv_plane(static_cast<size_t>(h / 2) * uv_stride, 128u);
    for (int32_t cy = 0; cy < h / 2; ++cy) {
      for (int32_t cx = 0; cx < w / 2; ++cx) {
        uv_plane[cy * uv_stride + cx * 2 + 0] = 220;
        uv_plane[cy * uv_stride + cx * 2 + 1] = 80;
      }
    }
    lmflow::Packet pkt;
    std::string err;
    CHECK(lmflow_harmonyos::ConvertYuv420SpToRgbaPacket(
              y_plane.data(), y_stride, 1, uv_plane.data(), uv_stride, 2, w, h, true,
              1000, tracker.Acquire(), &pkt, &err),
          "NV21->RGBA conversion should succeed");
    CHECK(tracker.active.load() == 0 && tracker.released.load() == 1,
          "NV21->RGBA conversion must release camera lease immediately");
    LMFlowBuffer buf{};
    CHECK(pkt.AsBuffer(&buf) && buf.ndim == 3 && buf.shape[0] == h && buf.shape[1] == w &&
              buf.shape[2] == 4,
          "converted RGBA buffer shape mismatch");
    const auto* px = static_cast<const uint8_t*>(buf.data);
    CHECK(px[0] > 230 && px[2] < 140 && px[3] == 255,
          "BT.601 NV21->RGBA color channels should reflect high V (red) and low U");

    lmflow::Packet pkt_nv12;
    CHECK(lmflow_harmonyos::ConvertYuv420SpToRgbaPacket(
              y_plane.data(), y_stride, 1, uv_plane.data(), uv_stride, 2, w, h, false,
              2000, tracker.Acquire(), &pkt_nv12, &err),
          "NV12->RGBA conversion should succeed");
    LMFlowBuffer buf12{};
    CHECK(pkt_nv12.AsBuffer(&buf12), "NV12 converted packet must expose buffer");
    const auto* px12 = static_cast<const uint8_t*>(buf12.data);
    CHECK(px12[2] > 230 && px12[0] < 160,
          "BT.601 NV12->RGBA color channels should swap U/V relative to NV21");
    CHECK(tracker.active.load() == 0 && tracker.released.load() == 2,
          "NV12->RGBA conversion lease balance mismatch");
  }

  // 2. End-to-end zero-copy YUV_420_SP Y-plane (padded rowStride > width) + RGBA zero-copy.
  VisionEngine engine;
  std::string err;
  CHECK(engine.Init(yaml_text, &err), ("VisionEngine::Init failed: " + err).c_str());

  LeaseTracker tracker;
  const int32_t w = 640, h = 480;
  const int32_t y_stride = 704;
  const int32_t uv_stride = 704;
  std::vector<uint8_t> y_plane, uv_plane;
  std::vector<uint8_t> overlay_buf(320u * 240u * 4u, 0u);
  uint64_t seen_seq = 0;

  // 2a. Zero-copy Y-plane path (default HarmonyOS YUV_420_SP fast path).
  engine.SetYuvPolicy(YuvConversionPolicy::kZeroCopyLuma);
  for (int i = 0; i < 8; ++i) {
    FillSyntheticYuv420Sp(&y_plane, &uv_plane, w, h, y_stride, uv_stride, true, i);
    (void)engine.TrySubmitYuv420Sp(y_plane.data(), y_stride, 1, uv_plane.data(), uv_stride, 2,
                                   w, h, true, SteadyUs(), tracker.Acquire());
    CHECK(engine.WaitUntilIdle(2000), "WaitUntilIdle failed on YUV zero-copy frame");
  }
  VisionMetrics m = engine.PollMetrics();
  CHECK(m.zero_copy_frames == 8 && m.converted_frames == 0,
        "Expected 8 zero-copy Y-plane frames and 0 converted frames");
  CHECK(m.processed_frames >= 1, "Expected processed frames from YUV zero-copy path");
  CHECK(m.edge_ratio > 0.005, "Expected non-zero Sobel edge ratio on synthetic moving box");
  CHECK(m.roi_detected, "Expected ROI box detected on synthetic high-contrast box");
  CHECK(tracker.active.load() == 0 && tracker.released.load() == 8,
        "Every zero-copy Y-plane lease must be released once pipeline goes idle");

  int32_t ow = 0, oh = 0;
  uint64_t oseq = 0;
  CHECK(engine.PollOverlayRgba(overlay_buf.data(), overlay_buf.size(), seen_seq, &ow, &oh, &oseq) ==
            OverlayPollStatus::kUpdated,
        "Expected updated RGBA overlay after YUV zero-copy frames");
  CHECK(ow == 320 && oh == 240 && oseq > seen_seq, "Unexpected initial overlay dimensions");
  seen_seq = oseq;

  // 2b. Zero-copy RGBA path with padded rowStride.
  const int32_t rgba_stride = w * 4 + 128;
  std::vector<uint8_t> rgba_frame;
  for (int i = 0; i < 4; ++i) {
    FillSyntheticRgba(&rgba_frame, w, h, rgba_stride, i + 10);
    (void)engine.TrySubmitRgbaZeroCopy(rgba_frame.data(), w, h, rgba_stride, 4, SteadyUs(),
                                       tracker.Acquire());
    CHECK(engine.WaitUntilIdle(2000), "WaitUntilIdle failed on RGBA zero-copy frame");
  }
  m = engine.PollMetrics();
  CHECK(m.zero_copy_frames == 12, "Expected cumulative 12 zero-copy frames");
  CHECK(tracker.active.load() == 0 && tracker.released.load() == 12,
        "Every RGBA zero-copy lease must be released once pipeline goes idle");

  // 2c. Explicit YUV420SP -> RGBA fallback path.
  engine.SetYuvPolicy(YuvConversionPolicy::kConvertToRgba);
  FillSyntheticYuv420Sp(&y_plane, &uv_plane, w, h, y_stride, uv_stride, false, 20);
  CHECK(engine.TrySubmitYuv420Sp(y_plane.data(), y_stride, 1, uv_plane.data(), uv_stride, 2,
                                 w, h, false, SteadyUs(), tracker.Acquire()),
        "NV12 explicit conversion submission should succeed");
  CHECK(engine.WaitUntilIdle(2000), "WaitUntilIdle failed on NV12 converted frame");
  m = engine.PollMetrics();
  CHECK(m.converted_frames == 1, "Expected converted_frames == 1");
  CHECK(tracker.active.load() == 0 && tracker.released.load() == 13,
        "Lease balance mismatch after explicit YUV conversion");
  engine.SetYuvPolicy(YuvConversionPolicy::kZeroCopyLuma);

  // 3. Zero-downtime live options (valid updates + invalid rejection rollback + live resize).
  {
    auto upd = engine.UpdateVisionOptions("motion", 64, 210, 18);
    CHECK(upd.ok && upd.version > 0, "Live UpdateVisionOptions('motion') should succeed");

    auto bad = engine.UpdateVisionOptions("invalid_mode", 64, 210, 18);
    CHECK(!bad.ok && !bad.error.empty(), "Invalid live mode must be rejected");

    auto rsz = engine.UpdateResizeDimensions(160, 120);
    CHECK(rsz.ok && rsz.version > 0, "Live UpdateResizeDimensions(160, 120) should succeed");

    FillSyntheticYuv420Sp(&y_plane, &uv_plane, w, h, y_stride, uv_stride, true, 30);
    CHECK(engine.TrySubmitYuv420Sp(y_plane.data(), y_stride, 1, uv_plane.data(), uv_stride, 2,
                                   w, h, true, SteadyUs(), tracker.Acquire()),
          "Submission after live option update should succeed");
    CHECK(engine.WaitUntilIdle(2000), "WaitUntilIdle after live resize failed");

    m = engine.PollMetrics();
    CHECK(m.active_mode == "motion", "Active mode should reflect live update 'motion'");
    CHECK(m.overlay_width == 160 && m.overlay_height == 120,
          "Overlay dimensions should reflect live resize 160x120");

    uint8_t tiny[16];
    CHECK(engine.PollOverlayRgba(tiny, sizeof(tiny), seen_seq, &ow, &oh, &oseq) ==
              OverlayPollStatus::kBufferTooSmall,
          "Undersized overlay buffer must report kBufferTooSmall");
    CHECK(ow == 160 && oh == 120, "kBufferTooSmall must report required dimensions");
    CHECK(engine.PollOverlayRgba(overlay_buf.data(), overlay_buf.size(), seen_seq, &ow, &oh,
                                 &oseq) == OverlayPollStatus::kUpdated,
          "Retry with sufficient buffer must retrieve cached frame");
    seen_seq = oseq;

    std::string opt_json;
    uint64_t opt_ver = 0;
    CHECK(engine.GetNodeOptionsJson("analyze", &opt_json, &opt_ver, &err),
          "GetNodeOptionsJson('analyze') should succeed");
    CHECK(opt_json.find("motion") != std::string::npos && opt_ver == upd.version,
          "GetNodeOptionsJson should report active 'motion' and matching version");
  }

  // 4. Bounded backpressure flood test: every lease (accepted OR dropped) must release once.
  {
    const int64_t released_before = tracker.released.load();
    const int kBurst = 200;
    for (int i = 0; i < kBurst; ++i) {
      (void)engine.TrySubmitYuv420Sp(y_plane.data(), y_stride, 1, uv_plane.data(), uv_stride,
                                     2, w, h, true, SteadyUs(), tracker.Acquire());
    }
    CHECK(engine.WaitUntilIdle(5000), "WaitUntilIdle failed after backpressure burst");
    CHECK(tracker.active.load() == 0,
          "Active lease count must return to 0 after backpressure burst");
    CHECK(tracker.released.load() == released_before + kBurst,
          "Every submitted or dropped burst frame must invoke release exactly once");
  }

  // 5. Lifecycle Pause (Graph::reset()) & Resume + zero leak under paused submissions.
  {
    CHECK(engine.Pause(&err), ("VisionEngine::Pause failed: " + err).c_str());
    CHECK(engine.IsPaused() && !engine.IsRunning(), "Engine should report paused");
    CHECK(tracker.active.load() == 0, "Zero active leases allowed after Pause");

    const int64_t rel_before = tracker.released.load();
    CHECK(!engine.TrySubmitYuv420Sp(y_plane.data(), y_stride, 1, uv_plane.data(), uv_stride, 2,
                                    w, h, true, SteadyUs(), tracker.Acquire()),
          "Paused engine must drop submissions");
    CHECK(tracker.active.load() == 0 && tracker.released.load() == rel_before + 1,
          "Paused rejection must release lease immediately");

    CHECK(engine.Resume(&err), ("VisionEngine::Resume failed: " + err).c_str());
    CHECK(engine.IsRunning() && !engine.IsPaused(), "Engine should be running after Resume");

    const uint64_t proc_before = engine.PollMetrics().processed_frames;
    FillSyntheticYuv420Sp(&y_plane, &uv_plane, w, h, y_stride, uv_stride, true, 99);
    CHECK(engine.TrySubmitYuv420Sp(y_plane.data(), y_stride, 1, uv_plane.data(), uv_stride, 2,
                                   w, h, true, SteadyUs(), tracker.Acquire()),
          "Submission after Resume should succeed");
    CHECK(engine.WaitUntilIdle(2000), "WaitUntilIdle after Resume failed");
    CHECK(engine.PollMetrics().processed_frames > proc_before,
          "Resumed engine must continue processing frames");
    CHECK(tracker.active.load() == 0, "Zero active leases after resumed frame completes");
  }

  engine.Destroy();
  CHECK(tracker.active.load() == 0, "Zero active leases after Destroy");
  std::printf("PASS: all HarmonyOS VisionEngine synthetic tests passed (released=%lld)\n",
              static_cast<long long>(tracker.released.load()));
  return 0;
}

int RunBenchmark(const std::string& yaml_text, int frames, int32_t w, int32_t h,
                 bool use_rgba, YuvConversionPolicy yuv_policy, const std::string& mode) {
  VisionEngine engine;
  engine.SetYuvPolicy(yuv_policy);
  std::string err;
  if (!engine.Init(yaml_text, &err)) {
    std::fprintf(stderr, "VisionEngine::Init failed: %s\n", err.c_str());
    return 1;
  }
  if (!mode.empty()) {
    auto upd = engine.UpdateVisionOptions(mode, -1, -1, -1);
    if (!upd.ok) {
      std::fprintf(stderr, "UpdateVisionOptions('%s') failed: %s\n", mode.c_str(),
                   upd.error.c_str());
      return 1;
    }
  }
  const bool use_yuv = !use_rgba;

  const int32_t y_stride = ((w + 63) / 64) * 64;
  const int32_t uv_stride = y_stride;
  const int32_t rgba_stride = w * 4;
  std::vector<uint8_t> y_plane, uv_plane, rgba;
  std::vector<uint8_t> overlay(320u * 240u * 4u);
  LeaseTracker tracker;

  if (use_yuv) {
    FillSyntheticYuv420Sp(&y_plane, &uv_plane, w, h, y_stride, uv_stride, true, 0);
  } else {
    FillSyntheticRgba(&rgba, w, h, rgba_stride, 0);
  }

  std::vector<double> submit_us;
  submit_us.reserve(static_cast<size_t>(frames));
  uint64_t seen_seq = 0;

  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < frames; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    if (use_yuv) {
      (void)engine.TrySubmitYuv420Sp(y_plane.data(), y_stride, 1, uv_plane.data(), uv_stride,
                                     2, w, h, true, SteadyUs(), tracker.Acquire());
    } else {
      (void)engine.TrySubmitRgbaZeroCopy(rgba.data(), w, h, rgba_stride, 4, SteadyUs(),
                                         tracker.Acquire());
    }
    const double dt = std::chrono::duration_cast<std::chrono::duration<double, std::micro>>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    submit_us.push_back(dt);

    int32_t ow = 0, oh = 0;
    uint64_t oseq = 0;
    (void)engine.PollOverlayRgba(overlay.data(), overlay.size(), seen_seq, &ow, &oh, &oseq);
    seen_seq = oseq;
    (void)engine.PollMetrics();
  }
  engine.WaitUntilIdle(5000);
  const double total_s = std::chrono::duration_cast<std::chrono::duration<double>>(
                             std::chrono::steady_clock::now() - start)
                             .count();
  const VisionMetrics m = engine.PollMetrics();
  engine.Destroy();

  std::sort(submit_us.begin(), submit_us.end());
  const double p50 = submit_us.empty() ? 0.0 : submit_us[submit_us.size() / 2];
  const double p95 = submit_us.empty() ? 0.0 : submit_us[(submit_us.size() * 95) / 100];

  const char* label = use_rgba
                          ? "RGBA_8888 zero-copy"
                          : (yuv_policy == YuvConversionPolicy::kConvertToRgba
                                 ? "YUV_420_SP convert->RGBA"
                                 : "YUV_420_SP zero-copy Y");
  std::printf(
      "BENCH [%s %dx%d]: frames=%d submitted=%llu dropped=%llu processed=%llu "
      "zc=%llu cvt=%llu wall=%.3fs throughput=%.1f fps submit_p50=%.1fus submit_p95=%.1fus "
      "proc=%.2fms active_leases=%lld\n",
      label, w, h, frames, static_cast<unsigned long long>(m.submitted_frames),
      static_cast<unsigned long long>(m.dropped_frames),
      static_cast<unsigned long long>(m.processed_frames),
      static_cast<unsigned long long>(m.zero_copy_frames),
      static_cast<unsigned long long>(m.converted_frames), total_s,
      total_s > 0.0 ? static_cast<double>(frames) / total_s : 0.0, p50, p95, m.proc_ms,
      static_cast<long long>(tracker.active.load()));

  return tracker.active.load() == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  std::string yaml_path;
  std::string mode;
  bool run_test = false;
  bool use_rgba = false;
  YuvConversionPolicy yuv_policy = YuvConversionPolicy::kZeroCopyLuma;
  int frames = 300;
  int32_t width = 640;
  int32_t height = 480;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--yaml") == 0 && i + 1 < argc) {
      yaml_path = argv[++i];
    } else if (std::strcmp(argv[i], "--test") == 0) {
      run_test = true;
    } else if (std::strcmp(argv[i], "--benchmark") == 0) {
      run_test = false;
    } else if (std::strcmp(argv[i], "--rgba") == 0) {
      use_rgba = true;
    } else if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
      mode = argv[++i];
    } else if (std::strcmp(argv[i], "--yuv-policy") == 0 && i + 1 < argc) {
      const char* pol = argv[++i];
      if (std::strcmp(pol, "convert_to_rgba") == 0 || std::strcmp(pol, "convert") == 0) {
        yuv_policy = YuvConversionPolicy::kConvertToRgba;
      } else if (std::strcmp(pol, "zero_copy_luma") == 0) {
        yuv_policy = YuvConversionPolicy::kZeroCopyLuma;
      } else {
        std::fprintf(stderr, "ERROR: invalid --yuv-policy '%s'\n", pol);
        return 2;
      }
    } else if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
      frames = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--width") == 0 && i + 1 < argc) {
      width = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--height") == 0 && i + 1 < argc) {
      height = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
      std::printf(
          "Usage: %s --yaml <vision_pipeline.yaml> [--test | --benchmark] [--frames N] "
          "[--width W] [--height H] [--rgba] [--mode edges|motion|luma|passthrough] "
          "[--yuv-policy zero_copy_luma|convert_to_rgba]\n",
          argv[0]);
      return 0;
    }
  }

  if (yaml_path.empty()) {
    std::fprintf(stderr, "ERROR: --yaml <path/to/vision_pipeline.yaml> is required\n");
    return 2;
  }

  std::string yaml_text;
  if (!ReadFile(yaml_path, &yaml_text)) {
    std::fprintf(stderr, "ERROR: failed to read YAML file: %s\n", yaml_path.c_str());
    return 2;
  }

  if (run_test) {
    return RunTests(yaml_text);
  }
  return RunBenchmark(yaml_text, frames, width, height, use_rgba, yuv_policy, mode);
}
