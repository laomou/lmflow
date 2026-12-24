#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "vision_bridge.h"
#include "vision_engine.hpp"
#include "vision_kernel.hpp"

namespace {

#define CHECK(cond, msg)                                                           \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));      \
      std::exit(1);                                                                \
    }                                                                              \
  } while (0)

struct LeaseCounter {
  std::atomic<int> releases{0};
  std::vector<uint8_t> storage;
};

void CountedRelease(void* user_data) {
  auto* lc = static_cast<LeaseCounter*>(user_data);
  lc->releases.fetch_add(1, std::memory_order_acq_rel);
}

std::string LoadPipelineYaml(const char* path) {
  std::ifstream ifs(path);
  CHECK(ifs.good(), "failed to open Resources/vision_pipeline.yaml");
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return oss.str();
}

bool PollWithDeadline(LMFlowIosVisionEngine* engine,
                      LMFlowIosVisionFrame* out,
                      int timeout_ms) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (std::chrono::steady_clock::now() < deadline) {
    char err[256] = {};
    if (lmflow_ios_vision_poll_latest(engine, out, err, sizeof(err))) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  return false;
}

void TestZeroCopyLumaAndLiveOptions(const std::string& yaml) {
  LMFlowIosVisionEngine* engine = lmflow_ios_vision_create();
  CHECK(engine != nullptr, "create engine");

  char err[256] = {};
  CHECK(lmflow_ios_vision_start(engine, yaml.c_str(), err, sizeof(err)), err);

  // 1) Zero-copy NV12 Y-plane with 64-byte padded CoreVideo stride (width=640, stride=704).
  constexpr int kW = 640;
  constexpr int kH = 480;
  constexpr int64_t kStride = 704;
  LeaseCounter lease;
  lease.storage.resize(static_cast<size_t>(kStride) * kH);
  lmflow_ios_vision::FillSyntheticLumaFrame(lease.storage.data(), kW, kH, kStride, 1);

  auto st = lmflow_ios_vision_submit_luma_zero_copy(
      engine, lease.storage.data(), kW, kH, kStride, 1000, CountedRelease, &lease,
      err, sizeof(err));
  CHECK(st == LMFLOW_IOS_SUBMIT_ACCEPTED, "luma zero-copy submit accepted");

  LMFlowIosVisionFrame frame{};
  CHECK(PollWithDeadline(engine, &frame, 2000), "polled luma edges frame");
  CHECK(frame.width == 320 && frame.height == 240, "default ResizeKernel output 320x240");
  CHECK(frame.rgba_byte_count == 320u * 240u * 4u, "RGBA byte count matches 320x240x4");
  CHECK(std::strstr(frame.metrics_json, "\"mode\":\"edges\"") != nullptr,
        "metrics reports edges mode");
  lmflow_ios_vision_frame_free(&frame);

  // Wait briefly for worker to drop last input reference; verify exact-once release.
  for (int i = 0; i < 100 && lease.releases.load(std::memory_order_acquire) == 0; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  CHECK(lease.releases.load(std::memory_order_acquire) == 1,
        "NV12 Y-plane lease released exactly once");

  // 2) Zero-downtime live option switches (thermal, motion, luma, passthrough) + live resize.
  uint64_t ver = 0;
  CHECK(lmflow_ios_vision_update_analyze_options(
            engine, "{\"mode\":\"thermal\",\"contrast\":1.35}", &ver, err, sizeof(err)),
        err);
  CHECK(ver == 1, "analyze options version incremented to 1");

  uint64_t rver = 0;
  CHECK(lmflow_ios_vision_update_resize(engine, 160, 120, &rver, err, sizeof(err)), err);
  CHECK(rver == 1, "resize options version incremented to 1");

  // 3) Zero-copy 32BGRA frame with padded stride (width=320, stride=1344) + R/B channel verification.
  LeaseCounter bgra_lease;
  constexpr int kBW = 320;
  constexpr int kBH = 240;
  constexpr int64_t kBStride = 1344;  // 320*4 = 1280, padded +64
  bgra_lease.storage.resize(static_cast<size_t>(kBStride) * kBH);
  // Pure solid blue in BGRA = (B=255, G=0, R=0, A=255) -> passthrough RGBA must be (R=0, G=0, B=255, A=255).
  for (int y = 0; y < kBH; ++y) {
    uint8_t* row = bgra_lease.storage.data() + static_cast<int64_t>(y) * kBStride;
    for (int x = 0; x < kBW; ++x) {
      row[x * 4 + 0] = 255;  // B
      row[x * 4 + 1] = 0;    // G
      row[x * 4 + 2] = 0;    // R
      row[x * 4 + 3] = 255;  // A
    }
  }
  CHECK(lmflow_ios_vision_update_analyze_options(
            engine, "{\"mode\":\"passthrough\",\"contrast\":1.0}", &ver, err, sizeof(err)),
        err);
  CHECK(ver == 2, "analyze options version incremented to 2");

  st = lmflow_ios_vision_submit_color4_zero_copy(
      engine, bgra_lease.storage.data(), kBW, kBH, kBStride, /*is_bgra=*/true, 2000,
      CountedRelease, &bgra_lease, err, sizeof(err));
  CHECK(st == LMFLOW_IOS_SUBMIT_ACCEPTED, "BGRA zero-copy submit accepted");
  CHECK(PollWithDeadline(engine, &frame, 2000), "polled BGRA passthrough frame");
  CHECK(frame.width == 160 && frame.height == 120, "live ResizeKernel switched to 160x120");
  CHECK(std::strstr(frame.metrics_json, "\"mode\":\"passthrough\"") != nullptr,
        "metrics reports passthrough mode");
  // Center pixel must be RGBA(0, 0, 255, 255) proving BGRA->RGBA swap worked!
  const size_t center = (60u * 160u + 80u) * 4u;
  CHECK(frame.rgba_bytes[center + 0] == 0 && frame.rgba_bytes[center + 1] == 0 &&
            frame.rgba_bytes[center + 2] == 255 && frame.rgba_bytes[center + 3] == 255,
        "BGRA blue pixel converted cleanly to RGBA (0,0,255,255)");
  lmflow_ios_vision_frame_free(&frame);

  for (int i = 0; i < 100 && bgra_lease.releases.load(std::memory_order_acquire) == 0; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  CHECK(bgra_lease.releases.load(std::memory_order_acquire) == 1,
        "BGRA lease released exactly once");

  // 4) Invalid live option update rolls back atomically on worker without crashing graph.
  uint64_t bad_ver = 0;
  CHECK(lmflow_ios_vision_update_analyze_options(
            engine, "{\"mode\":\"no_such_mode\"}", &bad_ver, err, sizeof(err)),
        "update enqueued");
  st = lmflow_ios_vision_submit_synthetic_frame(engine, 320, 240, false, err, sizeof(err));
  CHECK(st == LMFLOW_IOS_SUBMIT_ACCEPTED, "frame after invalid option accepted");
  CHECK(PollWithDeadline(engine, &frame, 2000), "graph stays healthy after rollback");
  CHECK(std::strstr(frame.metrics_json, "\"mode\":\"passthrough\"") != nullptr,
        "invalid mode rolled back to previous passthrough mode");
  lmflow_ios_vision_frame_free(&frame);

  // 5) Warm Pause / Resume via Graph::reset() + paused release guarantee.
  CHECK(lmflow_ios_vision_pause(engine, err, sizeof(err)), err);
  LeaseCounter paused_lease;
  paused_lease.storage.resize(64 * 64);
  st = lmflow_ios_vision_submit_luma_zero_copy(
      engine, paused_lease.storage.data(), 64, 64, 64, 9000, CountedRelease, &paused_lease,
      err, sizeof(err));
  CHECK(st == LMFLOW_IOS_SUBMIT_PAUSED, "submit while paused returns PAUSED");
  CHECK(paused_lease.releases.load(std::memory_order_acquire) == 1,
        "paused submit releases CoreVideo lease immediately");

  CHECK(lmflow_ios_vision_resume(engine, err, sizeof(err)), err);
  CHECK(lmflow_ios_vision_update_analyze_options(
            engine, "{\"mode\":\"motion\"}", &ver, err, sizeof(err)),
        err);
  CHECK(lmflow_ios_vision_submit_synthetic_frame(engine, 640, 480, false, err, sizeof(err)) ==
            LMFLOW_IOS_SUBMIT_ACCEPTED,
        "synthetic frame 1 after resume");
  CHECK(PollWithDeadline(engine, &frame, 2000), "polled frame 1 after resume");
  lmflow_ios_vision_frame_free(&frame);

  CHECK(lmflow_ios_vision_submit_synthetic_frame(engine, 640, 480, false, err, sizeof(err)) ==
            LMFLOW_IOS_SUBMIT_ACCEPTED,
        "synthetic frame 2 after resume");
  CHECK(PollWithDeadline(engine, &frame, 2000), "polled motion frame 2 after resume");
  CHECK(std::strstr(frame.metrics_json, "\"mode\":\"motion\"") != nullptr,
        "metrics reports motion mode after warm reset");
  lmflow_ios_vision_frame_free(&frame);

  lmflow_ios_vision_stop(engine);
  lmflow_ios_vision_destroy(engine);
  std::printf("PASS: TestZeroCopyLumaAndLiveOptions\n");
}

void RunSyntheticBenchmark(const std::string& yaml, int num_frames) {
  LMFlowIosVisionEngine* engine = lmflow_ios_vision_create();
  CHECK(engine != nullptr, "create bench engine");
  char err[256] = {};
  CHECK(lmflow_ios_vision_start(engine, yaml.c_str(), err, sizeof(err)), err);

  const auto t0 = std::chrono::steady_clock::now();
  int polled = 0;
  for (int i = 0; i < num_frames; ++i) {
    (void)lmflow_ios_vision_submit_synthetic_frame(engine, 1280, 720, false, err, sizeof(err));
    LMFlowIosVisionFrame frame{};
    if (lmflow_ios_vision_poll_latest(engine, &frame, err, sizeof(err))) {
      ++polled;
      lmflow_ios_vision_frame_free(&frame);
    }
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double sec = std::chrono::duration<double>(t1 - t0).count();
  const LMFlowIosVisionStats stats = lmflow_ios_vision_stats(engine);

  std::printf(
      "BENCH (1280x720 NV12 -> 320x240 Sobel): frames=%d submitted=%llu dropped=%llu "
      "polled=%d wall=%.3fs (%.1f submit-fps) last_lat=%.2fms\n",
      num_frames, static_cast<unsigned long long>(stats.submitted),
      static_cast<unsigned long long>(stats.dropped_backpressure), polled, sec,
      sec > 0.0 ? static_cast<double>(num_frames) / sec : 0.0, stats.last_latency_ms);
  CHECK(stats.submitted > 0, "benchmark submitted > 0 frames");

  lmflow_ios_vision_stop(engine);
  lmflow_ios_vision_destroy(engine);
}

}  // namespace

int main(int argc, char** argv) {
  std::string yaml_path = "../Resources/vision_pipeline.yaml";
  int bench_frames = 120;
  bool test_only = false;
  int positional = 0;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--yaml") == 0 && i + 1 < argc) {
      yaml_path = argv[++i];
    } else if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
      bench_frames = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--test") == 0) {
      test_only = true;
    } else if (argv[i][0] != '-') {
      if (positional == 0) {
        yaml_path = argv[i];
      } else if (positional == 1) {
        bench_frames = std::atoi(argv[i]);
      }
      ++positional;
    }
  }

  const std::string yaml = LoadPipelineYaml(yaml_path.c_str());
  TestZeroCopyLumaAndLiveOptions(yaml);
  if (!test_only) {
    RunSyntheticBenchmark(yaml, bench_frames > 0 ? bench_frames : 120);
  }
  return 0;
}
