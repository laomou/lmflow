#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <lmflow/flow.hpp>
#include <lmflow/flow_platform_log.hpp>

#include "vision_engine.hpp"
#include "vision_kernel.hpp"

namespace {

// Matches app/src/main/assets/vision_pipeline.yaml verbatim so native tests and
// benchmarks exercise the exact Android graph topology and backpressure settings.
constexpr const char* kDefaultGraphYaml = R"YAML(
executors:
  - name: vision_pool
    type: ThreadPoolExecutor
    num_threads: 2

max_queue_size: 2
max_queued_packets: 4
buffer_pool_max_bytes: 8388608
stats: full

nodes:
  - name: preprocess
    kernel: ResizeKernel
    executor: vision_pool
    input_ports: [camera_rgba]
    output_ports: [resized_rgba]
    input_policy:
      type: fixed_size
      capacity: 2
    options:
      width: 320
      height: 240
      interpolation: nearest

  - name: analyze
    kernel: CameraVisionKernel
    executor: vision_pool
    input_ports: [resized_rgba]
    output_ports: [metrics_json, edge_rgba]
    input_policy:
      type: fixed_size
      capacity: 2
    on_error: skip
    options:
      edge_threshold: 48
      overlay_alpha: 185

input_ports: [camera_rgba]
output_ports: [metrics_json, edge_rgba]
)YAML";

struct SyntheticFrame {
  int width = 640;
  int height = 480;
  int row_stride = 640 * 4 + 64;  // Simulates 64-byte CameraX rowStride padding.
  std::vector<uint8_t> bytes;
  std::shared_ptr<std::atomic<int64_t>> active_leases;
  std::atomic<uint64_t>* total_released = nullptr;
};

extern "C" void ReleaseSyntheticFrame(void* user_data) {
  auto* frame = static_cast<SyntheticFrame*>(user_data);
  if (!frame) return;
  if (frame->active_leases) {
    frame->active_leases->fetch_sub(1, std::memory_order_acq_rel);
  }
  if (frame->total_released) {
    frame->total_released->fetch_add(1, std::memory_order_acq_rel);
  }
  delete frame;
}

void PaintMovingScene(SyntheticFrame& f, int frame_idx) {
  f.bytes.assign(static_cast<size_t>(f.height) * static_cast<size_t>(f.row_stride), 24u);
  const int box_w = 120;
  const int box_h = 90;
  const int cx = 80 + ((frame_idx * 11) % (f.width - box_w - 100));
  const int cy = 60 + ((frame_idx * 7) % (f.height - box_h - 80));

  for (int y = 0; y < f.height; ++y) {
    uint8_t* row = f.bytes.data() + static_cast<size_t>(y) * static_cast<size_t>(f.row_stride);
    const bool in_y = (y >= cy && y < cy + box_h);
    for (int x = 0; x < f.width; ++x) {
      uint8_t* px = row + static_cast<size_t>(x) * 4u;
      const bool in_box = in_y && (x >= cx && x < cx + box_w);
      if (in_box) {
        px[0] = 240;
        px[1] = 230;
        px[2] = 220;
        px[3] = 255;
      } else {
        const uint8_t bg = static_cast<uint8_t>((x + y) & 0x3F);
        px[0] = bg;
        px[1] = bg;
        px[2] = bg;
        px[3] = 255;
      }
    }
  }
}

LMFlowBuffer BufferForFrame(SyntheticFrame& f) {
  LMFlowBuffer buf{};
  buf.data = f.bytes.data();
  buf.ndim = 3;
  buf.shape[0] = f.height;
  buf.shape[1] = f.width;
  buf.shape[2] = 4;
  buf.strides[0] = f.row_stride;
  buf.strides[1] = 4;
  buf.strides[2] = 1;
  buf.dtype = LMFLOW_DTYPE_U8;
  buf.flags = LMFLOW_BUF_FLAG_READONLY;
  buf.device = LMFLOW_DEVICE_CPU;
  return buf;
}

long ReadVmHwmKb() {
  std::ifstream in("/proc/self/status");
  std::string line;
  while (std::getline(in, line)) {
    if (line.rfind("VmHWM:", 0) == 0) {
      long kb = 0;
      if (std::sscanf(line.c_str() + 6, "%ld", &kb) == 1) return kb;
    }
  }
  return -1;
}

#define CHECK(cond, msg)                                                         do {                                                                             if (!(cond)) {                                                                   std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));         return 1;                                                                    }                                                                            } while (0)

int RunKernelRunnerUnitTest() {
  lmflow_camerax::RegisterCameraVisionKernels();
  lmflow::KernelRunner runner("CameraVisionKernel", 1, 2);
  CHECK(runner.set_options_json(R"JSON({"edge_threshold":40,"overlay_alpha":200})JSON").ok(),
        "set_options_json failed");
  CHECK(runner.initialize().ok(), "initialize failed");
  CHECK(runner.begin_run().ok(), "begin_run failed");

  for (int i = 0; i < 2; ++i) {
    const int64_t shape[3] = {240, 320, 4};
    LMFlowBuffer buf{};
    lmflow::Packet pkt = lmflow::Packet::NewBuffer(3, shape, LMFLOW_DTYPE_U8, &buf);
    CHECK(!pkt.IsEmpty(), "NewBuffer failed");
    auto* data = static_cast<uint8_t*>(buf.data);
    std::memset(data, 20, 240u * 320u * 4u);
    for (int y = 40 + i * 20; y < 120 + i * 20; ++y) {
      for (int x = 60 + i * 24; x < 160 + i * 24; ++x) {
        uint8_t* px = data + (static_cast<size_t>(y) * 320u + static_cast<size_t>(x)) * 4u;
        px[0] = 250; px[1] = 250; px[2] = 250; px[3] = 255;
      }
    }
    CHECK(runner.add_input(0, std::move(pkt).At((i + 1) * 33333)).ok(), "add_input failed");
    CHECK(runner.process((i + 1) * 33333).ok(), "process failed");

    auto metrics_pkt = runner.try_next(0);
    auto overlay_pkt = runner.try_next(1);
    CHECK(metrics_pkt.has_value(), "missing metrics_json output");
    CHECK(overlay_pkt.has_value(), "missing edge_rgba output");

    const char* s = nullptr;
    CHECK(metrics_pkt->AsStr(&s) && s != nullptr && std::strlen(s) > 20,
          "metrics_json is not a valid string");
    LMFlowBuffer out_buf{};
    CHECK(overlay_pkt->AsBuffer(&out_buf) && out_buf.ndim == 3 &&
              out_buf.shape[0] == 240 && out_buf.shape[1] == 320 && out_buf.shape[2] == 4,
          "edge_rgba shape mismatch");
  }

  CHECK(runner.end_run().ok(), "end_run failed");
  CHECK(runner.shutdown().ok(), "shutdown failed");
  std::printf("[PASS] KernelRunner CameraVisionKernel contract + motion/edge output\n");
  return 0;
}

int RunEngineLifecycleAndBackpressureTests(const std::string& graph_yaml) {
  std::string err;
  auto engine = lmflow_camerax::VisionEngine::Create(graph_yaml, &err);
  CHECK(engine != nullptr, err.c_str());

  std::atomic<uint64_t> released{0};
  uint64_t adopted_total = 0;
  int64_t peak_leases = 0;

  // Test 1: 3 consecutive pause/resume sessions via lmflow_graph_reset().
  for (int session = 1; session <= 3; ++session) {
    if (session > 1) {
      CHECK(engine->Resume(&err), err.c_str());
    }
    uint64_t got_metrics = 0;
    uint64_t got_overlays = 0;
    for (int f = 0; f < 15; ++f) {
      auto* frame = new SyntheticFrame();
      frame->active_leases = engine->active_leases();
      frame->total_released = &released;
      PaintMovingScene(*frame, session * 100 + f);
      LMFlowBuffer buf = BufferForFrame(*frame);
      frame->active_leases->fetch_add(1, std::memory_order_acq_rel);
      const auto st = engine->SubmitZeroCopyFrame(
          buf, static_cast<int64_t>(f + 1) * 33333, ReleaseSyntheticFrame, frame);
      CHECK(st != lmflow_camerax::SubmitStatus::kNotAdopted, "unexpected kNotAdopted");
      ++adopted_total;
      peak_leases = std::max(peak_leases, engine->active_leases()->load(std::memory_order_acquire));

      std::this_thread::sleep_for(std::chrono::milliseconds(4));
      auto polled = engine->PollLatest();
      if (polled.has_metrics) ++got_metrics;
      if (polled.has_overlay) ++got_overlays;
    }

    CHECK(engine->Pause(2000), "Pause() timed out");
    CHECK(engine->active_leases()->load(std::memory_order_acquire) == 0,
          "Zero-copy lease leaked after Pause()");
    CHECK(released.load(std::memory_order_acquire) == adopted_total,
          "Release callback count != adopted frame count");
    CHECK(got_metrics > 0 && got_overlays > 0, "Expected live metrics & overlay outputs");
    CHECK(engine->SnapshotStats().session_count == static_cast<uint64_t>(session),
          "session_count mismatch across Graph::reset()");
  }
  std::printf("[PASS] Multi-session Graph::reset() + zero-copy lease parity (3 sessions, peak_leases=%lld)\n",
              static_cast<long long>(peak_leases));

  // Test 2: Burst backpressure test — submit 120 frames with zero sleep; must never block or leak.
  CHECK(engine->Resume(&err), err.c_str());
  const auto burst_t0 = std::chrono::steady_clock::now();
  uint64_t burst_accepted = 0;
  uint64_t burst_dropped = 0;
  for (int f = 0; f < 120; ++f) {
    auto* frame = new SyntheticFrame();
    frame->active_leases = engine->active_leases();
    frame->total_released = &released;
    PaintMovingScene(*frame, f);
    LMFlowBuffer buf = BufferForFrame(*frame);
    frame->active_leases->fetch_add(1, std::memory_order_acq_rel);
    const auto st = engine->SubmitZeroCopyFrame(
        buf, static_cast<int64_t>(f + 1) * 1000, ReleaseSyntheticFrame, frame);
    CHECK(st != lmflow_camerax::SubmitStatus::kNotAdopted, "burst returned kNotAdopted");
    ++adopted_total;
    if (st == lmflow_camerax::SubmitStatus::kAccepted) ++burst_accepted;
    else ++burst_dropped;
  }
  const auto burst_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now() - burst_t0).count();

  CHECK(engine->Pause(2000), "Pause() after burst failed");
  CHECK(engine->active_leases()->load(std::memory_order_acquire) == 0,
        "Lease leaked after burst backpressure");
  CHECK(released.load(std::memory_order_acquire) == adopted_total,
        "Released count mismatch after burst");
  CHECK(burst_accepted > 0, "No frames accepted during burst");
  std::printf("[PASS] Bounded backpressure burst (120 frames in %lld ms, accepted=%llu, ingress_dropped=%llu, active_leases=0)\n",
              static_cast<long long>(burst_ms),
              static_cast<unsigned long long>(burst_accepted),
              static_cast<unsigned long long>(burst_dropped));
  return 0;
}

int RunLiveControlPlaneZeroDropTests(const std::string& graph_yaml) {
  std::string err;
  auto engine = lmflow_camerax::VisionEngine::Create(graph_yaml, &err);
  CHECK(engine != nullptr, err.c_str());

  std::atomic<uint64_t> released{0};
  uint64_t adopted = 0;
  uint64_t seen_thr_96 = 0;
  uint64_t seen_resized_160x120 = 0;
  uint64_t seen_overlay_disabled = 0;
  constexpr int kTotalFrames = 36;

  for (int f = 1; f <= kTotalFrames; ++f) {
    if (f == 10) {
      uint64_t ver = 0;
      CHECK(engine->UpdateNodeOptions("analyze", R"JSON({"edge_threshold":96,"overlay_alpha":220})JSON",
                                      LMFLOW_OPTIONS_MERGE_PATCH, LMFLOW_TS_UNSET, &ver, &err),
            err.c_str());
      CHECK(ver == 1, "expected analyze options version 1");
    } else if (f == 18) {
      // Invalid threshold triggers atomic rollback inside OnOptionsUpdated; must drop 0 frames!
      CHECK(engine->UpdateNodeOptions("analyze", R"JSON({"edge_threshold":999})JSON",
                                      LMFLOW_OPTIONS_MERGE_PATCH, LMFLOW_TS_UNSET, nullptr, &err),
            err.c_str());
    } else if (f == 24) {
      CHECK(engine->UpdateNodeOptions("preprocess", R"JSON({"width":160,"height":120})JSON",
                                      LMFLOW_OPTIONS_MERGE_PATCH, LMFLOW_TS_UNSET, nullptr, &err),
            err.c_str());
      CHECK(engine->UpdateNodeOptions("analyze", R"JSON({"enable_overlay":false})JSON",
                                      LMFLOW_OPTIONS_MERGE_PATCH, LMFLOW_TS_UNSET, nullptr, &err),
            err.c_str());
    }

    auto* frame = new SyntheticFrame();
    frame->active_leases = engine->active_leases();
    frame->total_released = &released;
    PaintMovingScene(*frame, f);
    LMFlowBuffer buf = BufferForFrame(*frame);
    frame->active_leases->fetch_add(1, std::memory_order_acq_rel);
    const auto st = engine->SubmitZeroCopyFrame(
        buf, static_cast<int64_t>(f) * 33333, ReleaseSyntheticFrame, frame);
    CHECK(st == lmflow_camerax::SubmitStatus::kAccepted,
          "live control-plane paced frame must be accepted with zero drops");
    ++adopted;

    // Wait for this frame's metrics & overlay to complete so poller never drops either.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    bool got_frame = false;
    while (std::chrono::steady_clock::now() < deadline) {
      auto polled = engine->PollLatest();
      if (polled.has_metrics) {
        if (polled.metrics_json.find("\"edge_threshold\":96") != std::string::npos) {
          ++seen_thr_96;
        }
        if (polled.metrics_json.find("\"width\":160,\"height\":120") != std::string::npos) {
          ++seen_resized_160x120;
        }
        if (polled.metrics_json.find("\"enable_overlay\":false") != std::string::npos) {
          ++seen_overlay_disabled;
        }
        got_frame = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(got_frame, "timed out waiting for frame metrics during live option switch");
  }

  const auto stats = engine->SnapshotStats();
  CHECK(engine->Pause(2000), "Pause after live control plane test failed");
  CHECK(engine->active_leases()->load(std::memory_order_acquire) == 0, "Lease leaked");
  CHECK(released.load(std::memory_order_acquire) == adopted, "Released count mismatch");
  CHECK(stats.ingress_drops == 0, "Zero dropped frames violated at ingress");
  CHECK(stats.analyze_processed == kTotalFrames, "Every submitted frame must be processed");
  CHECK(seen_thr_96 > 0 && seen_resized_160x120 > 0 && seen_overlay_disabled > 0,
        "Expected live threshold, resize dimensions, and overlay toggle to take effect");

  std::string committed_json;
  uint64_t committed_ver = 0;
  CHECK(engine->NodeOptionsJson("analyze", &committed_json, &committed_ver, &err), err.c_str());
  CHECK(committed_json.find("\"edge_threshold\":96") != std::string::npos,
        "Invalid edge_threshold=999 must have rolled back to 96");

  std::printf("[PASS] Android CameraX live zero-downtime control plane (%d/%d frames processed, 0 drops, active_leases=0, v%llu)\n",
              kTotalFrames, kTotalFrames, static_cast<unsigned long long>(committed_ver));
  return 0;
}

int RunBenchmark(const std::string& graph_yaml, int frames) {
  std::string err;
  auto engine = lmflow_camerax::VisionEngine::Create(graph_yaml, &err);
  CHECK(engine != nullptr, err.c_str());

  // Pre-build 8 synthetic 640x480 padded frames and rotate through them to avoid
  // measuring test-harness allocation cost.
  constexpr int kPoolSize = 8;
  std::vector<std::vector<uint8_t>> pool(kPoolSize);
  const int width = 640;
  const int height = 480;
  const int row_stride = width * 4 + 64;
  for (int i = 0; i < kPoolSize; ++i) {
    SyntheticFrame tmp;
    tmp.width = width;
    tmp.height = height;
    tmp.row_stride = row_stride;
    PaintMovingScene(tmp, i * 5);
    pool[i] = std::move(tmp.bytes);
  }

  // Mode A: 30 FPS camera-paced real-time simulation (120 frames = 4 seconds, or scaled).
  const int paced_frames = std::min(frames, 90);
  std::vector<double> e2e_ms;
  e2e_ms.reserve(static_cast<size_t>(paced_frames));
  uint64_t paced_accepted = 0;
  uint64_t paced_dropped = 0;
  auto noop_release = +[](void* p) {
    auto* c = static_cast<std::atomic<int64_t>*>(p);
    c->fetch_sub(1, std::memory_order_acq_rel);
  };

  const auto paced_start = std::chrono::steady_clock::now();
  for (int i = 0; i < paced_frames; ++i) {
    const auto submit_t0 = std::chrono::steady_clock::now();
    LMFlowBuffer buf{};
    buf.data = pool[static_cast<size_t>(i % kPoolSize)].data();
    buf.ndim = 3;
    buf.shape[0] = height;
    buf.shape[1] = width;
    buf.shape[2] = 4;
    buf.strides[0] = row_stride;
    buf.strides[1] = 4;
    buf.strides[2] = 1;
    buf.dtype = LMFLOW_DTYPE_U8;
    buf.flags = LMFLOW_BUF_FLAG_READONLY;
    buf.device = LMFLOW_DEVICE_CPU;

    engine->active_leases()->fetch_add(1, std::memory_order_acq_rel);
    const auto st = engine->SubmitZeroCopyFrame(
        buf, static_cast<int64_t>(i + 1) * 33333, noop_release, engine->active_leases().get());
    if (st == lmflow_camerax::SubmitStatus::kAccepted) {
      ++paced_accepted;
      // Poll until the frame finishes (timeout 25 ms so we never break 30 FPS cadence).
      const auto deadline = submit_t0 + std::chrono::milliseconds(25);
      while (std::chrono::steady_clock::now() < deadline) {
        auto polled = engine->PollLatest();
        if (polled.has_overlay) {
          const double lat_ms = std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - submit_t0).count();
          e2e_ms.push_back(lat_ms);
          break;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(150));
      }
    } else {
      ++paced_dropped;
    }

    const auto next_tick = paced_start + std::chrono::microseconds(static_cast<int64_t>(i + 1) * 33333);
    std::this_thread::sleep_until(next_tick);
  }

  const auto stats_paced = engine->SnapshotStats();
  CHECK(stats_paced.preprocess_avg_us > 0.0 && stats_paced.analyze_avg_us > 0.0,
        "Expected non-zero per-node timing stats (requires stats: full in YAML)");
  CHECK(engine->Pause(2000), "Pause after paced bench failed");
  CHECK(engine->active_leases()->load() == 0, "Lease leaked after paced bench");

  // Mode B: Uncapped steady-state throughput (wait for each frame so we measure max pipeline FPS).
  CHECK(engine->Resume(&err), err.c_str());
  const auto uncap_t0 = std::chrono::steady_clock::now();
  uint64_t uncap_completed = 0;
  for (int i = 0; i < frames; ++i) {
    LMFlowBuffer buf{};
    buf.data = pool[static_cast<size_t>(i % kPoolSize)].data();
    buf.ndim = 3;
    buf.shape[0] = height;
    buf.shape[1] = width;
    buf.shape[2] = 4;
    buf.strides[0] = row_stride;
    buf.strides[1] = 4;
    buf.strides[2] = 1;
    buf.dtype = LMFLOW_DTYPE_U8;
    buf.flags = LMFLOW_BUF_FLAG_READONLY;
    buf.device = LMFLOW_DEVICE_CPU;

    engine->active_leases()->fetch_add(1, std::memory_order_acq_rel);
    const auto st = engine->SubmitZeroCopyFrame(
        buf, static_cast<int64_t>(i + 1) * 1000, noop_release, engine->active_leases().get());
    if (st == lmflow_camerax::SubmitStatus::kAccepted) {
      while (true) {
        auto polled = engine->PollLatest();
        if (polled.has_overlay) {
          ++uncap_completed;
          break;
        }
        std::this_thread::yield();
      }
    }
  }
  const double uncap_sec = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - uncap_t0).count();
  const auto stats_uncap = engine->SnapshotStats();
  CHECK(engine->Pause(2000), "Pause after uncapped bench failed");
  CHECK(engine->active_leases()->load() == 0, "Lease leaked after uncapped bench");

  std::sort(e2e_ms.begin(), e2e_ms.end());
  auto pct = [&](double p) -> double {
    if (e2e_ms.empty()) return 0.0;
    const size_t idx = std::min(
        e2e_ms.size() - 1,
        static_cast<size_t>(std::floor(p * static_cast<double>(e2e_ms.size() - 1))));
    return e2e_ms[idx];
  };
  const long vm_hwm_kb = ReadVmHwmKb();

  std::printf("=== LMFlow Android CameraX Pipeline Benchmark (640x480 RGBA padded -> 320x240 Sobel/Motion/ROI) ===\n");
  std::printf("  30 FPS paced (%d frames): accepted=%llu, ingress_drops=%llu, e2e p50=%.2f ms, p95=%.2f ms\n",
              paced_frames,
              static_cast<unsigned long long>(paced_accepted),
              static_cast<unsigned long long>(paced_dropped),
              pct(0.50), pct(0.95));
  std::printf("    node stats (paced): preprocess avg=%.1f us (max=%lld us), analyze avg=%.1f us (max=%lld us)\n",
              stats_paced.preprocess_avg_us, static_cast<long long>(stats_paced.preprocess_max_us),
              stats_paced.analyze_avg_us, static_cast<long long>(stats_paced.analyze_max_us));
  std::printf("  Uncapped throughput (%llu frames in %.3f s): %.1f FPS\n",
              static_cast<unsigned long long>(uncap_completed), uncap_sec,
              uncap_sec > 0.0 ? static_cast<double>(uncap_completed) / uncap_sec : 0.0);
  std::printf("    node stats (uncapped): preprocess avg=%.1f us (max=%lld us), analyze avg=%.1f us (max=%lld us)\n",
              stats_uncap.preprocess_avg_us, static_cast<long long>(stats_uncap.preprocess_max_us),
              stats_uncap.analyze_avg_us, static_cast<long long>(stats_uncap.analyze_max_us));
  if (vm_hwm_kb > 0) {
    std::printf("  Peak RSS (VmHWM): %.2f MiB\n", static_cast<double>(vm_hwm_kb) / 1024.0);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  lmflow::InstallPlatformLogSink();

  bool run_test = false;
  bool run_bench = false;
  int bench_frames = 300;
  std::string graph_yaml = kDefaultGraphYaml;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--test") == 0) {
      run_test = true;
    } else if (std::strcmp(argv[i], "--bench") == 0) {
      run_bench = true;
    } else if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
      bench_frames = std::max(10, std::atoi(argv[++i]));
    } else if (std::strcmp(argv[i], "--yaml") == 0 && i + 1 < argc) {
      std::ifstream f(argv[++i]);
      if (!f) {
        std::fprintf(stderr, "Failed to open YAML file: %s\n", argv[i]);
        return 2;
      }
      graph_yaml.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
  }
  if (!run_test && !run_bench) {
    run_test = true;
    run_bench = true;
  }

  if (run_test) {
    if (int rc = RunKernelRunnerUnitTest(); rc != 0) return rc;
    if (int rc = RunEngineLifecycleAndBackpressureTests(graph_yaml); rc != 0) return rc;
    if (int rc = RunLiveControlPlaneZeroDropTests(graph_yaml); rc != 0) return rc;
  }
  if (run_bench) {
    if (int rc = RunBenchmark(graph_yaml, bench_frames); rc != 0) return rc;
  }
  return 0;
}
