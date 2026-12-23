// gpu_buffer_bench.cc — Steady-state LMFlowGpuBuffer zero-copy vs CPU LMFlowBuffer bounce benchmark.
//
// Compares two steady-state streaming vision inference pipelines running identical GPU
// preprocessing (fused U8 RGB8 -> bilinear resize + normalize + NCHW F32 VkToTensor) and
// consumer compute kernels on the same Vulkan device:
//
//   1. gpu_zero_copy:
//      VkUpload (1080p U8 RGB8) -> VkToTensor (resize+norm NCHW f32) -> VkExportGpuBuffer
//      -> VkImportGpuBuffer (same-VkDevice zero-copy VkBuffer borrow + timeline sync, 0 copy)
//      -> VkAffine (simulated GPU inference consumer) -> VkSyncSummary (timeline wait only)
//
//   2. cpu_bounce:
//      VkUpload (1080p U8 RGB8) -> VkToTensor (resize+norm NCHW f32)
//      -> VkDownload (GPU->CPU) -> VkUpload (CPU->GPU)
//      -> VkAffine (same GPU inference consumer) -> VkSyncSummary
//
// Set LMFLOW_VK_FORCE_STAGING=1 to treat GPU buffers as device-only (forcing staging
// transfers on unified-memory devices, modeling discrete PCIe GPU host-bounce cost).
//
// Usage:
//   lmflow_vulkan_gpu_buffer_bench [--json] [--warmup N] [--iters N]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <lmflow/flow.hpp>
#include <lmflow/gpu_buffer.hpp>
#include <lmflow/vulkan.hpp>

namespace {

using Clock = std::chrono::steady_clock;

/// Terminal kernel that waits for GPU completion via timeline semaphore and emits
/// a compact 2-float summary, mirroring an inference node returning detections/logits
/// rather than downloading the full image tensor to CPU memory.
class VkSyncSummaryKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSet<lmflow::vk::Image>(0);
    c.OutputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    lmflow::Packet in = cc.TakeInput(0);
    const lmflow::vk::Image* img = in.TryGet<lmflow::vk::Image>();
    if (!img || !img->valid()) {
      return cc.Fail("VkSyncSummary expects a valid vk::Image");
    }
    img->context()->WaitTimeline(img->ready());
    int64_t total = 1;
    for (int i = 0; i < img->ndim(); ++i) total *= img->shape(i);

    float probe[2] = {0.0f, 0.0f};
    if (cc.OptionBool("verify_sample", false) && total > 0) {
      lmflow::Packet dl = lmflow::vk::Download(*img);
      LMFlowBuffer buf{};
      if (dl.AsBuffer(&buf) && buf.data != nullptr) {
        const auto* data = static_cast<const float*>(buf.data);
        probe[0] = data[0];
        probe[1] = data[total - 1];
      }
    } else {
      probe[0] = static_cast<float>(total);
      probe[1] = static_cast<float>(img->byte_size());
    }

    LMFlowBuffer view{};
    view.data = probe;
    view.dtype = LMFLOW_DTYPE_F32;
    view.ndim = 1;
    view.shape[0] = 2;
    view.strides[0] = sizeof(float);
    view.device = LMFLOW_DEVICE_CPU;
    cc.Emit(0, lmflow::Packet::Adopt(lmflow_packet_from_buffer(&view, in.Timestamp())));
    return lmflow::Status::Ok();
  }
};

LMFLOW_REGISTER_KERNEL_AS(VkSyncSummaryKernel, "VkSyncSummary")

struct Workload {
  const char* label;
  int64_t in_h;
  int64_t in_w;
  int64_t out_h;
  int64_t out_w;
  int default_iters;
};

struct TimingStats {
  std::string name;
  int iterations = 0;
  double total_seconds = 0.0;
  double mean_ms = 0.0;
  double p50_ms = 0.0;
  double p95_ms = 0.0;
  double fps = 0.0;
  double tensor_bytes = 0.0;
};

double Percentile(std::vector<double> sorted_ms, double q) {
  if (sorted_ms.empty()) return 0.0;
  std::sort(sorted_ms.begin(), sorted_ms.end());
  const double idx = q * static_cast<double>(sorted_ms.size() - 1);
  const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
  const std::size_t hi = std::min(lo + 1, sorted_ms.size() - 1);
  const double frac = idx - static_cast<double>(lo);
  return sorted_ms[lo] * (1.0 - frac) + sorted_ms[hi] * frac;
}

std::string ZeroCopyGraphYaml(int64_t out_h, int64_t out_w, bool verify_sample) {
  char buf[2048];
  std::snprintf(
      buf, sizeof buf,
      "executors:\n"
      "  - { name: gpu, type: ThreadPoolExecutor, num_threads: 1 }\n"
      "nodes:\n"
      "  - { name: up, kernel: VkUpload, executor: gpu, input_ports: [in], output_ports: [v0] }\n"
      "  - { name: tt, kernel: VkToTensor, executor: gpu, input_ports: [v0], output_ports: [v1], "
      "options: { width: %lld, height: %lld, layout: nchw, scale: 0.00392156862745098, "
      "mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225] } }\n"
      "  - { name: exp, kernel: VkExportGpuBuffer, executor: gpu, input_ports: [v1], "
      "output_ports: [gbuf], options: { layout: nchw, format: tensor } }\n"
      "  - { name: imp, kernel: VkImportGpuBuffer, executor: gpu, input_ports: [gbuf], "
      "output_ports: [v2] }\n"
      "  - { name: consume, kernel: VkAffine, executor: gpu, input_ports: [v2], "
      "output_ports: [v3], options: { scale: 1.0, shift: 0.0 } }\n"
      "  - { name: sync, kernel: VkSyncSummary, executor: gpu, input_ports: [v3], "
      "output_ports: [out], options: { verify_sample: %s } }\n"
      "input_ports: [in]\n"
      "output_ports: [out]\n",
      static_cast<long long>(out_w), static_cast<long long>(out_h),
      verify_sample ? "true" : "false");
  return buf;
}

std::string CpuBounceGraphYaml(int64_t out_h, int64_t out_w, bool verify_sample) {
  char buf[2048];
  std::snprintf(
      buf, sizeof buf,
      "executors:\n"
      "  - { name: gpu, type: ThreadPoolExecutor, num_threads: 1 }\n"
      "nodes:\n"
      "  - { name: up, kernel: VkUpload, executor: gpu, input_ports: [in], output_ports: [v0] }\n"
      "  - { name: tt, kernel: VkToTensor, executor: gpu, input_ports: [v0], output_ports: [v1], "
      "options: { width: %lld, height: %lld, layout: nchw, scale: 0.00392156862745098, "
      "mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225] } }\n"
      "  - { name: dl, kernel: VkDownload, executor: gpu, input_ports: [v1], output_ports: [cpu] }\n"
      "  - { name: up2, kernel: VkUpload, executor: gpu, input_ports: [cpu], output_ports: [v2] }\n"
      "  - { name: consume, kernel: VkAffine, executor: gpu, input_ports: [v2], "
      "output_ports: [v3], options: { scale: 1.0, shift: 0.0 } }\n"
      "  - { name: sync, kernel: VkSyncSummary, executor: gpu, input_ports: [v3], "
      "output_ports: [out], options: { verify_sample: %s } }\n"
      "input_ports: [in]\n"
      "output_ports: [out]\n",
      static_cast<long long>(out_w), static_cast<long long>(out_h),
      verify_sample ? "true" : "false");
  return buf;
}

std::pair<float, float> VerifyFrame(const std::string& yaml,
                                    const std::vector<uint8_t>& input,
                                    const int64_t shape[3]) {
  lmflow::Graph g = lmflow::Graph::from_yaml(yaml.c_str());
  lmflow::Poller poller = g.add_poller("out");
  if (!g.start().ok()) throw std::runtime_error(g.last_error());
  lmflow::Input feed = g.input("in");

  LMFlowBuffer view{};
  view.data = const_cast<uint8_t*>(input.data());
  view.dtype = LMFLOW_DTYPE_U8;
  view.ndim = 3;
  view.shape[0] = shape[0];
  view.shape[1] = shape[1];
  view.shape[2] = shape[2];
  view.strides[2] = 1;
  view.strides[1] = shape[2];
  view.strides[0] = shape[1] * shape[2];
  view.device = LMFLOW_DEVICE_CPU;

  feed.send(lmflow::Packet::Adopt(lmflow_packet_from_buffer(&view, 0)));
  feed.close();
  float a = 0.0f, b = 0.0f;
  if (auto pkt = poller.next()) {
    LMFlowBuffer out{};
    if (pkt->AsBuffer(&out) && out.data) {
      const auto* p = static_cast<const float*>(out.data);
      a = p[0];
      b = p[1];
    }
  }
  g.wait_done();
  return {a, b};
}

TimingStats RunSteadyState(const std::string& name, const std::string& yaml,
                           const std::vector<uint8_t>& input, const int64_t shape[3],
                           double tensor_bytes, int warmup, int iters) {
  lmflow::Graph g = lmflow::Graph::from_yaml(yaml.c_str());
  lmflow::Poller poller = g.add_poller("out");
  if (!g.start().ok()) throw std::runtime_error(g.last_error());
  lmflow::Input feed = g.input("in");

  LMFlowBuffer view{};
  view.data = const_cast<uint8_t*>(input.data());
  view.dtype = LMFLOW_DTYPE_U8;
  view.ndim = 3;
  view.shape[0] = shape[0];
  view.shape[1] = shape[1];
  view.shape[2] = shape[2];
  view.strides[2] = 1;
  view.strides[1] = shape[2];
  view.strides[0] = shape[1] * shape[2];
  view.device = LMFLOW_DEVICE_CPU;

  int64_t ts = 0;
  for (int i = 0; i < warmup; ++i) {
    feed.send(lmflow::Packet::Adopt(lmflow_packet_from_buffer(&view, ++ts)));
    auto pkt = poller.next();
    if (!pkt) throw std::runtime_error("warmup frame missing output");
  }

  std::vector<double> frame_ms;
  frame_ms.reserve(static_cast<std::size_t>(iters));
  const auto t_start = Clock::now();
  for (int i = 0; i < iters; ++i) {
    const auto f0 = Clock::now();
    feed.send(lmflow::Packet::Adopt(lmflow_packet_from_buffer(&view, ++ts)));
    auto pkt = poller.next();
    const auto f1 = Clock::now();
    if (!pkt) throw std::runtime_error("measured frame missing output");
    frame_ms.push_back(std::chrono::duration<double, std::milli>(f1 - f0).count());
  }
  const auto t_end = Clock::now();
  feed.close();
  g.wait_done();

  TimingStats st;
  st.name = name;
  st.iterations = iters;
  st.total_seconds = std::chrono::duration<double>(t_end - t_start).count();
  st.mean_ms = (st.total_seconds * 1000.0) / static_cast<double>(iters);
  st.p50_ms = Percentile(frame_ms, 0.50);
  st.p95_ms = Percentile(frame_ms, 0.95);
  st.fps = static_cast<double>(iters) / st.total_seconds;
  st.tensor_bytes = tensor_bytes;
  return st;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    bool json = false;
    int warmup = 8;
    int iters_override = 0;
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--json") {
        json = true;
      } else if (arg == "--warmup" && i + 1 < argc) {
        warmup = std::max(1, std::atoi(argv[++i]));
      } else if (arg == "--iters" && i + 1 < argc) {
        iters_override = std::max(1, std::atoi(argv[++i]));
      }
    }

    const auto ctx = lmflow::vk::Context::Shared();
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx->physical_device(), &props);
    const bool software = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU);
    const char* staging_env = std::getenv("LMFLOW_VK_FORCE_STAGING");
    const bool force_staging = (staging_env != nullptr && staging_env[0] != '\0' &&
                                std::string(staging_env) != "0");

    const Workload workloads[] = {
        {"1080p_to_224_vit", 1080, 1920, 224, 224, 50},
        {"1080p_to_640_yolo", 1080, 1920, 640, 640, 50},
        {"1080p_to_1024_seg", 1080, 1920, 1024, 1024, 40},
    };

    // Stabilize mobile GPU DVFS clocks before timing the first workload so cold-clock
    // transitions do not skew whichever graph executes first.
    if (!software) {
      const int64_t warm_shape[3] = {1080, 1920, 3};
      std::vector<uint8_t> warm_in(static_cast<std::size_t>(1080 * 1920 * 3), 0x5A);
      (void)RunSteadyState("dvfs_warmup", ZeroCopyGraphYaml(640, 640, false), warm_in, warm_shape,
                           640.0 * 640.0 * 3.0 * 4.0, 2, 12);
    }

    struct PairResult {
      std::string label;
      double tensor_mib = 0.0;
      TimingStats zero_copy;
      TimingStats cpu_bounce;
    };
    std::vector<PairResult> pairs;

    for (const Workload& w : workloads) {
      const int iters = iters_override > 0 ? iters_override : w.default_iters;
      const int64_t in_shape[3] = {w.in_h, w.in_w, 3};
      std::vector<uint8_t> input(static_cast<std::size_t>(w.in_h * w.in_w * 3));
      for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<uint8_t>((i * 37 + 13) & 0xFF);
      }
      const double tensor_bytes =
          static_cast<double>(w.out_h * w.out_w * 3) * static_cast<double>(sizeof(float));

      // Verify numerical equivalence first.
      const auto ref_zc = VerifyFrame(ZeroCopyGraphYaml(w.out_h, w.out_w, true), input, in_shape);
      const auto ref_cb = VerifyFrame(CpuBounceGraphYaml(w.out_h, w.out_w, true), input, in_shape);
      if (std::fabs(ref_zc.first - ref_cb.first) > 1e-4f ||
          std::fabs(ref_zc.second - ref_cb.second) > 1e-4f) {
        std::fprintf(stderr, "gpu_buffer_bench: output mismatch on %s (%g/%g vs %g/%g)\n",
                     w.label, ref_zc.first, ref_zc.second, ref_cb.first, ref_cb.second);
        return EXIT_FAILURE;
      }

      PairResult pr;
      pr.label = w.label;
      pr.tensor_mib = tensor_bytes / (1024.0 * 1024.0);
      pr.zero_copy = RunSteadyState(std::string("gpu_zero_copy/") + w.label,
                                    ZeroCopyGraphYaml(w.out_h, w.out_w, false), input, in_shape,
                                    tensor_bytes, warmup, iters);
      pr.cpu_bounce = RunSteadyState(std::string("cpu_bounce/") + w.label,
                                     CpuBounceGraphYaml(w.out_h, w.out_w, false), input, in_shape,
                                     tensor_bytes, warmup, iters);
      pairs.push_back(std::move(pr));
    }

    if (json) {
      std::cout << "{\"device\":\"" << props.deviceName
                << "\",\"software\":" << (software ? "true" : "false")
                << ",\"unified_memory\":" << (ctx->unified_memory() ? "true" : "false")
                << ",\"force_staging\":" << (force_staging ? "true" : "false")
                << ",\"exportable_fd_mask\":" << ctx->exportable_external_memory_types()
                << ",\"importable_fd_mask\":" << ctx->importable_external_memory_types()
                << ",\"workloads\":[";
      for (std::size_t i = 0; i < pairs.size(); ++i) {
        const auto& p = pairs[i];
        const double delta_pct =
            (p.zero_copy.mean_ms - p.cpu_bounce.mean_ms) / p.cpu_bounce.mean_ms * 100.0;
        const double saved_gbps =
            (2.0 * p.zero_copy.tensor_bytes * p.zero_copy.fps) / 1e9;
        if (i != 0) std::cout << ',';
        std::cout << "{\"label\":\"" << p.label << "\",\"tensor_mib\":" << p.tensor_mib
                  << ",\"zero_copy\":{\"iters\":" << p.zero_copy.iterations
                  << ",\"mean_ms\":" << p.zero_copy.mean_ms
                  << ",\"p50_ms\":" << p.zero_copy.p50_ms
                  << ",\"p95_ms\":" << p.zero_copy.p95_ms
                  << ",\"fps\":" << p.zero_copy.fps << "}"
                  << ",\"cpu_bounce\":{\"iters\":" << p.cpu_bounce.iterations
                  << ",\"mean_ms\":" << p.cpu_bounce.mean_ms
                  << ",\"p50_ms\":" << p.cpu_bounce.p50_ms
                  << ",\"p95_ms\":" << p.cpu_bounce.p95_ms
                  << ",\"fps\":" << p.cpu_bounce.fps << "}"
                  << ",\"latency_delta_pct\":" << delta_pct
                  << ",\"saved_copy_gbps\":" << saved_gbps << "}";
      }
      std::cout << "]}" << std::endl;
    } else {
      std::printf("device: %s  (unified=%s, force_staging=%s, export_fd=0x%x, import_fd=0x%x)%s\n",
                  props.deviceName, ctx->unified_memory() ? "yes" : "no",
                  force_staging ? "yes" : "no", ctx->exportable_external_memory_types(),
                  ctx->importable_external_memory_types(),
                  software ? "  [software]" : "");
      std::printf("%-20s %8s %10s %10s %10s %8s %9s\n",
                  "workload", "tensorMB", "zc_ms", "bounce_ms", "delta", "zc_fps", "savedGB/s");
      for (const auto& p : pairs) {
        const double delta_pct =
            (p.zero_copy.mean_ms - p.cpu_bounce.mean_ms) / p.cpu_bounce.mean_ms * 100.0;
        const double saved_gbps =
            (2.0 * p.zero_copy.tensor_bytes * p.zero_copy.fps) / 1e9;
        std::printf("%-20s %8.2f %10.3f %10.3f %+9.1f%% %8.1f %9.2f\n",
                    p.label.c_str(), p.tensor_mib, p.zero_copy.mean_ms, p.cpu_bounce.mean_ms,
                    delta_pct, p.zero_copy.fps, saved_gbps);
        std::printf("  p50/p95 ms: zero_copy=%.3f/%.3f  cpu_bounce=%.3f/%.3f  (bounce_fps=%.1f)\n",
                    p.zero_copy.p50_ms, p.zero_copy.p95_ms,
                    p.cpu_bounce.p50_ms, p.cpu_bounce.p95_ms, p.cpu_bounce.fps);
      }
    }
    return EXIT_SUCCESS;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "gpu_buffer_bench failed: %s\n", e.what());
    return EXIT_FAILURE;
  }
}
