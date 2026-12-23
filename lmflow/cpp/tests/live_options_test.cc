#include "lmflow/flow.hpp"
#include "lmflow/plugin.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace {

void Require(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error(msg);
}

// Simulated Android YOLOv8n detection kernel with live confidence_threshold and
// nms_iou updates via Core ABI v6 OnOptionsUpdated hook.
class YoloV8nSimDetectorKernel final : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
    c.OutputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
  }

  lmflow::Status Initialize(lmflow::Context& cc) override {
    return LoadOptions(cc);
  }

  lmflow::Status OnOptionsUpdated(lmflow::Context& cc) override {
    Require(in_process_.load(std::memory_order_acquire) == 0,
            "OnOptionsUpdated overlapped with Process()");
    in_hook_.fetch_add(1, std::memory_order_acq_rel);
    auto st = LoadOptions(cc);
    in_hook_.fetch_sub(1, std::memory_order_acq_rel);
    return st;
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    Require(in_hook_.load(std::memory_order_acquire) == 0,
            "Process() overlapped with OnOptionsUpdated()");
    in_process_.fetch_add(1, std::memory_order_acq_rel);

    LMFlowBuffer buf{};
    if (!cc.Input(0).AsBuffer(&buf) || buf.ndim != 3 || buf.dtype != LMFLOW_DTYPE_U8) {
      in_process_.fetch_sub(1, std::memory_order_acq_rel);
      return cc.Fail("YoloV8nSimDetector expects HxWxC u8 buffer");
    }

    const auto* px = static_cast<const uint8_t*>(buf.data);
    const double score = static_cast<double>(px[0]) / 255.0;
    const double thr = confidence_threshold_.load(std::memory_order_acquire);
    const int64_t detected = (score >= thr) ? 1 : 0;

    lmflow::Packet out = cc.Input(0).Clone();
    out.SetMetadata("yolo.score", score);
    out.SetMetadata("yolo.threshold", thr);
    out.SetMetadata("yolo.detected", detected);
    out.SetMetadata("yolo.roi_w", buf.shape[1]);
    out.SetMetadata("yolo.roi_h", buf.shape[0]);
    out.SetMetadata("yolo.options_version", static_cast<int64_t>(cc.OptionsVersion()));
    cc.Emit(0, std::move(out).At(cc.InputTimestamp()));

    in_process_.fetch_sub(1, std::memory_order_acq_rel);
    return lmflow::Status::Ok();
  }

 private:
  lmflow::Status LoadOptions(lmflow::Context& cc) {
    const double next_thr = cc.OptionF64("confidence_threshold", 0.5);
    const double next_iou = cc.OptionF64("nms_iou", 0.45);
    if (next_thr < 0.0 || next_thr > 1.0) {
      return cc.Fail("confidence_threshold must be in [0.0, 1.0]");
    }
    if (next_iou <= 0.0 || next_iou > 1.0) {
      return cc.Fail("nms_iou must be in (0.0, 1.0]");
    }
    confidence_threshold_.store(next_thr, std::memory_order_release);
    nms_iou_.store(next_iou, std::memory_order_release);
    return lmflow::Status::Ok();
  }

  std::atomic<double> confidence_threshold_{0.5};
  std::atomic<double> nms_iou_{0.45};
  std::atomic<int> in_process_{0};
  std::atomic<int> in_hook_{0};
};

LMFLOW_REGISTER_KERNEL_AS(YoloV8nSimDetectorKernel, "YoloV8nSimDetector");

lmflow::Packet MakeSyntheticImage(int h, int w, uint8_t left_val, uint8_t right_val, int64_t ts) {
  const int64_t shape[3] = {h, w, 3};
  LMFlowBuffer buf{};
  lmflow::Packet pkt = lmflow::Packet::NewBuffer(3, shape, LMFLOW_DTYPE_U8, &buf);
  Require(!pkt.IsEmpty(), "NewBuffer failed");
  auto* p = static_cast<uint8_t*>(buf.data);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const uint8_t v = (x < w / 2) ? left_val : right_val;
      const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
      p[idx + 0] = v;
      p[idx + 1] = v;
      p[idx + 2] = v;
    }
  }
  return std::move(pkt).At(ts);
}

void TestBuiltinCxxKernelsAndRollback() {
  const char* yaml = R"YAML(
nodes:
  - name: crop
    kernel: CropKernel
    input_ports: [img]
    output_ports: [cropped]
    options:
      x: 0
      y: 0
      width: 4
      height: 4
  - name: scale
    kernel: ScaleKernel
    input_ports: [num]
    output_ports: [scaled]
    options:
      factor: 2
  - name: filter
    kernel: FilterKernel
    input_ports: [scaled]
    output_ports: [filtered]
    options:
      threshold: 10
input_ports: [img, num]
output_ports: [cropped, filtered]
)YAML";

  lmflow::Graph g;
  Require(g.init_from_yaml(yaml).ok(), "init_from_yaml failed");
  auto img_in = g.input("img");
  auto num_in = g.input("num");
  auto crop_out = g.add_poller("cropped");
  auto filt_out = g.add_poller("filtered");
  Require(g.start().ok(), "start failed");

  Require(img_in.send(MakeSyntheticImage(8, 8, 50, 200, 1)).ok(), "send img 1");
  Require(num_in.send(lmflow::Packet::FromI64(5).At(1)).ok(), "send num 1");
  auto c1 = crop_out.next();
  auto f1 = filt_out.next();
  Require(c1.has_value() && f1.has_value(), "expected frame 1 outputs");
  LMFlowBuffer b1{};
  Require(c1->AsBuffer(&b1) && b1.shape[0] == 4 && b1.shape[1] == 4, "crop 1 shape");
  Require(static_cast<const uint8_t*>(b1.data)[0] == 50, "crop 1 left ROI pixel");
  int64_t fv1 = 0;
  Require(f1->AsI64(&fv1) && fv1 == 10, "filter 1 value");

  uint64_t ver = 0;
  Require(g.update_node_options_ex("crop", R"({"width":-3})",
                                   LMFLOW_OPTIONS_MERGE_PATCH, 2, &ver).ok(),
          "enqueue bad crop width for rollback test");
  Require(g.update_node_options_ex("crop", R"({"x":4,"y":0,"width":4,"height":6})",
                                   LMFLOW_OPTIONS_MERGE_PATCH, 3, &ver).ok(),
          "enqueue valid ROI cutover at ts=3");
  Require(g.update_node_options("scale", R"({"factor":5})").ok(),
          "live update scale factor");
  Require(g.update_node_options("filter", R"({"threshold":20})").ok(),
          "live update filter threshold");

  Require(img_in.send(MakeSyntheticImage(8, 8, 50, 200, 2)).ok(), "send img 2");
  Require(num_in.send(lmflow::Packet::FromI64(5).At(2)).ok(), "send num 2");
  auto c2 = crop_out.next();
  auto f2 = filt_out.next();
  Require(c2.has_value() && f2.has_value(), "expected frame 2 outputs");
  LMFlowBuffer b2{};
  Require(c2->AsBuffer(&b2) && b2.shape[0] == 4 && b2.shape[1] == 4,
          "crop 2 must retain rolled-back 4x4 ROI");
  Require(static_cast<const uint8_t*>(b2.data)[0] == 50, "crop 2 rolled-back pixel");
  int64_t fv2 = 0;
  Require(f2->AsI64(&fv2) && fv2 == 25, "scale*5=25 >= 20");

  Require(img_in.send(MakeSyntheticImage(8, 8, 50, 200, 3)).ok(), "send img 3");
  auto c3 = crop_out.next();
  Require(c3.has_value(), "expected frame 3 output");
  LMFlowBuffer b3{};
  Require(c3->AsBuffer(&b3) && b3.shape[0] == 6 && b3.shape[1] == 4,
          "crop 3 must switch to 6x4 ROI at ts=3");
  Require(static_cast<const uint8_t*>(b3.data)[0] == 200, "crop 3 right ROI pixel");

  uint64_t crop_ver = 0;
  const std::string crop_json = g.node_options_json("crop", &crop_ver);
  Require(crop_ver >= 1 && crop_json.find("\"x\":4") != std::string::npos,
          "committed crop options JSON mismatch: " + crop_json);

  g.close_all_inputs();
  Require(g.wait_done().ok(), "wait_done");
  std::cout << "[PASS] Built-in C++ Crop/Scale/Filter live updates + rollback\n";
}

void TestKernelRunnerLiveOptions() {
  lmflow::KernelRunner runner("ScaleKernel", 1, 1);
  Require(runner.set_options_json(R"({"factor":3})").ok(), "set_options_json");
  Require(runner.initialize().ok(), "initialize");
  Require(runner.begin_run().ok(), "begin_run");
  Require(runner.options_version() == 0, "initial options_version must be 0");

  Require(runner.add_input(0, lmflow::Packet::FromI64(4).At(1)).ok(), "add_input 1");
  Require(runner.process(1).ok(), "process 1");
  auto o1 = runner.try_next(0);
  int64_t v = 0;
  Require(o1.has_value() && o1->AsI64(&v) && v == 12, "expected 12");

  uint64_t ver = 0;
  Require(runner.update_options_json(R"({"factor":7})", LMFLOW_OPTIONS_MERGE_PATCH, &ver).ok(),
          "runner.update_options_json");
  Require(ver == 1 && runner.options_version() == 1, "version must advance to 1");
  Require(runner.add_input(0, lmflow::Packet::FromI64(4).At(2)).ok(), "add_input 2");
  Require(runner.process(2).ok(), "process 2");
  auto o2 = runner.try_next(0);
  Require(o2.has_value() && o2->AsI64(&v) && v == 28, "expected 28");

  Require(runner.end_run().ok(), "end_run");
  Require(runner.shutdown().ok(), "shutdown");
  std::cout << "[PASS] C++ KernelRunner live update_options_json\n";
}

void TestYoloV8nZeroDropLiveControlPlane() {
  const char* yaml = R"YAML(
executors:
  - { name: workers, num_threads: 4 }
nodes:
  - name: roi_crop
    kernel: CropKernel
    executor: workers
    input_ports: [frame]
    output_ports: [roi]
    options:
      x: 0
      y: 0
      width: 4
      height: 4
  - name: detect
    kernel: YoloV8nSimDetector
    executor: workers
    max_in_flight: 4
    input_ports: [roi]
    output_ports: [dets]
    options:
      confidence_threshold: 0.5
      nms_iou: 0.45
  - name: router
    type: route
    executor: workers
    max_in_flight: 4
    input_ports: [dets]
    output_ports: [alert, archive]
    mode: first
    routes:
      - to: alert
        when:
          metadata: yolo.detected
          op: eq
          value: 1
      - to: archive
        default: true
input_ports: [frame]
output_ports: [alert, archive]
)YAML";

  lmflow::Graph g;
  Require(g.init_from_yaml(yaml).ok(), "yolo graph init");
  auto in = g.input("frame");
  auto alert_p = g.add_poller("alert");
  auto archive_p = g.add_poller("archive");
  Require(g.start().ok(), "yolo graph start");

  Require(g.update_node_options_ex("detect", R"({"confidence_threshold":0.75})",
                                   LMFLOW_OPTIONS_MERGE_PATCH, 41).ok(),
          "schedule detect threshold 0.75 at ts=41");
  Require(g.update_node_options_ex("detect", R"({"confidence_threshold":-0.2})",
                                   LMFLOW_OPTIONS_MERGE_PATCH, 60).ok(),
          "schedule invalid detect threshold at ts=60 for rollback");
  Require(g.update_node_options_ex("roi_crop", R"({"x":4,"y":0,"width":4,"height":4})",
                                   LMFLOW_OPTIONS_MERGE_PATCH, 81).ok(),
          "schedule ROI shift at ts=81");
  Require(g.update_node_options_ex(
              "router",
              R"({"routes":[{"to":"archive","when":{"metadata":"yolo.detected","op":"eq","value":1}},{"to":"alert","default":true}]})",
              LMFLOW_OPTIONS_MERGE_PATCH, 81)
              .ok(),
          "schedule route rule flip at ts=81");

  constexpr int kFrames = 120;
  std::atomic<int> alert_count{0};
  std::atomic<int> archive_count{0};
  std::atomic<int> phase1_alerts{0};
  std::atomic<int> phase2_archives{0};
  std::atomic<int> phase3_archives_detected{0};

  std::thread t_alert([&]() {
    while (auto pkt = alert_p.next()) {
      alert_count.fetch_add(1, std::memory_order_relaxed);
      const int64_t ts = pkt->Timestamp();
      int64_t det = -1;
      Require(pkt->Metadata("yolo.detected", &det), "alert missing yolo.detected");
      if (ts <= 40 && det == 1) phase1_alerts.fetch_add(1, std::memory_order_relaxed);
    }
  });
  std::thread t_archive([&]() {
    while (auto pkt = archive_p.next()) {
      archive_count.fetch_add(1, std::memory_order_relaxed);
      const int64_t ts = pkt->Timestamp();
      int64_t det = -1;
      Require(pkt->Metadata("yolo.detected", &det), "archive missing yolo.detected");
      if (ts >= 41 && ts <= 80 && det == 0) {
        phase2_archives.fetch_add(1, std::memory_order_relaxed);
      } else if (ts >= 81 && det == 1) {
        phase3_archives_detected.fetch_add(1, std::memory_order_relaxed);
      }
    }
  });

  for (int i = 1; i <= kFrames; ++i) {
    Require(in.send(MakeSyntheticImage(8, 8, 153, 230, i)).ok(), "send yolo frame");
  }
  g.close_all_inputs();
  Require(g.wait_done().ok(), "yolo wait_done");
  t_alert.join();
  t_archive.join();

  Require(alert_count.load() + archive_count.load() == kFrames,
          "zero dropped frames violated: got " +
              std::to_string(alert_count.load() + archive_count.load()));
  Require(phase1_alerts.load() == 40,
          "phase 1 (ts 1..40) must send all 40 frames to alert");
  Require(phase2_archives.load() == 40,
          "phase 2 (ts 41..80, including rollback at ts=60) must send all 40 frames to archive with detected=0");
  Require(phase3_archives_detected.load() == 40,
          "phase 3 (ts 81..120) must detect right ROI and route all 40 frames to archive");
  std::cout << "[PASS] Android YOLOv8n-shaped live ROI + threshold + route pipeline (120/120 frames, 0 drops)\n";
}

struct PluginStaging {
  std::vector<std::string> kernel_names;
  std::vector<LMFlowKernelRegistration> kernels;
  std::vector<std::string> hook_names;
  std::vector<LMFlowKernelHooksRegistration> hooks;
  std::vector<LMFlowKernelHooks> hook_storage;
};
thread_local PluginStaging* g_staging = nullptr;

LMFlowStatus StageKernel(const char* name, const LMFlowKernelVTable* vt,
                         void* factory, LMFlowKernelLanguage lang) {
  if (!g_staging || !name || !vt) return LMFLOW_ERR_INVALID_ARG;
  g_staging->kernel_names.emplace_back(name);
  g_staging->kernels.push_back({nullptr, vt, factory, static_cast<uint32_t>(lang)});
  return LMFLOW_OK;
}
LMFlowStatus StageType(uint64_t, const char*, size_t, size_t) { return LMFLOW_OK; }
LMFlowStatus StageHooks(const char* name, const LMFlowKernelHooks* hooks) {
  if (!g_staging || !name || !hooks) return LMFLOW_ERR_INVALID_ARG;
  g_staging->hook_names.emplace_back(name);
  g_staging->hook_storage.push_back(*hooks);
  g_staging->hooks.push_back({nullptr, nullptr});
  return LMFLOW_OK;
}
void StageErr(const char*) {}

void TestPluginDsoLiveOptions(const std::string& dso_path) {
#if defined(_WIN32)
  HMODULE handle = LoadLibraryA(dso_path.c_str());
  Require(handle != nullptr, "LoadLibraryA failed");
  auto reg_fn = reinterpret_cast<LMFlowStatus (*)(const LMFlowKernelPluginApi*)>(
      GetProcAddress(handle, "lmflow_kernel_plugin_register"));
#else
  void* handle = dlopen(dso_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    const char* err = dlerror();
    throw std::runtime_error(std::string("dlopen failed: ") + (err ? err : "unknown"));
  }
  auto reg_fn = reinterpret_cast<LMFlowStatus (*)(const LMFlowKernelPluginApi*)>(
      dlsym(handle, "lmflow_kernel_plugin_register"));
#endif
  Require(reg_fn != nullptr, "missing lmflow_kernel_plugin_register");

  PluginStaging staging;
  g_staging = &staging;
  LMFlowKernelPluginApi api{};
  api.struct_size = sizeof(api);
  api.abi_version = LMFLOW_KERNEL_PLUGIN_ABI_VERSION;
  api.register_kernel = StageKernel;
  api.register_type = StageType;
  api.set_error = StageErr;
  api.core_abi_version = &lmflow_abi_version;
  api.register_kernel_hooks = StageHooks;
  Require(reg_fn(&api) == LMFLOW_OK, "plugin register callback failed");
  g_staging = nullptr;

  Require(staging.kernels.size() == 1 && staging.hooks.size() == 1,
          "expected 1 kernel + 1 hook from plugin_live_options");
  for (size_t i = 0; i < staging.kernels.size(); ++i) {
    staging.kernels[i].name = staging.kernel_names[i].c_str();
  }
  for (size_t i = 0; i < staging.hooks.size(); ++i) {
    staging.hooks[i].name = staging.hook_names[i].c_str();
    staging.hooks[i].hooks = &staging.hook_storage[i];
  }
  Require(lmflow_register_plugin_batch_with_hooks(
              staging.kernels.data(), staging.kernels.size(),
              nullptr, 0,
              staging.hooks.data(), staging.hooks.size()) == LMFLOW_OK,
          "lmflow_register_plugin_batch_with_hooks failed");

  const char* yaml = R"YAML(
nodes:
  - name: gain
    kernel: PluginLiveGain
    input_ports: [x]
    output_ports: [y]
    options:
      gain: 2
      bias: 1
input_ports: [x]
output_ports: [y]
)YAML";
  lmflow::Graph g;
  Require(g.init_from_yaml(yaml).ok(), "plugin graph init");
  auto in = g.input("x");
  auto out = g.add_poller("y");
  Require(g.start().ok(), "plugin graph start");

  Require(in.send(lmflow::Packet::FromI64(10).At(1)).ok(), "send 1");
  auto p1 = out.next();
  int64_t v = 0;
  Require(p1.has_value() && p1->AsI64(&v) && v == 21, "expected 10*2+1=21");

  Require(g.update_node_options_ex("gain", R"({"gain":0})", LMFLOW_OPTIONS_MERGE_PATCH, 2).ok(),
          "enqueue bad plugin gain");
  Require(g.update_node_options_ex("gain", R"({"gain":5,"bias":3})", LMFLOW_OPTIONS_MERGE_PATCH, 3).ok(),
          "enqueue good plugin gain");

  Require(in.send(lmflow::Packet::FromI64(10).At(2)).ok(), "send 2");
  auto p2 = out.next();
  Require(p2.has_value() && p2->AsI64(&v) && v == 21, "ts=2 must roll back to 10*2+1=21");

  Require(in.send(lmflow::Packet::FromI64(10).At(3)).ok(), "send 3");
  auto p3 = out.next();
  int64_t ver_meta = -1;
  Require(p3.has_value() && p3->AsI64(&v) && v == 53, "ts=3 must apply 10*5+3=53");
  Require(p3->Metadata("plugin.options_version", &ver_meta) && ver_meta >= 1,
          "expected plugin.options_version >= 1");

  g.close_all_inputs();
  Require(g.wait_done().ok(), "plugin wait_done");
  std::cout << "[PASS] Real-DSO Plugin ABI v3 OnOptionsUpdated hook + rollback\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    TestBuiltinCxxKernelsAndRollback();
    TestKernelRunnerLiveOptions();
    TestYoloV8nZeroDropLiveControlPlane();
    if (argc >= 2 && argv[1] && argv[1][0] != '\0') {
      TestPluginDsoLiveOptions(argv[1]);
    }
    std::cout << "live_options_test: ALL TESTS PASSED\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "live_options_test FAILED: " << e.what() << "\n";
    return 1;
  }
}
