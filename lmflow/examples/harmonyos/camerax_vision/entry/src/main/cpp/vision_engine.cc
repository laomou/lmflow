#include "vision_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <sstream>
#include <utility>

#include "lmflow/flow_platform_log.hpp"

namespace lmflow_harmonyos {
namespace {

int64_t NowSteadyUs() {
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

bool ExtractJsonDouble(const std::string& json, const char* key, double* out) {
  std::string needle = std::string("\"") + key + "\":";
  size_t pos = json.find(needle);
  if (pos == std::string::npos) return false;
  pos += needle.size();
  while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t')) ++pos;
  char* end = nullptr;
  double v = std::strtod(json.c_str() + pos, &end);
  if (end == json.c_str() + pos) return false;
  *out = v;
  return true;
}

bool ExtractJsonInt64(const std::string& json, const char* key, int64_t* out) {
  std::string needle = std::string("\"") + key + "\":";
  size_t pos = json.find(needle);
  if (pos == std::string::npos) return false;
  pos += needle.size();
  while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t')) ++pos;
  char* end = nullptr;
  long long v = std::strtoll(json.c_str() + pos, &end, 10);
  if (end == json.c_str() + pos) return false;
  *out = static_cast<int64_t>(v);
  return true;
}

bool ExtractJsonBool(const std::string& json, const char* key, bool* out) {
  std::string needle = std::string("\"") + key + "\":";
  size_t pos = json.find(needle);
  if (pos == std::string::npos) return false;
  pos += needle.size();
  while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t')) ++pos;
  if (json.compare(pos, 4, "true") == 0) {
    *out = true;
    return true;
  }
  if (json.compare(pos, 5, "false") == 0) {
    *out = false;
    return true;
  }
  return false;
}

bool ExtractJsonString(const std::string& json, const char* key, std::string* out) {
  std::string needle = std::string("\"") + key + "\":\"";
  size_t pos = json.find(needle);
  if (pos == std::string::npos) return false;
  pos += needle.size();
  size_t end = json.find('"', pos);
  if (end == std::string::npos) return false;
  *out = json.substr(pos, end - pos);
  return true;
}

void EnsurePlatformLoggingInstalled() {
  static const bool installed = []() {
    lmflow::InstallPlatformLogSink();
    return true;
  }();
  (void)installed;
}

}  // namespace

VisionEngine::VisionEngine() {
  EnsurePlatformLoggingInstalled();
  EnsureVisionKernelRegistered();
}

VisionEngine::~VisionEngine() { Destroy(); }

bool VisionEngine::Init(const std::string& yaml_text, std::string* out_error) {
  Destroy();

  std::unique_lock<std::shared_mutex> lock(lifecycle_mu_);
  try {
    EnsurePlatformLoggingInstalled();
    EnsureVisionKernelRegistered();

    auto graph = std::make_unique<lmflow::Graph>();
    lmflow::Status st = graph->init_from_yaml(yaml_text.c_str());
    if (!st.ok()) {
      const std::string err = graph->last_error() ? graph->last_error() : lmflow_last_error();
      RecordError(err);
      if (out_error) *out_error = err;
      return false;
    }

    auto input = std::make_unique<lmflow::Input>(graph->input("camera_frame"));
    auto metrics_poller = std::make_unique<lmflow::Poller>(
        graph->add_poller_bounded("metrics_json", 1, LMFLOW_POLLER_LATEST));
    auto overlay_poller = std::make_unique<lmflow::Poller>(
        graph->add_poller_bounded("edge_rgba", 1, LMFLOW_POLLER_LATEST));

    st = graph->start();
    if (!st.ok()) {
      const std::string err = graph->last_error() ? graph->last_error() : lmflow_last_error();
      RecordError(err);
      if (out_error) *out_error = err;
      return false;
    }

    uint64_t vision_ver = 0;
    uint64_t resize_ver = 0;
    std::string vision_json = graph->node_options_json("analyze", &vision_ver);
    std::string resize_json = graph->node_options_json("preprocess", &resize_ver);

    graph_ = std::move(graph);
    input_ = std::move(input);
    metrics_poller_ = std::move(metrics_poller);
    overlay_poller_ = std::move(overlay_poller);

    {
      std::lock_guard<std::mutex> ts_lock(ts_mu_);
      last_submit_ts_us_ = 0;
    }
    submitted_frames_.store(0, std::memory_order_relaxed);
    dropped_frames_.store(0, std::memory_order_relaxed);
    zero_copy_frames_.store(0, std::memory_order_relaxed);
    converted_frames_.store(0, std::memory_order_relaxed);
    last_input_w_.store(0, std::memory_order_relaxed);
    last_input_h_.store(0, std::memory_order_relaxed);

    {
      std::lock_guard<std::mutex> sl(state_mu_);
      metrics_ = VisionMetrics{};
      metrics_.running = true;
      metrics_.paused = false;
      metrics_.vision_options_version = vision_ver;
      metrics_.resize_options_version = resize_ver;
      metrics_.yuv_policy = YuvPolicyName(GetYuvPolicy());

      int64_t iv = 0;
      std::string sv;
      if (ExtractJsonString(vision_json, "mode", &sv)) metrics_.active_mode = sv;
      if (ExtractJsonInt64(vision_json, "edge_threshold", &iv)) {
        metrics_.edge_threshold = static_cast<int32_t>(iv);
      }
      if (ExtractJsonInt64(vision_json, "motion_threshold", &iv)) {
        metrics_.motion_threshold = static_cast<int32_t>(iv);
      }
      if (ExtractJsonInt64(vision_json, "overlay_alpha", &iv)) {
        metrics_.overlay_alpha = static_cast<int32_t>(iv);
      }
      if (ExtractJsonInt64(resize_json, "width", &iv)) {
        metrics_.resize_width = static_cast<int32_t>(iv);
        metrics_.overlay_width = static_cast<int32_t>(iv);
      }
      if (ExtractJsonInt64(resize_json, "height", &iv)) {
        metrics_.resize_height = static_cast<int32_t>(iv);
        metrics_.overlay_height = static_cast<int32_t>(iv);
      }

      fps_window_start_ = std::chrono::steady_clock::now();
      fps_window_frames_ = 0;
      latency_sum_ms_ = 0.0;
      latency_samples_ = 0;
      latest_overlay_.clear();
      latest_overlay_w_ = 0;
      latest_overlay_h_ = 0;
      latest_overlay_seq_ = 0;
    }

    initialized_.store(true, std::memory_order_release);
    running_.store(true, std::memory_order_release);
    paused_.store(false, std::memory_order_release);
    return true;
  } catch (const std::exception& e) {
    RecordError(e.what());
    if (out_error) *out_error = e.what();
    return false;
  }
}

void VisionEngine::Destroy() {
  paused_.store(true, std::memory_order_release);
  running_.store(false, std::memory_order_release);

  std::unique_lock<std::shared_mutex> lock(lifecycle_mu_);
  initialized_.store(false, std::memory_order_release);

  if (graph_) {
    try {
      (void)graph_->stop();
    } catch (...) {
    }
  }
  overlay_poller_.reset();
  metrics_poller_.reset();
  input_.reset();
  graph_.reset();

  std::lock_guard<std::mutex> sl(state_mu_);
  metrics_.running = false;
  metrics_.paused = false;
  latest_overlay_.clear();
}

bool VisionEngine::Pause(std::string* out_error) {
  paused_.store(true, std::memory_order_release);
  std::unique_lock<std::shared_mutex> lock(lifecycle_mu_);
  if (!graph_) {
    if (out_error) *out_error = "VisionEngine is not initialized";
    return false;
  }
  if (!running_.load(std::memory_order_acquire)) {
    return true;
  }

  try {
    lmflow::Status stop_st = graph_->stop();
    if (!stop_st.ok()) {
      const std::string err = graph_->last_error() ? graph_->last_error() : lmflow_last_error();
      RecordError(err);
      if (out_error) *out_error = err;
      return false;
    }
    lmflow::Status reset_st = graph_->reset();
    if (!reset_st.ok()) {
      const std::string err = graph_->last_error() ? graph_->last_error() : lmflow_last_error();
      RecordError(err);
      if (out_error) *out_error = err;
      return false;
    }

    DrainMetricsLocked();
    DrainOverlayLocked();

    {
      std::lock_guard<std::mutex> ts_lock(ts_mu_);
      last_submit_ts_us_ = 0;
    }

    running_.store(false, std::memory_order_release);
    std::lock_guard<std::mutex> sl(state_mu_);
    metrics_.running = false;
    metrics_.paused = true;
    metrics_.fps = 0.0;
    return true;
  } catch (const std::exception& e) {
    RecordError(e.what());
    if (out_error) *out_error = e.what();
    return false;
  }
}

bool VisionEngine::Resume(std::string* out_error) {
  std::unique_lock<std::shared_mutex> lock(lifecycle_mu_);
  if (!graph_) {
    if (out_error) *out_error = "VisionEngine is not initialized";
    return false;
  }
  if (running_.load(std::memory_order_acquire) && !paused_.load(std::memory_order_acquire)) {
    return true;
  }

  try {
    lmflow::Status st = graph_->start();
    if (!st.ok()) {
      const std::string err = graph_->last_error() ? graph_->last_error() : lmflow_last_error();
      RecordError(err);
      if (out_error) *out_error = err;
      return false;
    }

    {
      std::lock_guard<std::mutex> ts_lock(ts_mu_);
      last_submit_ts_us_ = 0;
    }

    running_.store(true, std::memory_order_release);
    paused_.store(false, std::memory_order_release);
    {
      std::lock_guard<std::mutex> sl(state_mu_);
      metrics_.running = true;
      metrics_.paused = false;
      fps_window_start_ = std::chrono::steady_clock::now();
      fps_window_frames_ = 0;
    }
    return true;
  } catch (const std::exception& e) {
    RecordError(e.what());
    if (out_error) *out_error = e.what();
    return false;
  }
}

bool VisionEngine::IsInitialized() const {
  return initialized_.load(std::memory_order_acquire);
}

bool VisionEngine::IsRunning() const {
  return running_.load(std::memory_order_acquire);
}

bool VisionEngine::IsPaused() const {
  return paused_.load(std::memory_order_acquire);
}

void VisionEngine::SetYuvPolicy(YuvConversionPolicy policy) {
  yuv_policy_.store(static_cast<int32_t>(policy), std::memory_order_release);
  std::lock_guard<std::mutex> sl(state_mu_);
  metrics_.yuv_policy = YuvPolicyName(policy);
}

YuvConversionPolicy VisionEngine::GetYuvPolicy() const {
  return static_cast<YuvConversionPolicy>(yuv_policy_.load(std::memory_order_acquire));
}

int64_t VisionEngine::NormalizeTimestampUs(int64_t candidate_us) {
  std::lock_guard<std::mutex> lk(ts_mu_);
  int64_t ts = candidate_us > 0 ? candidate_us : NowSteadyUs();
  if (ts <= last_submit_ts_us_) {
    ts = last_submit_ts_us_ + 1;
  }
  if (ts > LMFLOW_TS_MAX) {
    ts = LMFLOW_TS_MAX;
  }
  last_submit_ts_us_ = ts;
  return ts;
}

bool VisionEngine::SubmitPacketLocked(lmflow::Packet packet, int64_t /*timestamp_us*/,
                                      int32_t input_width, int32_t input_height,
                                      bool zero_copy, const char* fmt_label) {
  if (!input_ || !running_.load(std::memory_order_acquire) ||
      paused_.load(std::memory_order_acquire)) {
    dropped_frames_.fetch_add(1, std::memory_order_relaxed);
    return false;
  }

  last_input_w_.store(input_width, std::memory_order_relaxed);
  last_input_h_.store(input_height, std::memory_order_relaxed);
  {
    std::lock_guard<std::mutex> sl(state_mu_);
    metrics_.pixel_format = fmt_label;
  }

  try {
    const bool accepted = input_->try_send(std::move(packet));
    if (accepted) {
      submitted_frames_.fetch_add(1, std::memory_order_relaxed);
      if (zero_copy) {
        zero_copy_frames_.fetch_add(1, std::memory_order_relaxed);
      } else {
        converted_frames_.fetch_add(1, std::memory_order_relaxed);
      }
      return true;
    }
    dropped_frames_.fetch_add(1, std::memory_order_relaxed);
    return false;
  } catch (const std::exception& e) {
    dropped_frames_.fetch_add(1, std::memory_order_relaxed);
    RecordError(e.what());
    return false;
  }
}

bool VisionEngine::TrySubmitRgbaZeroCopy(const uint8_t* data, int32_t width, int32_t height,
                                         int64_t row_stride, int64_t pixel_stride,
                                         int64_t timestamp_us, FrameLease&& lease) {
  FrameLease local_lease = std::move(lease);
  std::shared_lock<std::shared_mutex> lock(lifecycle_mu_, std::try_to_lock);
  if (!lock.owns_lock() || !running_.load(std::memory_order_acquire) ||
      paused_.load(std::memory_order_acquire)) {
    dropped_frames_.fetch_add(1, std::memory_order_relaxed);
    return false;
  }

  const int64_t ts = NormalizeTimestampUs(timestamp_us);
  lmflow::Packet pkt;
  std::string err;
  if (!AdoptRgbaZeroCopy(data, width, height, row_stride, pixel_stride, ts,
                         std::move(local_lease), &pkt, &err)) {
    dropped_frames_.fetch_add(1, std::memory_order_relaxed);
    RecordError(err);
    return false;
  }
  return SubmitPacketLocked(std::move(pkt), ts, width, height, true,
                            "RGBA_8888 (zero-copy)");
}

bool VisionEngine::TrySubmitLumaZeroCopy(const uint8_t* y_data, int32_t width, int32_t height,
                                         int64_t row_stride, int64_t pixel_stride,
                                         int64_t timestamp_us, FrameLease&& lease,
                                         FramePixelFormat source_format) {
  FrameLease local_lease = std::move(lease);
  std::shared_lock<std::shared_mutex> lock(lifecycle_mu_, std::try_to_lock);
  if (!lock.owns_lock() || !running_.load(std::memory_order_acquire) ||
      paused_.load(std::memory_order_acquire)) {
    dropped_frames_.fetch_add(1, std::memory_order_relaxed);
    return false;
  }

  const int64_t ts = NormalizeTimestampUs(timestamp_us);
  lmflow::Packet pkt;
  std::string err;
  if (!AdoptLumaPlaneZeroCopy(y_data, width, height, row_stride, pixel_stride, ts,
                              std::move(local_lease), &pkt, &err)) {
    dropped_frames_.fetch_add(1, std::memory_order_relaxed);
    RecordError(err);
    return false;
  }
  const char* label = (source_format == FramePixelFormat::kYuv420SpNv21 ||
                       source_format == FramePixelFormat::kYuv420SpNv12)
                          ? "YUV_420_SP (zero-copy Y)"
                          : "GRAY8 (zero-copy)";
  return SubmitPacketLocked(std::move(pkt), ts, width, height, true, label);
}

bool VisionEngine::TrySubmitYuv420Sp(const uint8_t* y_data, int64_t y_row_stride,
                                     int64_t y_pixel_stride, const uint8_t* uv_data,
                                     int64_t uv_row_stride, int64_t uv_pixel_stride,
                                     int32_t width, int32_t height, bool is_nv21,
                                     int64_t timestamp_us, FrameLease&& lease) {
  const YuvConversionPolicy policy = GetYuvPolicy();
  if (policy == YuvConversionPolicy::kZeroCopyLuma) {
    return TrySubmitLumaZeroCopy(
        y_data, width, height, y_row_stride, y_pixel_stride, timestamp_us, std::move(lease),
        is_nv21 ? FramePixelFormat::kYuv420SpNv21 : FramePixelFormat::kYuv420SpNv12);
  }

  FrameLease local_lease = std::move(lease);
  std::shared_lock<std::shared_mutex> lock(lifecycle_mu_, std::try_to_lock);
  if (!lock.owns_lock() || !running_.load(std::memory_order_acquire) ||
      paused_.load(std::memory_order_acquire)) {
    dropped_frames_.fetch_add(1, std::memory_order_relaxed);
    return false;
  }

  const int64_t ts = NormalizeTimestampUs(timestamp_us);
  lmflow::Packet pkt;
  std::string err;
  if (!ConvertYuv420SpToRgbaPacket(y_data, y_row_stride, y_pixel_stride, uv_data,
                                   uv_row_stride, uv_pixel_stride, width, height, is_nv21,
                                   ts, std::move(local_lease), &pkt, &err)) {
    dropped_frames_.fetch_add(1, std::memory_order_relaxed);
    RecordError(err);
    return false;
  }
  return SubmitPacketLocked(std::move(pkt), ts, width, height, false,
                            is_nv21 ? "YUV_420_SP (NV21->RGBA)" : "YUV_420_SP (NV12->RGBA)");
}

OptionUpdateResult VisionEngine::UpdateVisionOptions(const std::string& mode,
                                                     int32_t edge_threshold,
                                                     int32_t overlay_alpha,
                                                     int32_t motion_threshold) {
  OptionUpdateResult res{};
  if (!mode.empty() && mode != "edges" && mode != "motion" &&
      mode != "luma" && mode != "passthrough") {
    res.error = "invalid mode '" + mode + "' (expected edges|motion|luma|passthrough)";
    RecordError(res.error);
    return res;
  }
  if (edge_threshold >= 0 && (edge_threshold < 1 || edge_threshold > 1020)) {
    res.error = "edge_threshold must be in [1, 1020]";
    RecordError(res.error);
    return res;
  }
  if (overlay_alpha >= 0 && overlay_alpha > 255) {
    res.error = "overlay_alpha must be in [0, 255]";
    RecordError(res.error);
    return res;
  }
  if (motion_threshold >= 0 && (motion_threshold < 1 || motion_threshold > 255)) {
    res.error = "motion_threshold must be in [1, 255]";
    RecordError(res.error);
    return res;
  }

  std::shared_lock<std::shared_mutex> lock(lifecycle_mu_);
  if (!graph_) {
    res.error = "VisionEngine is not initialized";
    return res;
  }

  std::ostringstream oss;
  oss << "{";
  bool need_comma = false;
  if (!mode.empty()) {
    oss << "\"mode\":\"" << mode << "\"";
    need_comma = true;
  }
  if (edge_threshold >= 0) {
    if (need_comma) oss << ",";
    oss << "\"edge_threshold\":" << edge_threshold;
    need_comma = true;
  }
  if (overlay_alpha >= 0) {
    if (need_comma) oss << ",";
    oss << "\"overlay_alpha\":" << overlay_alpha;
    need_comma = true;
  }
  if (motion_threshold >= 0) {
    if (need_comma) oss << ",";
    oss << "\"motion_threshold\":" << motion_threshold;
    need_comma = true;
  }
  oss << "}";

  uint64_t ver = 0;
  lmflow::Status st = graph_->update_node_options_ex(
      "analyze", oss.str().c_str(), LMFLOW_OPTIONS_MERGE_PATCH, LMFLOW_TS_UNSET, &ver);
  if (!st.ok()) {
    res.error = lmflow_last_error();
    if (res.error.empty() && graph_->last_error()) res.error = graph_->last_error();
    RecordError(res.error);
    return res;
  }

  res.ok = true;
  res.version = ver;
  std::lock_guard<std::mutex> sl(state_mu_);
  if (!mode.empty()) metrics_.active_mode = mode;
  if (edge_threshold >= 0) metrics_.edge_threshold = edge_threshold;
  if (overlay_alpha >= 0) metrics_.overlay_alpha = overlay_alpha;
  if (motion_threshold >= 0) metrics_.motion_threshold = motion_threshold;
  metrics_.vision_options_version = ver;
  return res;
}

OptionUpdateResult VisionEngine::UpdateResizeDimensions(int32_t width, int32_t height) {
  OptionUpdateResult res{};
  if (width <= 0 || height <= 0 || width > 4096 || height > 4096) {
    res.error = "resize dimensions must be in [1, 4096]";
    RecordError(res.error);
    return res;
  }
  std::shared_lock<std::shared_mutex> lock(lifecycle_mu_);
  if (!graph_) {
    res.error = "VisionEngine is not initialized";
    return res;
  }

  char patch[128];
  std::snprintf(patch, sizeof(patch), "{\"width\":%d,\"height\":%d}", width, height);

  uint64_t ver = 0;
  lmflow::Status st = graph_->update_node_options_ex(
      "preprocess", patch, LMFLOW_OPTIONS_MERGE_PATCH, LMFLOW_TS_UNSET, &ver);
  if (!st.ok()) {
    res.error = lmflow_last_error();
    if (res.error.empty() && graph_->last_error()) res.error = graph_->last_error();
    RecordError(res.error);
    return res;
  }

  res.ok = true;
  res.version = ver;
  std::lock_guard<std::mutex> sl(state_mu_);
  metrics_.resize_width = width;
  metrics_.resize_height = height;
  metrics_.resize_options_version = ver;
  return res;
}

bool VisionEngine::GetNodeOptionsJson(const std::string& node_name, std::string* out_json,
                                      uint64_t* out_version, std::string* out_error) const {
  std::shared_lock<std::shared_mutex> lock(lifecycle_mu_);
  if (!graph_) {
    if (out_error) *out_error = "VisionEngine is not initialized";
    return false;
  }
  try {
    uint64_t ver = 0;
    std::string json = graph_->node_options_json(node_name.c_str(), &ver);
    if (out_json) *out_json = std::move(json);
    if (out_version) *out_version = ver;
    return true;
  } catch (const std::exception& e) {
    if (out_error) *out_error = e.what();
    return false;
  }
}

void VisionEngine::ParseKernelMetricsJsonLocked(const std::string& json, int64_t pkt_ts_us) {
  int64_t iv = 0;
  double dv = 0.0;
  bool bv = false;
  std::string sv;

  if (ExtractJsonInt64(json, "w", &iv)) metrics_.overlay_width = static_cast<int32_t>(iv);
  if (ExtractJsonInt64(json, "h", &iv)) metrics_.overlay_height = static_cast<int32_t>(iv);
  if (ExtractJsonString(json, "mode", &sv)) metrics_.active_mode = sv;
  if (ExtractJsonDouble(json, "edge_ratio", &dv)) metrics_.edge_ratio = dv;
  if (ExtractJsonDouble(json, "motion_score", &dv)) metrics_.motion_score = dv;
  if (ExtractJsonBool(json, "roi_detected", &bv)) metrics_.roi_detected = bv;
  if (ExtractJsonDouble(json, "roi_x", &dv)) metrics_.roi_x = dv;
  if (ExtractJsonDouble(json, "roi_y", &dv)) metrics_.roi_y = dv;
  if (ExtractJsonDouble(json, "roi_w", &dv)) metrics_.roi_w = dv;
  if (ExtractJsonDouble(json, "roi_h", &dv)) metrics_.roi_h = dv;
  if (ExtractJsonInt64(json, "proc_us", &iv)) metrics_.proc_ms = static_cast<double>(iv) / 1000.0;
  if (ExtractJsonInt64(json, "opt_ver", &iv) && iv >= 0) {
    metrics_.vision_options_version = static_cast<uint64_t>(iv);
  }

  metrics_.processed_frames += 1;
  fps_window_frames_ += 1;

  const auto now = std::chrono::steady_clock::now();
  const double elapsed_s =
      std::chrono::duration_cast<std::chrono::duration<double>>(now - fps_window_start_).count();
  if (elapsed_s >= 0.5) {
    metrics_.fps = static_cast<double>(fps_window_frames_) / elapsed_s;
    fps_window_start_ = now;
    fps_window_frames_ = 0;
  }

  const int64_t now_us = NowSteadyUs();
  if (pkt_ts_us > 0 && now_us >= pkt_ts_us && (now_us - pkt_ts_us) < 10'000'000LL) {
    const double lat_ms = static_cast<double>(now_us - pkt_ts_us) / 1000.0;
    metrics_.last_latency_ms = lat_ms;
    latency_sum_ms_ += lat_ms;
    latency_samples_ += 1;
    metrics_.avg_latency_ms = latency_sum_ms_ / static_cast<double>(latency_samples_);
  }
}

void VisionEngine::DrainMetricsLocked() {
  if (!metrics_poller_) return;
  try {
    while (auto pkt = metrics_poller_->try_next()) {
      const char* s = nullptr;
      if (pkt->AsStr(&s) && s) {
        std::lock_guard<std::mutex> sl(state_mu_);
        ParseKernelMetricsJsonLocked(std::string(s), pkt->Timestamp());
      }
    }
  } catch (const std::exception& e) {
    RecordError(e.what());
  }
}

void VisionEngine::DrainOverlayLocked() {
  if (!overlay_poller_) return;
  try {
    std::optional<lmflow::Packet> newest;
    while (auto pkt = overlay_poller_->try_next()) {
      newest = std::move(pkt);
    }
    if (!newest.has_value()) return;

    LMFlowBuffer buf{};
    if (!newest->AsBuffer(&buf) || !buf.data || buf.ndim != 3 ||
        buf.dtype != LMFLOW_DTYPE_U8 || buf.shape[2] != 4) {
      return;
    }

    const int32_t h = static_cast<int32_t>(buf.shape[0]);
    const int32_t w = static_cast<int32_t>(buf.shape[1]);
    const size_t row_bytes = static_cast<size_t>(w) * 4u;
    const size_t total_bytes = row_bytes * static_cast<size_t>(h);

    std::lock_guard<std::mutex> sl(state_mu_);
    latest_overlay_.resize(total_bytes);
    const auto* src = static_cast<const uint8_t*>(buf.data);
    if (buf.strides[1] == 4 && buf.strides[2] == 1 &&
        buf.strides[0] == static_cast<int64_t>(row_bytes)) {
      std::memcpy(latest_overlay_.data(), src, total_bytes);
    } else {
      for (int32_t y = 0; y < h; ++y) {
        const uint8_t* src_row = src + static_cast<int64_t>(y) * buf.strides[0];
        uint8_t* dst_row = latest_overlay_.data() + static_cast<size_t>(y) * row_bytes;
        for (int32_t x = 0; x < w; ++x) {
          const uint8_t* px = src_row + static_cast<int64_t>(x) * buf.strides[1];
          dst_row[x * 4 + 0] = px[0];
          dst_row[x * 4 + 1] = px[buf.strides[2]];
          dst_row[x * 4 + 2] = px[buf.strides[2] * 2];
          dst_row[x * 4 + 3] = px[buf.strides[2] * 3];
        }
      }
    }
    latest_overlay_w_ = w;
    latest_overlay_h_ = h;
    latest_overlay_seq_ += 1;
    metrics_.overlay_width = w;
    metrics_.overlay_height = h;
    metrics_.overlay_seq = latest_overlay_seq_;
  } catch (const std::exception& e) {
    RecordError(e.what());
  }
}

VisionMetrics VisionEngine::PollMetrics() {
  std::shared_lock<std::shared_mutex> lock(lifecycle_mu_);
  DrainMetricsLocked();

  uint64_t poller_dropped = 0;
  if (metrics_poller_) poller_dropped += metrics_poller_->dropped_count();
  if (overlay_poller_) poller_dropped += overlay_poller_->dropped_count();

  std::lock_guard<std::mutex> sl(state_mu_);
  metrics_.submitted_frames = submitted_frames_.load(std::memory_order_relaxed);
  metrics_.dropped_frames = dropped_frames_.load(std::memory_order_relaxed);
  metrics_.zero_copy_frames = zero_copy_frames_.load(std::memory_order_relaxed);
  metrics_.converted_frames = converted_frames_.load(std::memory_order_relaxed);
  metrics_.poller_dropped_frames = poller_dropped;
  metrics_.input_width = last_input_w_.load(std::memory_order_relaxed);
  metrics_.input_height = last_input_h_.load(std::memory_order_relaxed);
  metrics_.running = running_.load(std::memory_order_acquire);
  metrics_.paused = paused_.load(std::memory_order_acquire);
  metrics_.yuv_policy = YuvPolicyName(GetYuvPolicy());
  return metrics_;
}

OverlayPollStatus VisionEngine::PollOverlayRgba(uint8_t* dst, size_t dst_capacity,
                                                uint64_t last_seen_seq, int32_t* out_width,
                                                int32_t* out_height, uint64_t* out_seq) {
  std::shared_lock<std::shared_mutex> lock(lifecycle_mu_);
  DrainOverlayLocked();

  std::lock_guard<std::mutex> sl(state_mu_);
  if (out_width) *out_width = latest_overlay_w_;
  if (out_height) *out_height = latest_overlay_h_;
  if (out_seq) *out_seq = latest_overlay_seq_;

  if (latest_overlay_seq_ == 0 || latest_overlay_seq_ == last_seen_seq ||
      latest_overlay_.empty()) {
    return OverlayPollStatus::kNoNewFrame;
  }

  if (!dst || dst_capacity < latest_overlay_.size()) {
    return OverlayPollStatus::kBufferTooSmall;
  }

  std::memcpy(dst, latest_overlay_.data(), latest_overlay_.size());
  return OverlayPollStatus::kUpdated;
}

bool VisionEngine::WaitUntilIdle(int64_t timeout_ms) {
  std::shared_lock<std::shared_mutex> lock(lifecycle_mu_);
  if (!graph_) return false;
  return graph_->wait_until_idle_timeout(timeout_ms).ok();
}

void VisionEngine::RecordError(const std::string& msg) {
  std::lock_guard<std::mutex> sl(state_mu_);
  metrics_.last_error = msg;
}

}  // namespace lmflow_harmonyos
