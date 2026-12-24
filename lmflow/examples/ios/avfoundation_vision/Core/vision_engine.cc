#include "vision_engine.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>

#include "vision_kernel.hpp"

namespace lmflow_ios_vision {
namespace {

int64_t NowSteadyUs() {
  using namespace std::chrono;
  return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

struct SyntheticFrameHolder {
  std::vector<uint8_t> data;
};

void ReleaseSyntheticFrame(void* user_data) {
  delete static_cast<SyntheticFrameHolder*>(user_data);
}

std::string GraphError(const lmflow::Graph* graph) {
  if (graph && graph->valid()) {
    const char* err = graph->last_error();
    if (err && *err) return std::string(err);
  }
  const char* last = lmflow_last_error();
  return (last && *last) ? std::string(last) : "unknown LMFlow error";
}

}  // namespace

VisionEngine::VisionEngine() { RegisterCameraVisionKernel(); }

VisionEngine::~VisionEngine() { Stop(); }

bool VisionEngine::AttachPortsAndStartLocked(std::string* error_out) {
  try {
    auto m_poller = std::make_unique<lmflow::Poller>(
        graph_->add_poller_bounded("metrics_json", 1, LMFLOW_POLLER_LATEST));
    auto o_poller = std::make_unique<lmflow::Poller>(
        graph_->add_poller_bounded("overlay_rgba", 1, LMFLOW_POLLER_LATEST));
    auto in = std::make_unique<lmflow::Input>(graph_->input("camera_frame"));

    lmflow::Status st = graph_->start();
    if (!st.ok()) {
      if (error_out) *error_out = GraphError(graph_.get());
      return false;
    }

    {
      std::lock_guard<std::mutex> sl(submit_mu_);
      input_ = std::move(in);
      last_ts_us_ = 0;
    }
    {
      std::lock_guard<std::mutex> pl(poll_mu_);
      metrics_poller_ = std::move(m_poller);
      overlay_poller_ = std::move(o_poller);
    }

    uint64_t ver = 0;
    try {
      (void)graph_->node_options_json("analyze", &ver);
      options_version_.store(ver, std::memory_order_relaxed);
      (void)graph_->node_options_json("preprocess", &ver);
      resize_version_.store(ver, std::memory_order_relaxed);
    } catch (...) {
    }

    running_ = true;
    paused_ = false;
    return true;
  } catch (const std::exception& ex) {
    if (error_out) *error_out = ex.what();
    return false;
  }
}

void VisionEngine::DrainAndCloseInputLocked() {
  std::unique_ptr<lmflow::Input> in_to_close;
  {
    std::lock_guard<std::mutex> sl(submit_mu_);
    in_to_close = std::move(input_);
    running_ = false;
  }

  if (in_to_close && in_to_close->valid()) {
    in_to_close->close();
    in_to_close.reset();
  }
  if (graph_ && graph_->valid()) {
    (void)graph_->wait_done();
  }

  {
    std::lock_guard<std::mutex> pl(poll_mu_);
    metrics_poller_.reset();
    overlay_poller_.reset();
  }
}

bool VisionEngine::Start(const std::string& pipeline_yaml, std::string* error_out) {
  Stop();

  std::lock_guard<std::mutex> lock(lifecycle_mu_);
  RegisterCameraVisionKernel();
  pipeline_yaml_ = pipeline_yaml;

  try {
    auto graph = std::make_unique<lmflow::Graph>();
    lmflow::Status st = graph->init_from_yaml(pipeline_yaml.c_str());
    if (!st.ok()) {
      if (error_out) *error_out = GraphError(graph.get());
      return false;
    }
    graph_ = std::move(graph);
  } catch (const std::exception& ex) {
    if (error_out) *error_out = ex.what();
    return false;
  }

  submitted_.store(0, std::memory_order_relaxed);
  dropped_.store(0, std::memory_order_relaxed);
  polled_.store(0, std::memory_order_relaxed);
  options_version_.store(0, std::memory_order_relaxed);
  resize_version_.store(0, std::memory_order_relaxed);
  last_latency_us_.store(0, std::memory_order_relaxed);
  synthetic_frame_idx_ = 0;

  if (!AttachPortsAndStartLocked(error_out)) {
    graph_.reset();
    return false;
  }
  return true;
}

void VisionEngine::Stop() {
  std::lock_guard<std::mutex> lock(lifecycle_mu_);
  DrainAndCloseInputLocked();
  graph_.reset();
  paused_ = false;
}

bool VisionEngine::Pause(std::string* error_out) {
  std::lock_guard<std::mutex> lock(lifecycle_mu_);
  if (!graph_) {
    if (error_out) *error_out = "VisionEngine not started";
    return false;
  }
  if (paused_) return true;
  DrainAndCloseInputLocked();
  paused_ = true;
  return true;
}

bool VisionEngine::Resume(std::string* error_out) {
  std::lock_guard<std::mutex> lock(lifecycle_mu_);
  if (!graph_) {
    if (error_out) *error_out = "VisionEngine not started";
    return false;
  }
  if (!paused_) return true;

  lmflow::Status st = graph_->reset();
  if (!st.ok()) {
    if (error_out) *error_out = GraphError(graph_.get());
    return false;
  }
  return AttachPortsAndStartLocked(error_out);
}

int64_t VisionEngine::NextMonotonicTimestampLocked(int64_t requested_us) {
  int64_t ts = requested_us >= 0 ? requested_us : NowSteadyUs();
  if (ts <= last_ts_us_) ts = last_ts_us_ + 1;
  last_ts_us_ = ts;
  return ts;
}

SubmitResult VisionEngine::SubmitAdoptedPacketLocked(lmflow::Packet&& pkt, int64_t /*ts_us*/,
                                                     std::string* error_out) {
  if (!running_ || !input_ || !input_->valid()) {
    return SubmitResult::kNotRunning;
  }

  last_submit_wall_us_.store(NowSteadyUs(), std::memory_order_relaxed);
  try {
    if (input_->try_send(std::move(pkt))) {
      submitted_.fetch_add(1, std::memory_order_relaxed);
      return SubmitResult::kOk;
    }
    dropped_.fetch_add(1, std::memory_order_relaxed);
    return SubmitResult::kDroppedBackpressure;
  } catch (const std::exception& ex) {
    if (error_out) *error_out = ex.what();
    return SubmitResult::kError;
  }
}

SubmitResult VisionEngine::SubmitLumaZeroCopy(const uint8_t* y_ptr, int width, int height,
                                              int64_t row_stride_bytes, int64_t timestamp_us,
                                              FrameReleaseFn release_fn, void* release_ctx,
                                              std::string* error_out) {
  std::lock_guard<std::mutex> sl(submit_mu_);
  if (!running_ || !input_) {
    if (release_fn) release_fn(release_ctx);
    return SubmitResult::kNotRunning;
  }

  const int64_t ts = NextMonotonicTimestampLocked(timestamp_us);
  lmflow::Packet pkt = AdoptLumaPlaneZeroCopy(y_ptr, width, height, row_stride_bytes, ts,
                                              release_fn, release_ctx, true, error_out);
  if (pkt.IsEmpty()) {
    return SubmitResult::kError;
  }
  return SubmitAdoptedPacketLocked(std::move(pkt), ts, error_out);
}

SubmitResult VisionEngine::SubmitColor4ZeroCopy(const uint8_t* ptr, int width, int height,
                                                int64_t row_stride_bytes, bool is_bgra,
                                                int64_t timestamp_us, FrameReleaseFn release_fn,
                                                void* release_ctx, std::string* error_out) {
  std::lock_guard<std::mutex> sl(submit_mu_);
  if (!running_ || !input_) {
    if (release_fn) release_fn(release_ctx);
    return SubmitResult::kNotRunning;
  }

  const int64_t ts = NextMonotonicTimestampLocked(timestamp_us);
  lmflow::Packet pkt = AdoptColor4PlaneZeroCopy(ptr, width, height, row_stride_bytes, is_bgra, ts,
                                                release_fn, release_ctx, true, error_out);
  if (pkt.IsEmpty()) {
    return SubmitResult::kError;
  }
  return SubmitAdoptedPacketLocked(std::move(pkt), ts, error_out);
}

SubmitResult VisionEngine::SubmitSyntheticFrame(int width, int height, bool color_bgra,
                                                std::string* error_out) {
  if (width <= 0 || height <= 0) {
    if (error_out) *error_out = "invalid synthetic dimensions";
    return SubmitResult::kError;
  }
  const uint64_t idx = ++synthetic_frame_idx_;
  const int channels = color_bgra ? 4 : 1;
  const int64_t stride = ((static_cast<int64_t>(width) * channels + 63) / 64) * 64;
  auto* holder = new SyntheticFrameHolder();
  holder->data.resize(static_cast<size_t>(stride * height), 0);

  const int cx = static_cast<int>((idx * 7) % static_cast<uint64_t>(width));
  const int cy = static_cast<int>((height / 2) + std::sin(static_cast<double>(idx) * 0.12) * (height / 4));
  const int radius = std::max(12, std::min(width, height) / 7);

  for (int y = 0; y < height; ++y) {
    uint8_t* row = holder->data.data() + static_cast<size_t>(y) * static_cast<size_t>(stride);
    for (int x = 0; x < width; ++x) {
      const int dx = x - cx;
      const int dy = y - cy;
      const bool in_disk = (dx * dx + dy * dy) <= (radius * radius);
      const bool on_grid = ((x % 64) == 0) || ((y % 64) == 0);
      const uint8_t bg = static_cast<uint8_t>((x * 200 / width) + ((y * 40 / height) & 0x3F));
      if (!color_bgra) {
        row[x] = in_disk ? 245 : (on_grid ? 190 : bg);
      } else {
        uint8_t* px = row + static_cast<size_t>(x) * 4;
        if (in_disk) {
          px[0] = 60;
          px[1] = 220;
          px[2] = 255;
          px[3] = 255;
        } else if (on_grid) {
          px[0] = 220;
          px[1] = 180;
          px[2] = 70;
          px[3] = 255;
        } else {
          px[0] = static_cast<uint8_t>(40 + (y * 160 / height));
          px[1] = bg;
          px[2] = static_cast<uint8_t>(255 - bg);
          px[3] = 255;
        }
      }
    }
  }

  if (color_bgra) {
    return SubmitColor4ZeroCopy(holder->data.data(), width, height, stride, true, -1,
                                &ReleaseSyntheticFrame, holder, error_out);
  }
  return SubmitLumaZeroCopy(holder->data.data(), width, height, stride, -1, &ReleaseSyntheticFrame,
                            holder, error_out);
}

bool VisionEngine::PollLatest(VisionResultFrame* out, std::string* error_out) {
  if (!out) return false;
  std::lock_guard<std::mutex> pl(poll_mu_);
  if (!metrics_poller_ || !overlay_poller_) return false;

  try {
    if (auto metrics_pkt = metrics_poller_->try_next()) {
      const char* s = nullptr;
      if (lmflow_packet_as_str(&metrics_pkt->Raw(), &s) && s) {
        last_metrics_json_ = s;
      }
    }

    auto overlay_pkt = overlay_poller_->try_next();
    if (!overlay_pkt) return false;

    LMFlowBuffer buf{};
    if (!overlay_pkt->AsBuffer(&buf) || !buf.data ||
        buf.ndim != 3 || buf.shape[2] != 4 || buf.dtype != LMFLOW_DTYPE_U8) {
      if (error_out) *error_out = "unexpected overlay_rgba buffer layout";
      return false;
    }

    const int32_t h = static_cast<int32_t>(buf.shape[0]);
    const int32_t w = static_cast<int32_t>(buf.shape[1]);
    const size_t row_bytes = static_cast<size_t>(w) * 4;
    out->width = w;
    out->height = h;
    out->timestamp_us = overlay_pkt->Timestamp();
    out->metrics_json = last_metrics_json_;
    out->rgba_bytes.resize(row_bytes * static_cast<size_t>(h));

    const auto* src = static_cast<const uint8_t*>(buf.data);
    for (int32_t y = 0; y < h; ++y) {
      std::memcpy(out->rgba_bytes.data() + static_cast<size_t>(y) * row_bytes,
                  src + static_cast<int64_t>(y) * buf.strides[0], row_bytes);
    }

    polled_.fetch_add(1, std::memory_order_relaxed);
    const int64_t submit_wall = last_submit_wall_us_.load(std::memory_order_relaxed);
    if (submit_wall > 0) {
      const int64_t lat = NowSteadyUs() - submit_wall;
      if (lat >= 0) last_latency_us_.store(lat, std::memory_order_relaxed);
    }
    return true;
  } catch (const std::exception& ex) {
    if (error_out) *error_out = ex.what();
    return false;
  }
}

bool VisionEngine::UpdateAnalyzeOptionsJson(const std::string& options_json,
                                            uint64_t* new_version_out, std::string* error_out) {
  std::lock_guard<std::mutex> lock(lifecycle_mu_);
  if (!graph_) {
    if (error_out) *error_out = "VisionEngine not started";
    return false;
  }
  uint64_t ver = 0;
  lmflow::Status st = graph_->update_node_options_ex(
      "analyze", options_json.c_str(), LMFLOW_OPTIONS_MERGE_PATCH, LMFLOW_TS_UNSET, &ver);
  if (!st.ok()) {
    if (error_out) *error_out = GraphError(graph_.get());
    return false;
  }
  options_version_.store(ver, std::memory_order_relaxed);
  if (new_version_out) *new_version_out = ver;
  return true;
}

bool VisionEngine::UpdateResizeDimensions(int width, int height, uint64_t* new_version_out,
                                          std::string* error_out) {
  if (width < 32 || height < 32 || width > 1920 || height > 1920) {
    if (error_out) *error_out = "resize dimensions out of bounds [32, 1920]";
    return false;
  }
  std::lock_guard<std::mutex> lock(lifecycle_mu_);
  if (!graph_) {
    if (error_out) *error_out = "VisionEngine not started";
    return false;
  }
  char patch[128];
  std::snprintf(patch, sizeof(patch), "{\"width\":%d,\"height\":%d}", width, height);
  uint64_t ver = 0;
  lmflow::Status st = graph_->update_node_options_ex(
      "preprocess", patch, LMFLOW_OPTIONS_MERGE_PATCH, LMFLOW_TS_UNSET, &ver);
  if (!st.ok()) {
    if (error_out) *error_out = GraphError(graph_.get());
    return false;
  }
  resize_version_.store(ver, std::memory_order_relaxed);
  if (new_version_out) *new_version_out = ver;
  return true;
}

VisionEngineStats VisionEngine::Stats() const {
  std::lock_guard<std::mutex> lock(lifecycle_mu_);
  VisionEngineStats s;
  s.submitted = submitted_.load(std::memory_order_relaxed);
  s.dropped_backpressure = dropped_.load(std::memory_order_relaxed);
  s.polled = polled_.load(std::memory_order_relaxed);
  s.options_version = options_version_.load(std::memory_order_relaxed);
  s.resize_version = resize_version_.load(std::memory_order_relaxed);
  s.last_latency_ms = static_cast<double>(last_latency_us_.load(std::memory_order_relaxed)) / 1000.0;
  s.running = running_;
  s.paused = paused_;
  return s;
}

}  // namespace lmflow_ios_vision
