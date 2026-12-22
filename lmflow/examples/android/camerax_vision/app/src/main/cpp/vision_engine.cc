#include "vision_engine.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>

#include "vision_kernel.hpp"

namespace lmflow_camerax {

namespace {

void DrainPoller(LMFlowPoller* poller) {
  if (!poller) return;
  while (true) {
    LMFlowPacket pkt{};
    const LMFlowStatus st = lmflow_poller_try_next_status(poller, &pkt);
    if (st != LMFLOW_OK) break;
    lmflow_packet_drop(&pkt);
  }
}

}  // namespace

std::unique_ptr<VisionEngine> VisionEngine::Create(
    const std::string& yaml, std::string* error_out) {
  RegisterCameraVisionKernels();

  std::unique_ptr<VisionEngine> engine(new VisionEngine());
  engine->graph_ = lmflow_graph_new();
  if (!engine->graph_) {
    if (error_out) *error_out = "lmflow_graph_new returned null";
    return nullptr;
  }

  LMFlowStatus st = lmflow_graph_init_from_yaml(engine->graph_, yaml.c_str());
  if (st != LMFLOW_OK) {
    if (error_out) {
      const char* err = lmflow_last_error();
      *error_out = (err && err[0]) ? err : "lmflow_graph_init_from_yaml failed";
    }
    return nullptr;
  }

  engine->input_ = lmflow_graph_input(engine->graph_, "camera_rgba");
  if (!engine->input_) {
    if (error_out) *error_out = lmflow_last_error();
    return nullptr;
  }

  // Bounded LATEST pollers ensure UI consumption never stalls native worker threads.
  engine->metrics_poller_ = lmflow_graph_add_poller_bounded(
      engine->graph_, "metrics_json", 1, LMFLOW_POLLER_LATEST);
  engine->overlay_poller_ = lmflow_graph_add_poller_bounded(
      engine->graph_, "edge_rgba", 1, LMFLOW_POLLER_LATEST);
  if (!engine->metrics_poller_ || !engine->overlay_poller_) {
    if (error_out) *error_out = lmflow_last_error();
    return nullptr;
  }

  st = lmflow_graph_start(engine->graph_);
  if (st != LMFLOW_OK) {
    if (error_out) *error_out = lmflow_last_error();
    return nullptr;
  }

  engine->session_count_.store(1, std::memory_order_relaxed);
  engine->last_ts_us_.store(-1, std::memory_order_relaxed);
  engine->state_ = State::kRunning;
  engine->accepting_.store(true, std::memory_order_release);
  return engine;
}

VisionEngine::~VisionEngine() {
  accepting_.store(false, std::memory_order_release);
  std::unique_lock<std::shared_mutex> lock(lifecycle_mu_);
  if (graph_ && state_ == State::kRunning) {
    lmflow_graph_close_all_inputs(graph_);
    if (lmflow_graph_wait_done_timeout(graph_, 1500) == LMFLOW_ERR_TIMEOUT) {
      lmflow_graph_cancel(graph_);
      lmflow_graph_wait_done(graph_);
    }
  }
  DrainPollersLocked();
  if (input_) {
    lmflow_input_free(input_);
    input_ = nullptr;
  }
  if (metrics_poller_) {
    lmflow_poller_free(metrics_poller_);
    metrics_poller_ = nullptr;
  }
  if (overlay_poller_) {
    lmflow_poller_free(overlay_poller_);
    overlay_poller_ = nullptr;
  }
  if (graph_) {
    lmflow_graph_free(graph_);
    graph_ = nullptr;
  }
  state_ = State::kDestroyed;
}

int64_t VisionEngine::NextMonotonicTimestampUs(int64_t requested_us) {
  int64_t candidate = std::max<int64_t>(0, requested_us);
  int64_t prev = last_ts_us_.load(std::memory_order_relaxed);
  while (true) {
    const int64_t next = (candidate > prev) ? candidate : (prev + 1);
    if (last_ts_us_.compare_exchange_weak(
            prev, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
      return next;
    }
  }
}

SubmitStatus VisionEngine::SubmitZeroCopyFrame(
    const LMFlowBuffer& buffer,
    int64_t timestamp_us,
    LMFlowBufferReleaseFn release_fn,
    void* user_data) {
  if (!accepting_.load(std::memory_order_acquire)) {
    return SubmitStatus::kNotAdopted;
  }

  std::shared_lock<std::shared_mutex> lock(lifecycle_mu_);
  if (state_ != State::kRunning || !input_) {
    return SubmitStatus::kNotAdopted;
  }

  const int64_t ts = NextMonotonicTimestampUs(timestamp_us);
  LMFlowPacket raw = lmflow_packet_adopt_buffer(&buffer, ts, release_fn, user_data);
  if (raw.payload == nullptr) {
    // Per flow.h contract, adopt failure does NOT invoke release_fn.
    return SubmitStatus::kNotAdopted;
  }

  // Per flow.h contract, lmflow_input_try_send ALWAYS consumes packet ownership
  // (and triggers release_fn immediately if the frame is rejected/dropped).
  const LMFlowStatus st = lmflow_input_try_send(input_, raw);
  if (st == LMFLOW_OK) {
    submitted_frames_.fetch_add(1, std::memory_order_relaxed);
    return SubmitStatus::kAccepted;
  }

  ingress_drops_.fetch_add(1, std::memory_order_relaxed);
  return SubmitStatus::kDropped;
}

bool VisionEngine::Pause(int64_t timeout_ms) {
  accepting_.store(false, std::memory_order_release);
  std::unique_lock<std::shared_mutex> lock(lifecycle_mu_);
  if (!graph_ || state_ == State::kDestroyed) return false;
  if (state_ == State::kPaused) return true;

  lmflow_graph_close_all_inputs(graph_);
  LMFlowStatus st = lmflow_graph_wait_done_timeout(graph_, timeout_ms);
  if (st == LMFLOW_ERR_TIMEOUT) {
    lmflow_graph_cancel(graph_);
    st = lmflow_graph_wait_done(graph_);
  }

  DrainPollersLocked();
  state_ = State::kPaused;
  return st == LMFLOW_OK || st == LMFLOW_ERR_CANCELLED;
}

bool VisionEngine::Resume(std::string* error_out) {
  std::unique_lock<std::shared_mutex> lock(lifecycle_mu_);
  if (!graph_ || state_ == State::kDestroyed) {
    if (error_out) *error_out = "engine already destroyed";
    return false;
  }
  if (state_ == State::kRunning) return true;

  // Reuse initialized kernels, side packets, and pollers across Activity resume/rotation.
  LMFlowStatus st = lmflow_graph_reset(graph_);
  if (st != LMFLOW_OK) {
    if (error_out) *error_out = lmflow_last_error();
    return false;
  }
  st = lmflow_graph_start(graph_);
  if (st != LMFLOW_OK) {
    if (error_out) *error_out = lmflow_last_error();
    return false;
  }

  last_ts_us_.store(-1, std::memory_order_relaxed);
  session_count_.fetch_add(1, std::memory_order_relaxed);
  state_ = State::kRunning;
  accepting_.store(true, std::memory_order_release);
  return true;
}

bool VisionEngine::UpdateNodeOptions(
    const std::string& node_name,
    const std::string& options_json,
    uint32_t mode,
    int64_t effective_ts,
    uint64_t* version_out,
    std::string* error_out) {
  std::shared_lock<std::shared_mutex> lock(lifecycle_mu_);
  if (!graph_ || state_ == State::kDestroyed) {
    if (error_out) *error_out = "engine already destroyed";
    return false;
  }
  const LMFlowStatus st = lmflow_graph_update_node_options_ex(
      graph_, node_name.c_str(), options_json.c_str(), mode, effective_ts, version_out);
  if (st != LMFLOW_OK) {
    if (error_out) {
      const char* err = lmflow_last_error();
      *error_out = (err && err[0]) ? err : "lmflow_graph_update_node_options_ex failed";
    }
    return false;
  }
  return true;
}

bool VisionEngine::NodeOptionsJson(
    const std::string& node_name,
    std::string* json_out,
    uint64_t* version_out,
    std::string* error_out) const {
  std::shared_lock<std::shared_mutex> lock(lifecycle_mu_);
  if (!graph_ || state_ == State::kDestroyed) {
    if (error_out) *error_out = "engine already destroyed";
    return false;
  }
  const char* raw = nullptr;
  const LMFlowStatus st = lmflow_graph_node_options_json(
      graph_, node_name.c_str(), json_out ? &raw : nullptr, version_out);
  if (st != LMFLOW_OK) {
    if (error_out) {
      const char* err = lmflow_last_error();
      *error_out = (err && err[0]) ? err : "lmflow_graph_node_options_json failed";
    }
    return false;
  }
  if (json_out) {
    json_out->assign(raw ? raw : "");
  }
  return true;
}

PolledFrame VisionEngine::PollLatest() {
  PolledFrame out;
  std::shared_lock<std::shared_mutex> lock(lifecycle_mu_);
  if (!graph_ || state_ == State::kDestroyed) return out;

  if (metrics_poller_) {
    LMFlowPacket raw{};
    if (lmflow_poller_try_next_status(metrics_poller_, &raw) == LMFLOW_OK) {
      lmflow::Packet pkt = lmflow::Packet::Adopt(raw);
      const char* str = nullptr;
      if (pkt.AsStr(&str) && str) {
        out.metrics_json.assign(str);
        out.has_metrics = true;
      }
    }
  }

  if (overlay_poller_) {
    LMFlowPacket raw{};
    if (lmflow_poller_try_next_status(overlay_poller_, &raw) == LMFLOW_OK) {
      out.overlay_packet = lmflow::Packet::Adopt(raw);
      out.has_overlay = !out.overlay_packet.IsEmpty();
    }
  }

  out.stats = SnapshotStatsLocked();
  return out;
}

EngineStats VisionEngine::SnapshotStats() {
  std::shared_lock<std::shared_mutex> lock(lifecycle_mu_);
  if (!graph_ || state_ == State::kDestroyed) return {};
  return SnapshotStatsLocked();
}

void VisionEngine::DrainPollersLocked() {
  DrainPoller(metrics_poller_);
  DrainPoller(overlay_poller_);
}

EngineStats VisionEngine::SnapshotStatsLocked() const {
  EngineStats s;
  s.session_count = session_count_.load(std::memory_order_relaxed);
  s.submitted_frames = submitted_frames_.load(std::memory_order_relaxed);
  s.ingress_drops = ingress_drops_.load(std::memory_order_relaxed);
  s.active_leases = active_leases_->load(std::memory_order_relaxed);
  if (metrics_poller_) {
    s.metrics_poller_drops = lmflow_poller_dropped_count(metrics_poller_);
  }
  if (overlay_poller_) {
    s.overlay_poller_drops = lmflow_poller_dropped_count(overlay_poller_);
  }
  if (graph_) {
    s.total_queued = static_cast<uint64_t>(lmflow_graph_total_queued(graph_));
    const size_t n = lmflow_graph_num_nodes(graph_);
    for (size_t i = 0; i < n; ++i) {
      LMFlowNodeStats ns{};
      ns.struct_size = sizeof(ns);
      if (!lmflow_graph_node_stats(graph_, i, &ns) || !ns.node_name) continue;
      const double avg = ns.processed > 0
          ? static_cast<double>(ns.total_process_us) / static_cast<double>(ns.processed)
          : 0.0;
      if (std::strcmp(ns.node_name, "preprocess") == 0) {
        s.preprocess_avg_us = avg;
        s.preprocess_max_us = ns.max_process_us;
      } else if (std::strcmp(ns.node_name, "analyze") == 0) {
        s.analyze_avg_us = avg;
        s.analyze_max_us = ns.max_process_us;
        s.analyze_processed = ns.processed;
      }
    }
  }
  return s;
}

std::string VisionEngine::BuildTelemetryJson(const PolledFrame& frame) {
  char buf[768];
  const EngineStats& s = frame.stats;
  std::snprintf(
      buf, sizeof(buf),
      R"JSON({"has_metrics":%s,"has_overlay":%s,"session":%llu,"submitted":%llu,"processed":%llu,"ingress_drops":%llu,"poller_drops":%llu,"queued":%llu,"active_leases":%lld,"preprocess_avg_us":%.1f,"preprocess_max_us":%lld,"analyze_avg_us":%.1f,"analyze_max_us":%lld,"metrics":%s})JSON",
      frame.has_metrics ? "true" : "false",
      frame.has_overlay ? "true" : "false",
      static_cast<unsigned long long>(s.session_count),
      static_cast<unsigned long long>(s.submitted_frames),
      static_cast<unsigned long long>(s.analyze_processed),
      static_cast<unsigned long long>(s.ingress_drops),
      static_cast<unsigned long long>(std::max(s.metrics_poller_drops, s.overlay_poller_drops)),
      static_cast<unsigned long long>(s.total_queued),
      static_cast<long long>(s.active_leases),
      s.preprocess_avg_us,
      static_cast<long long>(s.preprocess_max_us),
      s.analyze_avg_us,
      static_cast<long long>(s.analyze_max_us),
      frame.has_metrics ? frame.metrics_json.c_str() : "null");
  return std::string(buf);
}

}  // namespace lmflow_camerax
