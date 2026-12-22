#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <shared_mutex>
#include <string>

#include <lmflow/flow.hpp>

namespace lmflow_camerax {

enum class SubmitStatus : int32_t {
  // Frame entered the LMFlow graph; release_fn will fire when processing completes or drops.
  kAccepted = 0,
  // Frame was rejected by backpressure / shutdown AFTER packet adoption;
  // lmflow_input_try_send already invoked release_fn, so caller must NOT double-close.
  kDropped = 1,
  // Engine was paused/invalid or buffer adoption failed BEFORE packet ownership transfer;
  // release_fn was NOT invoked, so caller owns cleanup and must close the camera frame.
  kNotAdopted = 2,
};

struct EngineStats {
  uint64_t session_count = 0;
  uint64_t submitted_frames = 0;
  uint64_t ingress_drops = 0;
  uint64_t metrics_poller_drops = 0;
  uint64_t overlay_poller_drops = 0;
  uint64_t total_queued = 0;
  int64_t active_leases = 0;
  double preprocess_avg_us = 0.0;
  int64_t preprocess_max_us = 0;
  double analyze_avg_us = 0.0;
  int64_t analyze_max_us = 0;
  uint64_t analyze_processed = 0;
};

struct PolledFrame {
  bool has_metrics = false;
  bool has_overlay = false;
  std::string metrics_json;
  lmflow::Packet overlay_packet;
  EngineStats stats;
};

// Thread-safe host wrapper around an LMFlow Graph running the real-time camera pipeline.
//   - SubmitZeroCopyFrame() is non-blocking (uses lmflow_input_try_send).
//   - PollLatest() is non-blocking (uses bounded LMFLOW_POLLER_LATEST pollers).
//   - Pause() / Resume() cleanly drain all in-flight zero-copy frames and reuse the
//     initialized graph across Activity pause/resume/rotation via lmflow_graph_reset().
class VisionEngine {
 public:
  static std::unique_ptr<VisionEngine> Create(const std::string& yaml, std::string* error_out);
  ~VisionEngine();

  VisionEngine(const VisionEngine&) = delete;
  VisionEngine& operator=(const VisionEngine&) = delete;

  // Shared counter tracked by external zero-copy release callbacks.
  std::shared_ptr<std::atomic<int64_t>> active_leases() const { return active_leases_; }

  SubmitStatus SubmitZeroCopyFrame(
      const LMFlowBuffer& buffer,
      int64_t timestamp_us,
      LMFlowBufferReleaseFn release_fn,
      void* user_data);

  // Drains all in-flight frames (invoking every pending release_fn) and transitions
  // the graph to Terminated so Resume() can call lmflow_graph_reset().
  bool Pause(int64_t timeout_ms = 2000);

  // Calls lmflow_graph_reset() + lmflow_graph_start() without rebuilding the graph.
  bool Resume(std::string* error_out = nullptr);

  // Zero-downtime live option update (merge patch or full replace, immediate or at
  // effective_ts) without pausing or rebuilding the graph.
  bool UpdateNodeOptions(
      const std::string& node_name,
      const std::string& options_json,
      uint32_t mode = LMFLOW_OPTIONS_MERGE_PATCH,
      int64_t effective_ts = LMFLOW_TS_UNSET,
      uint64_t* version_out = nullptr,
      std::string* error_out = nullptr);

  // Returns the active committed options JSON and version for a node.
  bool NodeOptionsJson(
      const std::string& node_name,
      std::string* json_out,
      uint64_t* version_out = nullptr,
      std::string* error_out = nullptr) const;

  // Non-blocking poll for the newest metrics JSON, overlay buffer, and engine telemetry.
  PolledFrame PollLatest();

  EngineStats SnapshotStats();
  bool IsRunning() const { return accepting_.load(std::memory_order_acquire); }

  static std::string BuildTelemetryJson(const PolledFrame& frame);

 private:
  enum class State { kRunning, kPaused, kDestroyed };

  VisionEngine() = default;
  int64_t NextMonotonicTimestampUs(int64_t requested_us);
  void DrainPollersLocked();
  EngineStats SnapshotStatsLocked() const;

  mutable std::shared_mutex lifecycle_mu_;
  State state_ = State::kPaused;
  std::atomic<bool> accepting_{false};

  LMFlowGraph* graph_ = nullptr;
  LMFlowInput* input_ = nullptr;
  LMFlowPoller* metrics_poller_ = nullptr;
  LMFlowPoller* overlay_poller_ = nullptr;

  std::shared_ptr<std::atomic<int64_t>> active_leases_ =
      std::make_shared<std::atomic<int64_t>>(0);

  std::atomic<int64_t> last_ts_us_{-1};
  std::atomic<uint64_t> session_count_{0};
  std::atomic<uint64_t> submitted_frames_{0};
  std::atomic<uint64_t> ingress_drops_{0};
};

}  // namespace lmflow_camerax
