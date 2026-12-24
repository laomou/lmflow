#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "frame_adapter.hpp"
#include "lmflow/flow.hpp"

namespace lmflow_ios_vision {

enum class SubmitResult : int32_t {
  kOk = 0,
  kDroppedBackpressure = 1,
  kNotRunning = 2,
  kError = 3,
};

struct VisionResultFrame {
  int32_t width = 0;
  int32_t height = 0;
  int64_t timestamp_us = 0;
  std::string metrics_json;
  std::vector<uint8_t> rgba_bytes;
};

struct VisionEngineStats {
  uint64_t submitted = 0;
  uint64_t dropped_backpressure = 0;
  uint64_t polled = 0;
  uint64_t options_version = 0;
  uint64_t resize_version = 0;
  double last_latency_ms = 0.0;
  bool running = false;
  bool paused = false;
};

class VisionEngine {
 public:
  VisionEngine();
  ~VisionEngine();

  VisionEngine(const VisionEngine&) = delete;
  VisionEngine& operator=(const VisionEngine&) = delete;

  bool Start(const std::string& pipeline_yaml, std::string* error_out = nullptr);
  void Stop();
  bool Pause(std::string* error_out = nullptr);
  bool Resume(std::string* error_out = nullptr);

  SubmitResult SubmitLumaZeroCopy(const uint8_t* y_ptr, int width, int height,
                                  int64_t row_stride_bytes, int64_t timestamp_us,
                                  FrameReleaseFn release_fn, void* release_ctx,
                                  std::string* error_out = nullptr);

  SubmitResult SubmitColor4ZeroCopy(const uint8_t* ptr, int width, int height,
                                    int64_t row_stride_bytes, bool is_bgra,
                                    int64_t timestamp_us, FrameReleaseFn release_fn,
                                    void* release_ctx, std::string* error_out = nullptr);

  SubmitResult SubmitSyntheticFrame(int width, int height, bool color_bgra,
                                    std::string* error_out = nullptr);

  bool PollLatest(VisionResultFrame* out, std::string* error_out = nullptr);

  bool UpdateAnalyzeOptionsJson(const std::string& options_json, uint64_t* new_version_out = nullptr,
                                std::string* error_out = nullptr);
  bool UpdateResizeDimensions(int width, int height, uint64_t* new_version_out = nullptr,
                              std::string* error_out = nullptr);

  VisionEngineStats Stats() const;

 private:
  bool AttachPortsAndStartLocked(std::string* error_out);
  void DrainAndCloseInputLocked();
  SubmitResult SubmitAdoptedPacketLocked(lmflow::Packet&& pkt, int64_t ts_us,
                                         std::string* error_out);
  int64_t NextMonotonicTimestampLocked(int64_t requested_us);

  mutable std::mutex lifecycle_mu_;
  mutable std::mutex submit_mu_;
  mutable std::mutex poll_mu_;

  std::unique_ptr<lmflow::Graph> graph_;
  std::unique_ptr<lmflow::Input> input_;
  std::unique_ptr<lmflow::Poller> metrics_poller_;
  std::unique_ptr<lmflow::Poller> overlay_poller_;

  std::string pipeline_yaml_;
  bool running_ = false;
  bool paused_ = false;
  int64_t last_ts_us_ = 0;
  uint64_t synthetic_frame_idx_ = 0;

  std::atomic<uint64_t> submitted_{0};
  std::atomic<uint64_t> dropped_{0};
  std::atomic<uint64_t> polled_{0};
  std::atomic<uint64_t> options_version_{0};
  std::atomic<uint64_t> resize_version_{0};
  std::atomic<int64_t> last_submit_wall_us_{0};
  std::atomic<int64_t> last_latency_us_{0};

  std::string last_metrics_json_;
};

}  // namespace lmflow_ios_vision
