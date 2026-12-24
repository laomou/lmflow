#ifndef LMFLOW_HARMONYOS_VISION_ENGINE_HPP_
#define LMFLOW_HARMONYOS_VISION_ENGINE_HPP_

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <vector>

#include "frame_adapter.hpp"
#include "lmflow/flow.hpp"
#include "vision_kernel.hpp"

namespace lmflow_harmonyos {

struct VisionMetrics {
  uint64_t submitted_frames = 0;
  uint64_t dropped_frames = 0;
  uint64_t processed_frames = 0;
  uint64_t zero_copy_frames = 0;
  uint64_t converted_frames = 0;
  uint64_t poller_dropped_frames = 0;

  double fps = 0.0;
  double last_latency_ms = 0.0;
  double avg_latency_ms = 0.0;
  double proc_ms = 0.0;

  double edge_ratio = 0.0;
  double motion_score = 0.0;
  bool roi_detected = false;
  double roi_x = 0.0;
  double roi_y = 0.0;
  double roi_w = 0.0;
  double roi_h = 0.0;

  int32_t input_width = 0;
  int32_t input_height = 0;
  int32_t overlay_width = 320;
  int32_t overlay_height = 240;
  uint64_t overlay_seq = 0;

  std::string active_mode = "edges";
  int32_t edge_threshold = 48;
  int32_t motion_threshold = 22;
  int32_t overlay_alpha = 185;
  int32_t resize_width = 320;
  int32_t resize_height = 240;
  uint64_t vision_options_version = 0;
  uint64_t resize_options_version = 0;

  std::string pixel_format = "IDLE";
  std::string yuv_policy = "zero_copy_luma";
  bool running = false;
  bool paused = false;
  std::string last_error;
};

struct OptionUpdateResult {
  bool ok = false;
  uint64_t version = 0;
  std::string error;
};

enum class OverlayPollStatus : int32_t {
  kNoNewFrame = 0,
  kUpdated = 1,
  kBufferTooSmall = 2,
};

/// Portable real-time vision runtime owning an LMFlow Graph, bounded input ingress,
/// non-blocking LATEST output pollers, zero-downtime live options, and Graph::reset()
/// pause/resume lifecycle.
class VisionEngine {
 public:
  VisionEngine();
  ~VisionEngine();

  VisionEngine(const VisionEngine&) = delete;
  VisionEngine& operator=(const VisionEngine&) = delete;

  bool Init(const std::string& yaml_text, std::string* out_error = nullptr);
  void Destroy();

  bool Pause(std::string* out_error = nullptr);
  bool Resume(std::string* out_error = nullptr);

  bool IsInitialized() const;
  bool IsRunning() const;
  bool IsPaused() const;

  void SetYuvPolicy(YuvConversionPolicy policy);
  YuvConversionPolicy GetYuvPolicy() const;

  bool TrySubmitRgbaZeroCopy(const uint8_t* data, int32_t width, int32_t height,
                             int64_t row_stride, int64_t pixel_stride,
                             int64_t timestamp_us, FrameLease&& lease);

  bool TrySubmitLumaZeroCopy(const uint8_t* y_data, int32_t width, int32_t height,
                             int64_t row_stride, int64_t pixel_stride,
                             int64_t timestamp_us, FrameLease&& lease,
                             FramePixelFormat source_format = FramePixelFormat::kGray8);

  bool TrySubmitYuv420Sp(const uint8_t* y_data, int64_t y_row_stride,
                         int64_t y_pixel_stride, const uint8_t* uv_data,
                         int64_t uv_row_stride, int64_t uv_pixel_stride,
                         int32_t width, int32_t height, bool is_nv21,
                         int64_t timestamp_us, FrameLease&& lease);

  OptionUpdateResult UpdateVisionOptions(const std::string& mode,
                                         int32_t edge_threshold,
                                         int32_t overlay_alpha,
                                         int32_t motion_threshold = -1);

  OptionUpdateResult UpdateResizeDimensions(int32_t width, int32_t height);

  bool GetNodeOptionsJson(const std::string& node_name, std::string* out_json,
                          uint64_t* out_version, std::string* out_error = nullptr) const;

  VisionMetrics PollMetrics();

  OverlayPollStatus PollOverlayRgba(uint8_t* dst, size_t dst_capacity,
                                    uint64_t last_seen_seq, int32_t* out_width,
                                    int32_t* out_height, uint64_t* out_seq);

  bool WaitUntilIdle(int64_t timeout_ms = 2000);

 private:
  bool SubmitPacketLocked(lmflow::Packet packet, int64_t timestamp_us,
                          int32_t input_width, int32_t input_height,
                          bool zero_copy, const char* fmt_label);
  int64_t NormalizeTimestampUs(int64_t candidate_us);
  void DrainMetricsLocked();
  void DrainOverlayLocked();
  void ParseKernelMetricsJsonLocked(const std::string& json, int64_t pkt_ts_us);
  void RecordError(const std::string& msg);

  mutable std::shared_mutex lifecycle_mu_;
  std::unique_ptr<lmflow::Graph> graph_;
  std::unique_ptr<lmflow::Input> input_;
  std::unique_ptr<lmflow::Poller> metrics_poller_;
  std::unique_ptr<lmflow::Poller> overlay_poller_;

  std::atomic<bool> initialized_{false};
  std::atomic<bool> running_{false};
  std::atomic<bool> paused_{false};
  std::atomic<int32_t> yuv_policy_{static_cast<int32_t>(YuvConversionPolicy::kZeroCopyLuma)};

  std::mutex ts_mu_;
  int64_t last_submit_ts_us_ = 0;

  std::atomic<uint64_t> submitted_frames_{0};
  std::atomic<uint64_t> dropped_frames_{0};
  std::atomic<uint64_t> zero_copy_frames_{0};
  std::atomic<uint64_t> converted_frames_{0};
  std::atomic<int32_t> last_input_w_{0};
  std::atomic<int32_t> last_input_h_{0};

  mutable std::mutex state_mu_;
  VisionMetrics metrics_{};
  std::chrono::steady_clock::time_point fps_window_start_{};
  uint64_t fps_window_frames_ = 0;
  double latency_sum_ms_ = 0.0;
  uint64_t latency_samples_ = 0;

  std::vector<uint8_t> latest_overlay_;
  int32_t latest_overlay_w_ = 0;
  int32_t latest_overlay_h_ = 0;
  uint64_t latest_overlay_seq_ = 0;
};

}  // namespace lmflow_harmonyos

#endif  // LMFLOW_HARMONYOS_VISION_ENGINE_HPP_
