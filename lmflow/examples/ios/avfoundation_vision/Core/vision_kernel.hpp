#ifndef LMFLOW_IOS_VISION_KERNEL_HPP_
#define LMFLOW_IOS_VISION_KERNEL_HPP_

#include <cstdint>
#include <string>
#include <vector>

#include "lmflow/flow.hpp"

namespace lmflow_ios_vision {

constexpr const char* kCameraVisionKernelName = "CameraVisionKernel";

enum class VisionMode {
  kEdges,
  kMotion,
  kThermal,
  kLuma,
  kPassthrough,
};

enum class ColorInputFormat {
  kBgra,
  kRgba,
};

struct VisionKernelOptions {
  VisionMode mode = VisionMode::kEdges;
  int edge_threshold = 48;    // [1, 255]
  int motion_threshold = 22;  // [1, 255]
  int overlay_alpha = 190;    // [0, 255]
  double contrast = 1.0;      // [0.25, 4.0]
  ColorInputFormat input_format = ColorInputFormat::kBgra;
};

struct VisionFrameMetrics {
  int width = 0;
  int height = 0;
  int channels = 0;
  int64_t timestamp_us = 0;
  double mean_luma = 0.0;
  double edge_ratio = 0.0;
  double motion_score = 0.0;
  int roi_peak_x = 0;
  int roi_peak_y = 0;
  const char* mode = "edges";
};

const char* VisionModeName(VisionMode mode) noexcept;
bool ParseVisionMode(const char* name, VisionMode* out) noexcept;
const char* ColorInputFormatName(ColorInputFormat format) noexcept;
bool ParseColorInputFormat(const char* name, ColorInputFormat* out) noexcept;

// Registers CameraVisionKernel with LMFlow once per process (thread-safe).
void RegisterCameraVisionKernel();

// Real-time mobile vision kernel accepting 2D [H, W] U8 luma planes (CoreVideo NV12 Y-plane)
// or 3D [H, W, 3|4] U8 color frames (CoreVideo 32BGRA or RGBA), supporting arbitrary positive
// row/pixel strides and zero-downtime OnOptionsUpdated live control with atomic rollback.
class CameraVisionKernel final : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c);

  lmflow::Status Initialize(lmflow::Context& cc) override;
  lmflow::Status BeginRun(lmflow::Context& cc) override;
  lmflow::Status OnOptionsUpdated(lmflow::Context& cc) override;
  lmflow::Status Process(lmflow::Context& cc) override;
  lmflow::Status EndRun(lmflow::Context& cc) override;

 private:
  lmflow::Status ParseOptions(lmflow::Context& cc, VisionKernelOptions* out) const;

  VisionKernelOptions options_{};
  std::vector<uint8_t> luma_scratch_;
  std::vector<uint8_t> prev_luma_;
  int prev_width_ = 0;
  int prev_height_ = 0;
};

}  // namespace lmflow_ios_vision

#endif  // LMFLOW_IOS_VISION_KERNEL_HPP_
