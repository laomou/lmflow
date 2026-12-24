#ifndef LMFLOW_HARMONYOS_FRAME_ADAPTER_HPP_
#define LMFLOW_HARMONYOS_FRAME_ADAPTER_HPP_

#include <cstddef>
#include <cstdint>
#include <string>

#include "lmflow/flow.hpp"

namespace lmflow_harmonyos {

enum class FramePixelFormat : int32_t {
  kUnknown = 0,
  kRgba8888 = 1,
  kYuv420SpNv21 = 2,
  kYuv420SpNv12 = 3,
  kGray8 = 4,
};

enum class YuvConversionPolicy : int32_t {
  /// Default fast path on HarmonyOS devices exposing CAMERA_FORMAT_YUV_420_SP:
  /// adopts the Y (luma) plane directly as a 2D [H, W] U8 LMFlowBuffer with zero copies.
  kZeroCopyLuma = 0,
  /// Explicit CPU conversion fallback: decodes NV21/NV12 to owned [H, W, 4] RGBA U8
  /// and releases the camera buffer immediately before submitting to LMFlow.
  kConvertToRgba = 1,
};

const char* PixelFormatName(FramePixelFormat fmt);
const char* YuvPolicyName(YuvConversionPolicy policy);

/// Single-owner RAII lease for an external camera frame (e.g., OH_ImageNative + mapped
/// OH_NativeBuffer). Guarantees exact-once release whether adopted into LMFlowBuffer,
/// rejected by validation/backpressure, or dropped early.
class FrameLease {
 public:
  using ReleaseFn = void (*)(void*);

  FrameLease() = default;
  FrameLease(ReleaseFn release_fn, void* user_data)
      : release_fn_(release_fn), user_data_(user_data) {}

  ~FrameLease() { ReleaseNow(); }

  FrameLease(const FrameLease&) = delete;
  FrameLease& operator=(const FrameLease&) = delete;

  FrameLease(FrameLease&& other) noexcept
      : release_fn_(other.release_fn_), user_data_(other.user_data_) {
    other.release_fn_ = nullptr;
    other.user_data_ = nullptr;
  }

  FrameLease& operator=(FrameLease&& other) noexcept {
    if (this != &other) {
      ReleaseNow();
      release_fn_ = other.release_fn_;
      user_data_ = other.user_data_;
      other.release_fn_ = nullptr;
      other.user_data_ = nullptr;
    }
    return *this;
  }

  bool Armed() const { return release_fn_ != nullptr; }
  ReleaseFn release_fn() const { return release_fn_; }
  void* user_data() const { return user_data_; }

  void ReleaseNow() {
    if (release_fn_) {
      ReleaseFn fn = release_fn_;
      void* ud = user_data_;
      release_fn_ = nullptr;
      user_data_ = nullptr;
      fn(ud);
    }
  }

  void Disarm() {
    release_fn_ = nullptr;
    user_data_ = nullptr;
  }

 private:
  ReleaseFn release_fn_ = nullptr;
  void* user_data_ = nullptr;
};

/// Zero-copy adopts an external [H, W, 4] U8 RGBA buffer into an LMFlow Packet.
/// On success, lease ownership transfers to the Packet's release callback (zero heap alloc).
/// On failure, lease is released immediately before returning false.
bool AdoptRgbaZeroCopy(const uint8_t* data, int32_t width, int32_t height,
                       int64_t row_stride, int64_t pixel_stride,
                       int64_t timestamp_us, FrameLease&& lease,
                       lmflow::Packet* out_packet, std::string* out_error);

/// Zero-copy adopts an external 2D [H, W] U8 luma / Y-plane buffer (e.g. HarmonyOS
/// CAMERA_FORMAT_YUV_420_SP component 0) into an LMFlow Packet without copying pixels.
/// On success, lease ownership transfers to the Packet's release callback (zero heap alloc).
/// On failure, lease is released immediately before returning false.
bool AdoptLumaPlaneZeroCopy(const uint8_t* y_data, int32_t width, int32_t height,
                            int64_t row_stride, int64_t pixel_stride,
                            int64_t timestamp_us, FrameLease&& lease,
                            lmflow::Packet* out_packet, std::string* out_error);

/// Explicit, bounds-checked BT.601 YUV420SP (NV21 or NV12) -> [H, W, 4] U8 RGBA
/// conversion into an engine-owned LMFlowBuffer packet.
/// Always releases lease before returning so the camera surface buffer is returned
/// immediately regardless of downstream graph latency.
bool ConvertYuv420SpToRgbaPacket(const uint8_t* y_data, int64_t y_row_stride,
                                 int64_t y_pixel_stride, const uint8_t* uv_data,
                                 int64_t uv_row_stride, int64_t uv_pixel_stride,
                                 int32_t width, int32_t height, bool is_nv21,
                                 int64_t timestamp_us, FrameLease&& lease,
                                 lmflow::Packet* out_packet, std::string* out_error);

}  // namespace lmflow_harmonyos

#endif  // LMFLOW_HARMONYOS_FRAME_ADAPTER_HPP_
