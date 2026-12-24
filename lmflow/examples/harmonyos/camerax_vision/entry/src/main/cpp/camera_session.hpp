#ifndef LMFLOW_HARMONYOS_CAMERA_SESSION_HPP_
#define LMFLOW_HARMONYOS_CAMERA_SESSION_HPP_

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

#include <multimedia/image_framework/image/image_receiver_native.h>
#include <ohcamera/camera.h>
#include <ohcamera/camera_input.h>
#include <ohcamera/camera_manager.h>
#include <ohcamera/capture_session.h>
#include <ohcamera/preview_output.h>

#include "vision_engine.hpp"

namespace lmflow_harmonyos {

struct CameraStartOptions {
  // Surface ID from ArkTS XComponentController.getXComponentSurfaceId().
  // Optional: when empty, CameraSession runs analysis-only preview into
  // OH_ImageReceiverNative without a live display surface.
  std::string preview_surface_id;
  // "back" (default) or "front".
  std::string facing = "back";
  int32_t target_width = 640;
  int32_t target_height = 480;
  // OH_ImageReceiverNative BufferQueue capacity. OpenHarmony recommends 4-8 so
  // in-flight zero-copy OH_ImageNative leases inside LMFlow do not stall camera
  // frame delivery.
  int32_t receiver_capacity = 6;
};

struct CameraSessionInfo {
  bool running = false;
  std::string facing = "back";
  std::string format = "unknown";
  int32_t width = 0;
  int32_t height = 0;
  int64_t active_image_leases = 0;
  int64_t frames_received = 0;
  int64_t receiver_errors = 0;
};

// Native C++ HarmonyOS CameraKit + OH_ImageReceiverNative capture controller.
//
// Hot-path architecture:
//   CameraKit CaptureSession
//     ├─> PreviewOutput #1 (optional) -> ArkTS XComponent live camera surface
//     └─> PreviewOutput #2            -> OH_ImageReceiverNative surface
//           └─> OnImageAvailable (native C++ callback, NEVER crosses NAPI)
//                 └─> OH_ImageReceiverNative_ReadLatestImage
//                       └─> OH_NativeBuffer_Map -> VisionEngine::TrySubmit*
//                             (zero-copy LMFlowBuffer with single-owner
//                              OH_NativeBuffer_Unmap + OH_ImageNative_Release)
class CameraSession {
 public:
  struct CallbackState {
    CameraSession* session = nullptr;
    std::mutex mu;
    std::condition_variable cv;
    bool stopping = false;
    int32_t in_flight = 0;
  };

  explicit CameraSession(VisionEngine* engine);
  ~CameraSession();

  CameraSession(const CameraSession&) = delete;
  CameraSession& operator=(const CameraSession&) = delete;

  bool Start(const CameraStartOptions& opts, std::string* out_error = nullptr);
  void Stop();
  bool IsRunning() const;
  CameraSessionInfo GetInfo() const;

 private:
  static void OnImageAvailable(OH_ImageReceiverNative* receiver);
  void HandleImageAvailable(OH_ImageReceiverNative* receiver);
  void CleanupLocked();

  VisionEngine* engine_ = nullptr;
  mutable std::mutex mu_;

  Camera_Manager* camera_manager_ = nullptr;
  Camera_Device* cameras_ = nullptr;
  uint32_t camera_count_ = 0;
  Camera_OutputCapability* capability_ = nullptr;
  Camera_Input* camera_input_ = nullptr;
  Camera_PreviewOutput* display_preview_ = nullptr;
  Camera_PreviewOutput* analysis_preview_ = nullptr;
  Camera_CaptureSession* capture_session_ = nullptr;
  OH_ImageReceiverNative* receiver_ = nullptr;
  std::shared_ptr<CallbackState> callback_state_;

  std::atomic<bool> running_{false};
  std::shared_ptr<std::atomic<int64_t>> active_leases_;
  std::atomic<int64_t> frames_received_{0};
  std::atomic<int64_t> receiver_errors_{0};

  std::string active_facing_ = "back";
  std::string active_format_ = "unknown";
  int32_t active_width_ = 0;
  int32_t active_height_ = 0;
};

}  // namespace lmflow_harmonyos

#endif  // LMFLOW_HARMONYOS_CAMERA_SESSION_HPP_
