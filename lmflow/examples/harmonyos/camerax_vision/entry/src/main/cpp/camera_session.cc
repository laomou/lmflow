#include "camera_session.hpp"

#include <hilog/log.h>
#include <multimedia/image_framework/image/image_common.h>
#include <multimedia/image_framework/image/image_native.h>
#include <native_buffer/native_buffer.h>

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <unordered_map>
#include <vector>

namespace lmflow_harmonyos {
namespace {

// OH_ImageReceiver_OnCallback has no user_data parameter, so we map
// receiver pointers to a ref-counted CallbackState guarded by a mutex.
std::mutex g_receiver_map_mu;
std::unordered_map<OH_ImageReceiverNative*, std::shared_ptr<CameraSession::CallbackState>>
    g_receiver_map;

struct OhosImageLease {
  OH_ImageNative* image = nullptr;
  OH_NativeBuffer* buffer = nullptr;
  std::shared_ptr<std::atomic<int64_t>> active_counter;
};

// Single-owner release callback invoked exact-once either by LMFlow when the
// last reference to the adopted LMFlowBuffer drops, or synchronously by
// FrameLease/VisionEngine when the frame is copied or dropped before adoption.
void ReleaseOhosImageLease(void* user_data) {
  auto* lease = static_cast<OhosImageLease*>(user_data);
  if (!lease) return;
  if (lease->buffer) {
    OH_NativeBuffer_Unmap(lease->buffer);
  }
  if (lease->image) {
    OH_ImageNative_Release(lease->image);
  }
  if (lease->active_counter) {
    lease->active_counter->fetch_sub(1, std::memory_order_relaxed);
  }
  delete lease;
}

const char* CameraFormatName(Camera_Format fmt) {
  switch (fmt) {
    case CAMERA_FORMAT_RGBA_8888:
      return "RGBA_8888";
    case CAMERA_FORMAT_YUV_420_SP:
      return "YUV_420_SP";
    case CAMERA_FORMAT_JPEG:
      return "JPEG";
    case CAMERA_FORMAT_YCBCR_P010:
      return "YCBCR_P010";
    case CAMERA_FORMAT_YCRCB_P010:
      return "YCRCB_P010";
    default:
      return "OTHER";
  }
}

FramePixelFormat MapNativeBufferFormat(int32_t nb_format, Camera_Format fallback_cam_fmt) {
  switch (nb_format) {
    case NATIVEBUFFER_PIXEL_FMT_RGBA_8888:
      return FramePixelFormat::kRgba8888;
    case NATIVEBUFFER_PIXEL_FMT_YCRCB_420_SP:
      return FramePixelFormat::kYuv420SpNv21;
    case NATIVEBUFFER_PIXEL_FMT_YCBCR_420_SP:
      return FramePixelFormat::kYuv420SpNv12;
    case NATIVEBUFFER_PIXEL_FMT_YCRCB_420_P:
    case NATIVEBUFFER_PIXEL_FMT_YCBCR_420_P:
      return FramePixelFormat::kGray8;
    default:
      if (fallback_cam_fmt == CAMERA_FORMAT_RGBA_8888) {
        return FramePixelFormat::kRgba8888;
      }
      // HarmonyOS CameraKit preview streams default to NV21 (YCrCb 4:2:0 SP).
      return FramePixelFormat::kYuv420SpNv21;
  }
}

bool SelectPreviewProfile(const Camera_OutputCapability* cap, int32_t target_w, int32_t target_h,
                          Camera_Profile* out_profile) {
  if (!cap || !cap->previewProfiles || cap->previewProfilesSize == 0 || !out_profile) {
    return false;
  }

  auto score_profile = [target_w, target_h](const Camera_Profile& p) -> int64_t {
    const int64_t dw = std::abs(static_cast<int64_t>(p.size.width) - target_w);
    const int64_t dh = std::abs(static_cast<int64_t>(p.size.height) - target_h);
    int64_t penalty = 0;
    if (p.format == CAMERA_FORMAT_YUV_420_SP) {
      penalty = 0;
    } else if (p.format == CAMERA_FORMAT_RGBA_8888) {
      penalty = 100;
    } else {
      penalty = 1000000;
    }
    if (p.size.width < 320 || p.size.height < 240) {
      penalty += 50000;
    }
    if (p.size.width > 1920 || p.size.height > 1080) {
      penalty += 20000;
    }
    return penalty + dw + dh;
  };

  int64_t best_score = std::numeric_limits<int64_t>::max();
  const Camera_Profile* best = nullptr;
  for (uint32_t i = 0; i < cap->previewProfilesSize; ++i) {
    const Camera_Profile* p = cap->previewProfiles[i];
    if (!p || p->size.width == 0 || p->size.height == 0) continue;
    const int64_t s = score_profile(*p);
    if (s < best_score) {
      best_score = s;
      best = p;
    }
  }
  if (!best) return false;
  *out_profile = *best;
  return true;
}

}  // namespace

CameraSession::CameraSession(VisionEngine* engine)
    : engine_(engine), active_leases_(std::make_shared<std::atomic<int64_t>>(0)) {}

CameraSession::~CameraSession() { Stop(); }

bool CameraSession::Start(const CameraStartOptions& opts, std::string* out_error) {
  std::lock_guard<std::mutex> lock(mu_);
  if (!engine_) {
    if (out_error) *out_error = "CameraSession requires a non-null VisionEngine";
    return false;
  }

  CleanupLocked();

  auto fail = [&](const std::string& msg) -> bool {
    OH_LOG_ERROR(LOG_APP, "CameraSession::Start failed: %{public}s", msg.c_str());
    CleanupLocked();
    if (out_error) *out_error = msg;
    return false;
  };

  Camera_ErrorCode cam_err = OH_Camera_GetCameraManager(&camera_manager_);
  if (cam_err != CAMERA_OK || !camera_manager_) {
    return fail("OH_Camera_GetCameraManager failed (code=" + std::to_string(cam_err) + ")");
  }

  cam_err = OH_CameraManager_GetSupportedCameras(camera_manager_, &cameras_, &camera_count_);
  if (cam_err != CAMERA_OK || !cameras_ || camera_count_ == 0) {
    return fail("No HarmonyOS cameras available (code=" + std::to_string(cam_err) + ")");
  }

  const Camera_Position wanted_pos =
      (opts.facing == "front") ? CAMERA_POSITION_FRONT : CAMERA_POSITION_BACK;
  uint32_t chosen_idx = 0;
  for (uint32_t i = 0; i < camera_count_; ++i) {
    if (cameras_[i].cameraPosition == wanted_pos) {
      chosen_idx = i;
      break;
    }
  }
  const Camera_Device& device = cameras_[chosen_idx];
  active_facing_ = (device.cameraPosition == CAMERA_POSITION_FRONT) ? "front" : "back";

  cam_err = OH_CameraManager_GetSupportedCameraOutputCapabilityWithSceneMode(
      camera_manager_, &device, NORMAL_PHOTO, &capability_);
  if (cam_err != CAMERA_OK || !capability_) {
    cam_err = OH_CameraManager_GetSupportedCameraOutputCapability(
        camera_manager_, &device, &capability_);
  }
  if (cam_err != CAMERA_OK || !capability_) {
    return fail("GetSupportedCameraOutputCapability failed (code=" + std::to_string(cam_err) + ")");
  }

  Camera_Profile profile{};
  if (!SelectPreviewProfile(capability_, opts.target_width, opts.target_height, &profile)) {
    return fail("Camera device exposes no usable preview profiles");
  }
  active_width_ = static_cast<int32_t>(profile.size.width);
  active_height_ = static_cast<int32_t>(profile.size.height);
  active_format_ = CameraFormatName(profile.format);

  OH_ImageReceiverOptions* rx_opts = nullptr;
  Image_ErrorCode img_err = OH_ImageReceiverOptions_Create(&rx_opts);
  if (img_err != IMAGE_SUCCESS || !rx_opts) {
    return fail("OH_ImageReceiverOptions_Create failed (code=" + std::to_string(img_err) + ")");
  }
  Image_Size rx_size{profile.size.width, profile.size.height};
  const int32_t capacity = std::clamp(opts.receiver_capacity, 2, 16);
  OH_ImageReceiverOptions_SetSize(rx_opts, rx_size);
  OH_ImageReceiverOptions_SetCapacity(rx_opts, capacity);
  img_err = OH_ImageReceiverNative_Create(rx_opts, &receiver_);
  OH_ImageReceiverOptions_Release(rx_opts);
  if (img_err != IMAGE_SUCCESS || !receiver_) {
    return fail("OH_ImageReceiverNative_Create failed (code=" + std::to_string(img_err) + ")");
  }

  uint64_t rx_surface_id_num = 0;
  img_err = OH_ImageReceiverNative_GetReceivingSurfaceId(receiver_, &rx_surface_id_num);
  if (img_err != IMAGE_SUCCESS || rx_surface_id_num == 0) {
    return fail("OH_ImageReceiverNative_GetReceivingSurfaceId failed (code=" +
                std::to_string(img_err) + ")");
  }
  const std::string rx_surface_id = std::to_string(rx_surface_id_num);

  callback_state_ = std::make_shared<CallbackState>();
  callback_state_->session = this;
  {
    std::lock_guard<std::mutex> map_lock(g_receiver_map_mu);
    g_receiver_map[receiver_] = callback_state_;
  }
  img_err = OH_ImageReceiverNative_On(receiver_, &CameraSession::OnImageAvailable);
  if (img_err != IMAGE_SUCCESS) {
    return fail("OH_ImageReceiverNative_On failed (code=" + std::to_string(img_err) + ")");
  }

  cam_err = OH_CameraManager_CreateCameraInput(camera_manager_, &device, &camera_input_);
  if (cam_err != CAMERA_OK || !camera_input_) {
    return fail("OH_CameraManager_CreateCameraInput failed (code=" + std::to_string(cam_err) + ")");
  }
  cam_err = OH_CameraInput_Open(camera_input_);
  if (cam_err != CAMERA_OK) {
    return fail("OH_CameraInput_Open failed (code=" + std::to_string(cam_err) + ")");
  }

  cam_err = OH_CameraManager_CreatePreviewOutput(
      camera_manager_, &profile, rx_surface_id.c_str(), &analysis_preview_);
  if (cam_err != CAMERA_OK || !analysis_preview_) {
    return fail("CreatePreviewOutput(analysis) failed (code=" + std::to_string(cam_err) + ")");
  }

  if (!opts.preview_surface_id.empty()) {
    cam_err = OH_CameraManager_CreatePreviewOutput(
        camera_manager_, &profile, opts.preview_surface_id.c_str(), &display_preview_);
    if (cam_err != CAMERA_OK || !display_preview_) {
      return fail("CreatePreviewOutput(display) failed (code=" + std::to_string(cam_err) + ")");
    }
  }

  cam_err = OH_CameraManager_CreateCaptureSession(camera_manager_, &capture_session_);
  if (cam_err != CAMERA_OK || !capture_session_) {
    return fail("OH_CameraManager_CreateCaptureSession failed (code=" + std::to_string(cam_err) +
                ")");
  }

  // Best-effort scene mode (API 12+); ignore if unsupported on legacy camera HALs.
  (void)OH_CaptureSession_SetSessionMode(capture_session_, NORMAL_PHOTO);

  cam_err = OH_CaptureSession_BeginConfig(capture_session_);
  if (cam_err != CAMERA_OK) {
    return fail("OH_CaptureSession_BeginConfig failed (code=" + std::to_string(cam_err) + ")");
  }
  cam_err = OH_CaptureSession_AddInput(capture_session_, camera_input_);
  if (cam_err != CAMERA_OK) {
    return fail("OH_CaptureSession_AddInput failed (code=" + std::to_string(cam_err) + ")");
  }
  if (display_preview_) {
    cam_err = OH_CaptureSession_AddPreviewOutput(capture_session_, display_preview_);
    if (cam_err != CAMERA_OK) {
      return fail("OH_CaptureSession_AddPreviewOutput(display) failed (code=" +
                  std::to_string(cam_err) + ")");
    }
  }
  cam_err = OH_CaptureSession_AddPreviewOutput(capture_session_, analysis_preview_);
  if (cam_err != CAMERA_OK) {
    return fail("OH_CaptureSession_AddPreviewOutput(analysis) failed (code=" +
                std::to_string(cam_err) + ")");
  }
  cam_err = OH_CaptureSession_CommitConfig(capture_session_);
  if (cam_err != CAMERA_OK) {
    return fail("OH_CaptureSession_CommitConfig failed (code=" + std::to_string(cam_err) + ")");
  }
  cam_err = OH_CaptureSession_Start(capture_session_);
  if (cam_err != CAMERA_OK) {
    return fail("OH_CaptureSession_Start failed (code=" + std::to_string(cam_err) + ")");
  }

  running_.store(true, std::memory_order_release);
  OH_LOG_INFO(LOG_APP,
              "CameraSession started: facing=%{public}s %{public}dx%{public}d fmt=%{public}s "
              "display=%{public}d",
              active_facing_.c_str(), active_width_, active_height_, active_format_.c_str(),
              display_preview_ != nullptr ? 1 : 0);
  return true;
}

void CameraSession::Stop() {
  std::lock_guard<std::mutex> lock(mu_);
  CleanupLocked();
}

void CameraSession::CleanupLocked() {
  running_.store(false, std::memory_order_release);

  if (receiver_) {
    OH_ImageReceiverNative_Off(receiver_);
    {
      std::lock_guard<std::mutex> map_lock(g_receiver_map_mu);
      g_receiver_map.erase(receiver_);
    }
  }
  if (callback_state_) {
    std::unique_lock<std::mutex> cb_lock(callback_state_->mu);
    callback_state_->stopping = true;
    callback_state_->cv.wait(cb_lock, [&]() { return callback_state_->in_flight == 0; });
    callback_state_->session = nullptr;
    callback_state_.reset();
  }

  if (capture_session_) {
    OH_CaptureSession_Stop(capture_session_);
    OH_CaptureSession_Release(capture_session_);
    capture_session_ = nullptr;
  }
  if (display_preview_) {
    OH_PreviewOutput_Stop(display_preview_);
    OH_PreviewOutput_Release(display_preview_);
    display_preview_ = nullptr;
  }
  if (analysis_preview_) {
    OH_PreviewOutput_Stop(analysis_preview_);
    OH_PreviewOutput_Release(analysis_preview_);
    analysis_preview_ = nullptr;
  }
  if (camera_input_) {
    OH_CameraInput_Close(camera_input_);
    OH_CameraInput_Release(camera_input_);
    camera_input_ = nullptr;
  }
  if (receiver_) {
    OH_ImageReceiverNative_Release(receiver_);
    receiver_ = nullptr;
  }
  if (capability_ && camera_manager_) {
    OH_CameraManager_DeleteSupportedCameraOutputCapability(camera_manager_, capability_);
    capability_ = nullptr;
  }
  if (cameras_ && camera_manager_) {
    OH_CameraManager_DeleteSupportedCameras(camera_manager_, cameras_, camera_count_);
    cameras_ = nullptr;
    camera_count_ = 0;
  }
  if (camera_manager_) {
    OH_Camera_DeleteCameraManager(camera_manager_);
    camera_manager_ = nullptr;
  }
}

bool CameraSession::IsRunning() const {
  return running_.load(std::memory_order_acquire);
}

CameraSessionInfo CameraSession::GetInfo() const {
  std::lock_guard<std::mutex> lock(mu_);
  CameraSessionInfo info{};
  info.running = running_.load(std::memory_order_acquire);
  info.facing = active_facing_;
  info.format = active_format_;
  info.width = active_width_;
  info.height = active_height_;
  info.active_image_leases =
      active_leases_ ? active_leases_->load(std::memory_order_relaxed) : 0;
  info.frames_received = frames_received_.load(std::memory_order_relaxed);
  info.receiver_errors = receiver_errors_.load(std::memory_order_relaxed);
  return info;
}

void CameraSession::OnImageAvailable(OH_ImageReceiverNative* receiver) {
  std::shared_ptr<CallbackState> state;
  {
    std::lock_guard<std::mutex> map_lock(g_receiver_map_mu);
    auto it = g_receiver_map.find(receiver);
    if (it == g_receiver_map.end()) return;
    state = it->second;
  }

  CameraSession* session = nullptr;
  {
    std::lock_guard<std::mutex> cb_lock(state->mu);
    if (state->stopping || !state->session) return;
    ++state->in_flight;
    session = state->session;
  }

  struct FlightGuard {
    std::shared_ptr<CallbackState> st;
    ~FlightGuard() {
      std::lock_guard<std::mutex> lk(st->mu);
      --st->in_flight;
      if (st->in_flight == 0) st->cv.notify_all();
    }
  } guard{state};

  session->HandleImageAvailable(receiver);
}

void CameraSession::HandleImageAvailable(OH_ImageReceiverNative* receiver) {
  OH_ImageNative* image = nullptr;
  Image_ErrorCode err = OH_ImageReceiverNative_ReadLatestImage(receiver, &image);
  if (err != IMAGE_SUCCESS || !image) {
    err = OH_ImageReceiverNative_ReadNextImage(receiver, &image);
    if (err != IMAGE_SUCCESS || !image) {
      receiver_errors_.fetch_add(1, std::memory_order_relaxed);
      return;
    }
  }

  frames_received_.fetch_add(1, std::memory_order_relaxed);

  if (!engine_ || !engine_->IsRunning() || engine_->IsPaused()) {
    OH_ImageNative_Release(image);
    return;
  }

  Image_Size size{0, 0};
  if (OH_ImageNative_GetImageSize(image, &size) != IMAGE_SUCCESS ||
      size.width == 0 || size.height == 0) {
    OH_ImageNative_Release(image);
    receiver_errors_.fetch_add(1, std::memory_order_relaxed);
    return;
  }

  size_t type_count = 0;
  if (OH_ImageNative_GetComponentTypes(image, nullptr, &type_count) != IMAGE_SUCCESS ||
      type_count == 0) {
    OH_ImageNative_Release(image);
    receiver_errors_.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  std::vector<uint32_t> comp_types(type_count, 0);
  uint32_t* types_ptr = comp_types.data();
  if (OH_ImageNative_GetComponentTypes(image, &types_ptr, &type_count) != IMAGE_SUCCESS ||
      type_count == 0) {
    OH_ImageNative_Release(image);
    receiver_errors_.fetch_add(1, std::memory_order_relaxed);
    return;
  }

  const uint32_t comp0 = comp_types[0];
  OH_NativeBuffer* native_buf = nullptr;
  if (OH_ImageNative_GetByteBuffer(image, comp0, &native_buf) != IMAGE_SUCCESS || !native_buf) {
    OH_ImageNative_Release(image);
    receiver_errors_.fetch_add(1, std::memory_order_relaxed);
    return;
  }

  int32_t row_stride = 0;
  int32_t pixel_stride = 1;
  size_t buf_size = 0;
  int64_t ts_ns = 0;
  (void)OH_ImageNative_GetRowStride(image, comp0, &row_stride);
  (void)OH_ImageNative_GetPixelStride(image, comp0, &pixel_stride);
  (void)OH_ImageNative_GetBufferSize(image, comp0, &buf_size);
  (void)OH_ImageNative_GetTimestamp(image, &ts_ns);

  OH_NativeBuffer_Config cfg{};
  OH_NativeBuffer_GetConfig(native_buf, &cfg);
  if (row_stride <= 0 && cfg.stride > 0) {
    row_stride = cfg.stride;
  }

  void* vir_addr = nullptr;
  if (OH_NativeBuffer_Map(native_buf, &vir_addr) != 0 || !vir_addr) {
    OH_ImageNative_Release(image);
    receiver_errors_.fetch_add(1, std::memory_order_relaxed);
    return;
  }

  const int32_t width = static_cast<int32_t>(size.width);
  const int32_t height = static_cast<int32_t>(size.height);
  const int64_t ts_us = ts_ns > 0 ? (ts_ns / 1000) : 0;
  const Camera_Format fallback_fmt =
      (active_format_ == "RGBA_8888") ? CAMERA_FORMAT_RGBA_8888 : CAMERA_FORMAT_YUV_420_SP;
  const FramePixelFormat pix_fmt = MapNativeBufferFormat(cfg.format, fallback_fmt);
  const uint8_t* plane0 = static_cast<const uint8_t*>(vir_addr);

  // Transfer single-owner lifetime to FrameLease -> LMFlowBuffer release callback.
  auto* raw_lease = new OhosImageLease();
  raw_lease->image = image;
  raw_lease->buffer = native_buf;
  raw_lease->active_counter = active_leases_;
  active_leases_->fetch_add(1, std::memory_order_relaxed);
  FrameLease lease(&ReleaseOhosImageLease, raw_lease);

  if (pix_fmt == FramePixelFormat::kRgba8888) {
    const int64_t stride = row_stride > 0 ? row_stride : static_cast<int64_t>(width) * 4;
    const int64_t pstride = pixel_stride > 0 ? pixel_stride : 4;
    (void)engine_->TrySubmitRgbaZeroCopy(
        plane0, width, height, stride, pstride, ts_us, std::move(lease));
    return;
  }

  const int64_t y_stride = row_stride > 0 ? row_stride : static_cast<int64_t>(width);
  const int64_t y_pstride = pixel_stride > 0 ? pixel_stride : 1;
  if (pix_fmt == FramePixelFormat::kYuv420SpNv21 || pix_fmt == FramePixelFormat::kYuv420SpNv12) {
    const size_t y_bytes = static_cast<size_t>(y_stride) * static_cast<size_t>(height);
    const size_t uv_bytes = static_cast<size_t>(y_stride) * static_cast<size_t>(height / 2);
    const uint8_t* uv_data = (buf_size >= y_bytes + uv_bytes) ? (plane0 + y_bytes) : nullptr;
    const bool is_nv21 = (pix_fmt == FramePixelFormat::kYuv420SpNv21);
    (void)engine_->TrySubmitYuv420Sp(
        plane0, y_stride, y_pstride, uv_data, y_stride, 2, width, height, is_nv21,
        ts_us, std::move(lease));
    return;
  }

  (void)engine_->TrySubmitLumaZeroCopy(
      plane0, width, height, y_stride, y_pstride, ts_us, std::move(lease), pix_fmt);
}

}  // namespace lmflow_harmonyos
