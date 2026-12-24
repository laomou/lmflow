#include <hilog/log.h>
#include <napi/native_api.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "camera_session.hpp"
#include "lmflow/flow.h"
#include "lmflow/flow_platform_log.hpp"
#include "vision_engine.hpp"

namespace {

using lmflow_harmonyos::CameraSession;
using lmflow_harmonyos::CameraSessionInfo;
using lmflow_harmonyos::CameraStartOptions;
using lmflow_harmonyos::FrameLease;
using lmflow_harmonyos::OptionUpdateResult;
using lmflow_harmonyos::OverlayPollStatus;
using lmflow_harmonyos::VisionEngine;
using lmflow_harmonyos::VisionMetrics;
using lmflow_harmonyos::YuvConversionPolicy;

std::mutex g_singleton_mu;
std::unique_ptr<VisionEngine> g_engine;
std::unique_ptr<CameraSession> g_camera;

void EnsureSingletonsLocked() {
  if (!g_engine) {
    g_engine = std::make_unique<VisionEngine>();
  }
  if (!g_camera) {
    g_camera = std::make_unique<CameraSession>(g_engine.get());
  }
}

std::string ReadStringArg(napi_env env, napi_value val, const std::string& fallback = "") {
  if (!val) return fallback;
  napi_valuetype type = napi_undefined;
  if (napi_typeof(env, val, &type) != napi_ok || type != napi_string) {
    return fallback;
  }
  size_t len = 0;
  if (napi_get_value_string_utf8(env, val, nullptr, 0, &len) != napi_ok) {
    return fallback;
  }
  std::string out(len, '\0');
  size_t written = 0;
  napi_get_value_string_utf8(env, val, out.data(), len + 1, &written);
  out.resize(written);
  return out;
}

int32_t ReadInt32Arg(napi_env env, napi_value val, int32_t fallback) {
  if (!val) return fallback;
  napi_valuetype type = napi_undefined;
  if (napi_typeof(env, val, &type) != napi_ok || type != napi_number) {
    return fallback;
  }
  int32_t out = fallback;
  if (napi_get_value_int32(env, val, &out) != napi_ok) return fallback;
  return out;
}

int64_t ReadInt64Arg(napi_env env, napi_value val, int64_t fallback) {
  if (!val) return fallback;
  napi_valuetype type = napi_undefined;
  if (napi_typeof(env, val, &type) != napi_ok || type != napi_number) {
    return fallback;
  }
  int64_t out = fallback;
  if (napi_get_value_int64(env, val, &out) != napi_ok) return fallback;
  return out;
}

bool ReadBoolArg(napi_env env, napi_value val, bool fallback) {
  if (!val) return fallback;
  napi_valuetype type = napi_undefined;
  if (napi_typeof(env, val, &type) != napi_ok || type != napi_boolean) {
    return fallback;
  }
  bool out = fallback;
  if (napi_get_value_bool(env, val, &out) != napi_ok) return fallback;
  return out;
}

void SetPropBool(napi_env env, napi_value obj, const char* key, bool v) {
  napi_value nv = nullptr;
  napi_get_boolean(env, v, &nv);
  napi_set_named_property(env, obj, key, nv);
}

void SetPropInt32(napi_env env, napi_value obj, const char* key, int32_t v) {
  napi_value nv = nullptr;
  napi_create_int32(env, v, &nv);
  napi_set_named_property(env, obj, key, nv);
}

void SetPropInt64(napi_env env, napi_value obj, const char* key, int64_t v) {
  napi_value nv = nullptr;
  napi_create_int64(env, v, &nv);
  napi_set_named_property(env, obj, key, nv);
}

void SetPropDouble(napi_env env, napi_value obj, const char* key, double v) {
  napi_value nv = nullptr;
  napi_create_double(env, v, &nv);
  napi_set_named_property(env, obj, key, nv);
}

void SetPropString(napi_env env, napi_value obj, const char* key, const std::string& v) {
  napi_value nv = nullptr;
  napi_create_string_utf8(env, v.c_str(), v.size(), &nv);
  napi_set_named_property(env, obj, key, nv);
}

YuvConversionPolicy ParseYuvPolicy(const std::string& name) {
  if (name == "convert_to_rgba" || name == "convert_nv21_rgba" || name == "convert") {
    return YuvConversionPolicy::kConvertToRgba;
  }
  return YuvConversionPolicy::kZeroCopyLuma;
}

// initPipeline(yaml: string, yuvPolicy?: string): { ok, error, abiVersion }
napi_value InitPipeline(napi_env env, napi_callback_info info) {
  size_t argc = 2;
  napi_value args[2] = {nullptr, nullptr};
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  const std::string yaml = argc >= 1 ? ReadStringArg(env, args[0]) : "";
  const std::string yuv_policy_str =
      argc >= 2 ? ReadStringArg(env, args[1], "zero_copy_luma") : "zero_copy_luma";

  std::string err;
  bool ok = false;
  {
    std::lock_guard<std::mutex> lock(g_singleton_mu);
    EnsureSingletonsLocked();
    g_camera->Stop();
    g_engine->SetYuvPolicy(ParseYuvPolicy(yuv_policy_str));
    ok = g_engine->Init(yaml, &err);
  }

  napi_value res = nullptr;
  napi_create_object(env, &res);
  SetPropBool(env, res, "ok", ok);
  SetPropString(env, res, "error", err);
  SetPropInt32(env, res, "abiVersion", static_cast<int32_t>(lmflow_abi_version()));
  return res;
}

// startCamera(previewSurfaceId: string, facing?: string, width?: number, height?: number)
napi_value StartCamera(napi_env env, napi_callback_info info) {
  size_t argc = 4;
  napi_value args[4] = {nullptr, nullptr, nullptr, nullptr};
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  CameraStartOptions opts{};
  if (argc >= 1) opts.preview_surface_id = ReadStringArg(env, args[0]);
  if (argc >= 2) opts.facing = ReadStringArg(env, args[1], "back");
  if (argc >= 3) opts.target_width = ReadInt32Arg(env, args[2], 640);
  if (argc >= 4) opts.target_height = ReadInt32Arg(env, args[3], 480);

  std::string err;
  bool ok = false;
  CameraSessionInfo cam_info{};
  {
    std::lock_guard<std::mutex> lock(g_singleton_mu);
    EnsureSingletonsLocked();
    if (!g_engine->IsInitialized()) {
      err = "Call initPipeline() before startCamera()";
    } else {
      if (g_engine->IsPaused() || !g_engine->IsRunning()) {
        (void)g_engine->Resume(&err);
      }
      ok = g_camera->Start(opts, &err);
      cam_info = g_camera->GetInfo();
    }
  }

  napi_value res = nullptr;
  napi_create_object(env, &res);
  SetPropBool(env, res, "ok", ok);
  SetPropString(env, res, "error", err);
  SetPropString(env, res, "facing", cam_info.facing);
  SetPropString(env, res, "format", cam_info.format);
  SetPropInt32(env, res, "width", cam_info.width);
  SetPropInt32(env, res, "height", cam_info.height);
  return res;
}

// stopCamera(): void
napi_value StopCamera(napi_env env, napi_callback_info) {
  {
    std::lock_guard<std::mutex> lock(g_singleton_mu);
    if (g_camera) g_camera->Stop();
  }
  napi_value undef = nullptr;
  napi_get_undefined(env, &undef);
  return undef;
}

// pausePipeline(): { ok, error }
napi_value PausePipeline(napi_env env, napi_callback_info) {
  std::string err;
  bool ok = false;
  {
    std::lock_guard<std::mutex> lock(g_singleton_mu);
    if (g_camera) g_camera->Stop();
    if (g_engine) {
      ok = g_engine->Pause(&err);
    } else {
      err = "Pipeline not initialized";
    }
  }
  napi_value res = nullptr;
  napi_create_object(env, &res);
  SetPropBool(env, res, "ok", ok);
  SetPropString(env, res, "error", err);
  return res;
}

// resumePipeline(): { ok, error }
napi_value ResumePipeline(napi_env env, napi_callback_info) {
  std::string err;
  bool ok = false;
  {
    std::lock_guard<std::mutex> lock(g_singleton_mu);
    if (g_engine) {
      ok = g_engine->Resume(&err);
    } else {
      err = "Pipeline not initialized";
    }
  }
  napi_value res = nullptr;
  napi_create_object(env, &res);
  SetPropBool(env, res, "ok", ok);
  SetPropString(env, res, "error", err);
  return res;
}

// shutdown(): void
napi_value Shutdown(napi_env env, napi_callback_info) {
  {
    std::lock_guard<std::mutex> lock(g_singleton_mu);
    if (g_camera) g_camera->Stop();
    if (g_engine) g_engine->Destroy();
    g_camera.reset();
    g_engine.reset();
  }
  napi_value undef = nullptr;
  napi_get_undefined(env, &undef);
  return undef;
}

// updateVisionOptions(mode, edgeThreshold, overlayAlpha, motionThreshold)
napi_value UpdateVisionOptions(napi_env env, napi_callback_info info) {
  size_t argc = 4;
  napi_value args[4] = {nullptr, nullptr, nullptr, nullptr};
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  const std::string mode = argc >= 1 ? ReadStringArg(env, args[0]) : "";
  const int32_t edge_thresh = argc >= 2 ? ReadInt32Arg(env, args[1], -1) : -1;
  const int32_t alpha = argc >= 3 ? ReadInt32Arg(env, args[2], -1) : -1;
  const int32_t motion_thresh = argc >= 4 ? ReadInt32Arg(env, args[3], -1) : -1;

  OptionUpdateResult upd{};
  {
    std::lock_guard<std::mutex> lock(g_singleton_mu);
    if (g_engine) {
      upd = g_engine->UpdateVisionOptions(mode, edge_thresh, alpha, motion_thresh);
    } else {
      upd.error = "Pipeline not initialized";
    }
  }

  napi_value res = nullptr;
  napi_create_object(env, &res);
  SetPropBool(env, res, "ok", upd.ok);
  SetPropInt64(env, res, "version", static_cast<int64_t>(upd.version));
  SetPropString(env, res, "error", upd.error);
  return res;
}

// updateResizeDimensions(width: number, height: number)
napi_value UpdateResizeDimensions(napi_env env, napi_callback_info info) {
  size_t argc = 2;
  napi_value args[2] = {nullptr, nullptr};
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  const int32_t w = argc >= 1 ? ReadInt32Arg(env, args[0], 320) : 320;
  const int32_t h = argc >= 2 ? ReadInt32Arg(env, args[1], 240) : 240;

  OptionUpdateResult upd{};
  {
    std::lock_guard<std::mutex> lock(g_singleton_mu);
    if (g_engine) {
      upd = g_engine->UpdateResizeDimensions(w, h);
    } else {
      upd.error = "Pipeline not initialized";
    }
  }

  napi_value res = nullptr;
  napi_create_object(env, &res);
  SetPropBool(env, res, "ok", upd.ok);
  SetPropInt64(env, res, "version", static_cast<int64_t>(upd.version));
  SetPropString(env, res, "error", upd.error);
  return res;
}

// setYuvPolicy(policy: string): void
napi_value SetYuvPolicy(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value args[1] = {nullptr};
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
  const std::string policy =
      argc >= 1 ? ReadStringArg(env, args[0], "zero_copy_luma") : "zero_copy_luma";
  {
    std::lock_guard<std::mutex> lock(g_singleton_mu);
    EnsureSingletonsLocked();
    g_engine->SetYuvPolicy(ParseYuvPolicy(policy));
  }
  napi_value undef = nullptr;
  napi_get_undefined(env, &undef);
  return undef;
}

// getNodeOptionsJson(nodeName: string): { ok, version, json, error }
napi_value GetNodeOptionsJson(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value args[1] = {nullptr};
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
  const std::string node = argc >= 1 ? ReadStringArg(env, args[0], "analyze") : "analyze";

  std::string json;
  uint64_t ver = 0;
  std::string err;
  bool ok = false;
  {
    std::lock_guard<std::mutex> lock(g_singleton_mu);
    if (g_engine) {
      ok = g_engine->GetNodeOptionsJson(node, &json, &ver, &err);
    } else {
      err = "Pipeline not initialized";
    }
  }

  napi_value res = nullptr;
  napi_create_object(env, &res);
  SetPropBool(env, res, "ok", ok);
  SetPropInt64(env, res, "version", static_cast<int64_t>(ver));
  SetPropString(env, res, "json", json);
  SetPropString(env, res, "error", err);
  return res;
}

// pollOverlayFrameInto(targetBuffer: ArrayBuffer, lastSeenSeq: number):
//   { status: number, updated: boolean, bufferTooSmall: boolean,
//     width: number, height: number, requiredBytes: number, seq: number }
//
// Zero-JS-allocation overlay transfer: writes the latest RGBA overlay directly
// into an ArkTS-owned reusable ArrayBuffer for PixelMap.writeBufferToPixelsSync.
napi_value PollOverlayFrameInto(napi_env env, napi_callback_info info) {
  size_t argc = 2;
  napi_value args[2] = {nullptr, nullptr};
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  void* dst_data = nullptr;
  size_t dst_len = 0;
  if (argc >= 1 && args[0]) {
    bool is_ab = false;
    if (napi_is_arraybuffer(env, args[0], &is_ab) == napi_ok && is_ab) {
      (void)napi_get_arraybuffer_info(env, args[0], &dst_data, &dst_len);
    }
  }
  const uint64_t last_seen_seq =
      argc >= 2 ? static_cast<uint64_t>(std::max<int64_t>(0, ReadInt64Arg(env, args[1], 0))) : 0;

  OverlayPollStatus st = OverlayPollStatus::kNoNewFrame;
  int32_t w = 0;
  int32_t h = 0;
  uint64_t seq = last_seen_seq;
  {
    std::lock_guard<std::mutex> lock(g_singleton_mu);
    if (g_engine) {
      st = g_engine->PollOverlayRgba(static_cast<uint8_t*>(dst_data), dst_len, last_seen_seq, &w,
                                     &h, &seq);
    }
  }

  const int64_t required_bytes =
      (w > 0 && h > 0) ? (static_cast<int64_t>(w) * static_cast<int64_t>(h) * 4) : 0;

  napi_value res = nullptr;
  napi_create_object(env, &res);
  SetPropInt32(env, res, "status", static_cast<int32_t>(st));
  SetPropBool(env, res, "updated", st == OverlayPollStatus::kUpdated);
  SetPropBool(env, res, "bufferTooSmall", st == OverlayPollStatus::kBufferTooSmall);
  SetPropInt32(env, res, "width", w);
  SetPropInt32(env, res, "height", h);
  SetPropInt64(env, res, "requiredBytes", required_bytes);
  SetPropInt64(env, res, "seq", static_cast<int64_t>(seq));
  return res;
}

// pollMetrics(): VisionHudMetrics
napi_value PollMetrics(napi_env env, napi_callback_info) {
  VisionMetrics m{};
  CameraSessionInfo cam{};
  {
    std::lock_guard<std::mutex> lock(g_singleton_mu);
    if (g_engine) m = g_engine->PollMetrics();
    if (g_camera) cam = g_camera->GetInfo();
  }

  napi_value obj = nullptr;
  napi_create_object(env, &obj);
  SetPropBool(env, obj, "running", m.running);
  SetPropBool(env, obj, "paused", m.paused);
  SetPropBool(env, obj, "cameraRunning", cam.running);
  SetPropString(env, obj, "cameraFacing", cam.facing);
  SetPropString(env, obj, "cameraFormat", cam.format);
  SetPropInt32(env, obj, "cameraWidth", cam.width);
  SetPropInt32(env, obj, "cameraHeight", cam.height);
  SetPropInt64(env, obj, "activeImageLeases", cam.active_image_leases);
  SetPropInt64(env, obj, "framesReceived", cam.frames_received);
  SetPropInt64(env, obj, "submittedFrames", static_cast<int64_t>(m.submitted_frames));
  SetPropInt64(env, obj, "droppedFrames", static_cast<int64_t>(m.dropped_frames));
  SetPropInt64(env, obj, "pollerDroppedFrames", static_cast<int64_t>(m.poller_dropped_frames));
  SetPropInt64(env, obj, "processedFrames", static_cast<int64_t>(m.processed_frames));
  SetPropInt64(env, obj, "zeroCopyFrames", static_cast<int64_t>(m.zero_copy_frames));
  SetPropInt64(env, obj, "convertedFrames", static_cast<int64_t>(m.converted_frames));
  SetPropDouble(env, obj, "fps", m.fps);
  SetPropDouble(env, obj, "lastLatencyMs", m.last_latency_ms);
  SetPropDouble(env, obj, "avgLatencyMs", m.avg_latency_ms);
  SetPropDouble(env, obj, "procMs", m.proc_ms);
  SetPropDouble(env, obj, "edgeRatio", m.edge_ratio);
  SetPropDouble(env, obj, "motionScore", m.motion_score);
  SetPropBool(env, obj, "roiDetected", m.roi_detected);
  SetPropDouble(env, obj, "roiX", m.roi_x);
  SetPropDouble(env, obj, "roiY", m.roi_y);
  SetPropDouble(env, obj, "roiW", m.roi_w);
  SetPropDouble(env, obj, "roiH", m.roi_h);
  SetPropInt32(env, obj, "inputWidth", m.input_width);
  SetPropInt32(env, obj, "inputHeight", m.input_height);
  SetPropInt32(env, obj, "overlayWidth", m.overlay_width);
  SetPropInt32(env, obj, "overlayHeight", m.overlay_height);
  SetPropInt64(env, obj, "overlaySeq", static_cast<int64_t>(m.overlay_seq));
  SetPropString(env, obj, "activeMode", m.active_mode);
  SetPropInt32(env, obj, "edgeThreshold", m.edge_threshold);
  SetPropInt32(env, obj, "motionThreshold", m.motion_threshold);
  SetPropInt32(env, obj, "overlayAlpha", m.overlay_alpha);
  SetPropInt32(env, obj, "resizeWidth", m.resize_width);
  SetPropInt32(env, obj, "resizeHeight", m.resize_height);
  SetPropInt64(env, obj, "visionOptionsVersion", static_cast<int64_t>(m.vision_options_version));
  SetPropInt64(env, obj, "resizeOptionsVersion", static_cast<int64_t>(m.resize_options_version));
  SetPropString(env, obj, "pixelFormat", m.pixel_format);
  SetPropString(env, obj, "yuvPolicy", m.yuv_policy);
  SetPropString(env, obj, "lastError", m.last_error);
  return obj;
}

// submitSyntheticFrame(width, height, seed, asRgba?): boolean
// Allows exercising the complete ArkTS + NAPI + LMFlow pipeline without a
// physical camera (e.g., permission-denied fallback or emulator testing).
napi_value SubmitSyntheticFrame(napi_env env, napi_callback_info info) {
  size_t argc = 4;
  napi_value args[4] = {nullptr, nullptr, nullptr, nullptr};
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  const int32_t w = std::clamp(argc >= 1 ? ReadInt32Arg(env, args[0], 640) : 640, 64, 1920);
  const int32_t h = std::clamp(argc >= 2 ? ReadInt32Arg(env, args[1], 480) : 480, 64, 1080);
  const int32_t seed = argc >= 3 ? ReadInt32Arg(env, args[2], 0) : 0;
  const bool as_rgba = argc >= 4 ? ReadBoolArg(env, args[3], false) : false;

  struct SynthBuffer {
    std::vector<uint8_t> data;
  };
  auto release_synth = [](void* ud) { delete static_cast<SynthBuffer*>(ud); };

  auto* buf = new SynthBuffer();
  FrameLease lease(release_synth, buf);

  bool submitted = false;
  if (as_rgba) {
    const int64_t stride = static_cast<int64_t>(w) * 4;
    buf->data.resize(static_cast<size_t>(stride) * static_cast<size_t>(h));
    for (int32_t y = 0; y < h; ++y) {
      uint8_t* row = buf->data.data() + static_cast<size_t>(y) * static_cast<size_t>(stride);
      for (int32_t x = 0; x < w; ++x) {
        const bool box = ((x + seed * 5) % 160 < 64) && ((y + seed * 3) % 120 < 48);
        const uint8_t v = box ? 230 : static_cast<uint8_t>((x + y + seed) & 0x3F);
        row[x * 4 + 0] = v;
        row[x * 4 + 1] = static_cast<uint8_t>(v * 3 / 4);
        row[x * 4 + 2] = static_cast<uint8_t>(255 - v / 2);
        row[x * 4 + 3] = 255;
      }
    }
    std::lock_guard<std::mutex> lock(g_singleton_mu);
    if (g_engine && g_engine->IsRunning()) {
      submitted = g_engine->TrySubmitRgbaZeroCopy(
          buf->data.data(), w, h, stride, 4, 0, std::move(lease));
    }
  } else {
    const int64_t y_stride = static_cast<int64_t>(w);
    const size_t y_size = static_cast<size_t>(w) * static_cast<size_t>(h);
    const size_t uv_size = y_size / 2;
    buf->data.assign(y_size + uv_size, 128);
    for (int32_t y = 0; y < h; ++y) {
      uint8_t* row = buf->data.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
      for (int32_t x = 0; x < w; ++x) {
        const bool box = ((x + seed * 5) % 160 < 64) && ((y + seed * 3) % 120 < 48);
        row[x] = box ? 235 : static_cast<uint8_t>((x * 2 + y + seed) & 0x3F);
      }
    }
    std::lock_guard<std::mutex> lock(g_singleton_mu);
    if (g_engine && g_engine->IsRunning()) {
      submitted = g_engine->TrySubmitYuv420Sp(
          buf->data.data(), y_stride, 1, buf->data.data() + y_size, y_stride, 2, w, h, true, 0,
          std::move(lease));
    }
  }

  napi_value out = nullptr;
  napi_get_boolean(env, submitted, &out);
  return out;
}

napi_value Init(napi_env env, napi_value exports) {
  lmflow::InstallPlatformLogSink();
  napi_property_descriptor desc[] = {
      {"initPipeline", nullptr, InitPipeline, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"startCamera", nullptr, StartCamera, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"stopCamera", nullptr, StopCamera, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"pausePipeline", nullptr, PausePipeline, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"resumePipeline", nullptr, ResumePipeline, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"shutdown", nullptr, Shutdown, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"updateVisionOptions", nullptr, UpdateVisionOptions, nullptr, nullptr, nullptr, napi_default,
       nullptr},
      {"updateResizeDimensions", nullptr, UpdateResizeDimensions, nullptr, nullptr, nullptr,
       napi_default, nullptr},
      {"setYuvPolicy", nullptr, SetYuvPolicy, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"getNodeOptionsJson", nullptr, GetNodeOptionsJson, nullptr, nullptr, nullptr, napi_default,
       nullptr},
      {"pollOverlayFrameInto", nullptr, PollOverlayFrameInto, nullptr, nullptr, nullptr,
       napi_default, nullptr},
      {"pollMetrics", nullptr, PollMetrics, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"submitSyntheticFrame", nullptr, SubmitSyntheticFrame, nullptr, nullptr, nullptr,
       napi_default, nullptr},
  };
  napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);
  return exports;
}

}  // namespace

static napi_module g_lmflowCameraVisionModule = {
    .nm_version = 1,
    .nm_flags = 0,
    .nm_filename = nullptr,
    .nm_register_func = Init,
    .nm_modname = "lmflow_camerax_vision",
    .nm_priv = nullptr,
    .reserved = {0},
};

extern "C" __attribute__((constructor)) void RegisterLmflowCameraVisionModule(void) {
  napi_module_register(&g_lmflowCameraVisionModule);
}
