#include "vision_bridge.h"

#include <cstdlib>
#include <cstring>
#include <string>

#include "vision_engine.hpp"

struct LMFlowIosVisionEngine {
  lmflow_ios_vision::VisionEngine impl;
};

namespace {

void WriteError(const std::string& msg, char* buf, size_t buf_size) {
  if (!buf || buf_size == 0) return;
  const size_t n = msg.size() < (buf_size - 1) ? msg.size() : (buf_size - 1);
  if (n > 0) std::memcpy(buf, msg.data(), n);
  buf[n] = '\0';
}

LMFlowIosSubmitStatus ToCStatus(lmflow_ios_vision::SubmitResult r) {
  switch (r) {
    case lmflow_ios_vision::SubmitResult::kOk:
      return LMFLOW_IOS_SUBMIT_ACCEPTED;
    case lmflow_ios_vision::SubmitResult::kDroppedBackpressure:
      return LMFLOW_IOS_SUBMIT_DROPPED_BACKPRESSURE;
    case lmflow_ios_vision::SubmitResult::kNotRunning:
      return LMFLOW_IOS_SUBMIT_PAUSED;
    case lmflow_ios_vision::SubmitResult::kError:
      return LMFLOW_IOS_SUBMIT_ERROR;
  }
  return LMFLOW_IOS_SUBMIT_ERROR;
}

}  // namespace

extern "C" {

LMFlowIosVisionEngine* lmflow_ios_vision_create(void) {
  return new LMFlowIosVisionEngine();
}

void lmflow_ios_vision_destroy(LMFlowIosVisionEngine* engine) {
  delete engine;
}

bool lmflow_ios_vision_start(LMFlowIosVisionEngine* engine,
                             const char* pipeline_yaml,
                             char* err_buf,
                             size_t err_buf_size) {
  if (!engine || !pipeline_yaml) {
    WriteError("engine and pipeline_yaml must be non-null", err_buf, err_buf_size);
    return false;
  }
  std::string err;
  if (!engine->impl.Start(pipeline_yaml, &err)) {
    WriteError(err, err_buf, err_buf_size);
    return false;
  }
  return true;
}

bool lmflow_ios_vision_pause(LMFlowIosVisionEngine* engine,
                             char* err_buf,
                             size_t err_buf_size) {
  if (!engine) {
    WriteError("engine is null", err_buf, err_buf_size);
    return false;
  }
  std::string err;
  if (!engine->impl.Pause(&err)) {
    WriteError(err, err_buf, err_buf_size);
    return false;
  }
  return true;
}

bool lmflow_ios_vision_resume(LMFlowIosVisionEngine* engine,
                              char* err_buf,
                              size_t err_buf_size) {
  if (!engine) {
    WriteError("engine is null", err_buf, err_buf_size);
    return false;
  }
  std::string err;
  if (!engine->impl.Resume(&err)) {
    WriteError(err, err_buf, err_buf_size);
    return false;
  }
  return true;
}

void lmflow_ios_vision_stop(LMFlowIosVisionEngine* engine) {
  if (engine) engine->impl.Stop();
}

LMFlowIosSubmitStatus lmflow_ios_vision_submit_luma_zero_copy(
    LMFlowIosVisionEngine* engine,
    const uint8_t* base,
    int32_t width,
    int32_t height,
    int64_t row_stride_bytes,
    int64_t timestamp_us,
    LMFlowIosFrameReleaseFn release_fn,
    void* user_data,
    char* err_buf,
    size_t err_buf_size) {
  if (!engine) {
    if (release_fn) release_fn(user_data);
    WriteError("engine is null", err_buf, err_buf_size);
    return LMFLOW_IOS_SUBMIT_ERROR;
  }
  std::string err;
  const auto res = engine->impl.SubmitLumaZeroCopy(
      base, width, height, row_stride_bytes, timestamp_us, release_fn, user_data, &err);
  if (!err.empty()) WriteError(err, err_buf, err_buf_size);
  return ToCStatus(res);
}

LMFlowIosSubmitStatus lmflow_ios_vision_submit_color4_zero_copy(
    LMFlowIosVisionEngine* engine,
    const uint8_t* base,
    int32_t width,
    int32_t height,
    int64_t row_stride_bytes,
    bool is_bgra,
    int64_t timestamp_us,
    LMFlowIosFrameReleaseFn release_fn,
    void* user_data,
    char* err_buf,
    size_t err_buf_size) {
  if (!engine) {
    if (release_fn) release_fn(user_data);
    WriteError("engine is null", err_buf, err_buf_size);
    return LMFLOW_IOS_SUBMIT_ERROR;
  }
  std::string err;
  const auto res = engine->impl.SubmitColor4ZeroCopy(
      base, width, height, row_stride_bytes, is_bgra, timestamp_us, release_fn, user_data, &err);
  if (!err.empty()) WriteError(err, err_buf, err_buf_size);
  return ToCStatus(res);
}

LMFlowIosSubmitStatus lmflow_ios_vision_submit_synthetic_frame(
    LMFlowIosVisionEngine* engine,
    int32_t width,
    int32_t height,
    bool color_bgra,
    char* err_buf,
    size_t err_buf_size) {
  if (!engine) {
    WriteError("engine is null", err_buf, err_buf_size);
    return LMFLOW_IOS_SUBMIT_ERROR;
  }
  std::string err;
  const auto res = engine->impl.SubmitSyntheticFrame(width, height, color_bgra, &err);
  if (!err.empty()) WriteError(err, err_buf, err_buf_size);
  return ToCStatus(res);
}

bool lmflow_ios_vision_poll_latest(LMFlowIosVisionEngine* engine,
                                   LMFlowIosVisionFrame* out_frame,
                                   char* err_buf,
                                   size_t err_buf_size) {
  if (!engine || !out_frame) return false;
  std::memset(out_frame, 0, sizeof(*out_frame));

  lmflow_ios_vision::VisionResultFrame frame;
  std::string err;
  if (!engine->impl.PollLatest(&frame, &err)) {
    if (!err.empty()) WriteError(err, err_buf, err_buf_size);
    return false;
  }

  const size_t rgba_len = frame.rgba_bytes.size();
  auto* rgba_copy = static_cast<uint8_t*>(std::malloc(rgba_len > 0 ? rgba_len : 1));
  const size_t json_len = frame.metrics_json.size();
  auto* json_copy = static_cast<char*>(std::malloc(json_len + 1));
  if (!rgba_copy || !json_copy) {
    std::free(rgba_copy);
    std::free(json_copy);
    WriteError("out of memory copying output frame", err_buf, err_buf_size);
    return false;
  }
  if (rgba_len > 0) std::memcpy(rgba_copy, frame.rgba_bytes.data(), rgba_len);
  if (json_len > 0) std::memcpy(json_copy, frame.metrics_json.data(), json_len);
  json_copy[json_len] = '\0';

  out_frame->timestamp_us = frame.timestamp_us;
  out_frame->width = frame.width;
  out_frame->height = frame.height;
  out_frame->rgba_bytes = rgba_copy;
  out_frame->rgba_byte_count = rgba_len;
  out_frame->metrics_json = json_copy;
  return true;
}

void lmflow_ios_vision_frame_free(LMFlowIosVisionFrame* frame) {
  if (!frame) return;
  std::free(frame->rgba_bytes);
  std::free(frame->metrics_json);
  std::memset(frame, 0, sizeof(*frame));
}

bool lmflow_ios_vision_update_analyze_options(LMFlowIosVisionEngine* engine,
                                              const char* options_json,
                                              uint64_t* out_version,
                                              char* err_buf,
                                              size_t err_buf_size) {
  if (!engine || !options_json) {
    WriteError("engine and options_json must be non-null", err_buf, err_buf_size);
    return false;
  }
  std::string err;
  if (!engine->impl.UpdateAnalyzeOptionsJson(options_json, out_version, &err)) {
    WriteError(err, err_buf, err_buf_size);
    return false;
  }
  return true;
}

bool lmflow_ios_vision_update_resize(LMFlowIosVisionEngine* engine,
                                     int32_t width,
                                     int32_t height,
                                     uint64_t* out_version,
                                     char* err_buf,
                                     size_t err_buf_size) {
  if (!engine) {
    WriteError("engine is null", err_buf, err_buf_size);
    return false;
  }
  std::string err;
  if (!engine->impl.UpdateResizeDimensions(width, height, out_version, &err)) {
    WriteError(err, err_buf, err_buf_size);
    return false;
  }
  return true;
}

LMFlowIosVisionStats lmflow_ios_vision_stats(const LMFlowIosVisionEngine* engine) {
  LMFlowIosVisionStats out{};
  if (!engine) return out;
  const auto s = engine->impl.Stats();
  out.submitted = s.submitted;
  out.dropped_backpressure = s.dropped_backpressure;
  out.polled = s.polled;
  out.options_version = s.options_version;
  out.resize_version = s.resize_version;
  out.running = s.running;
  out.last_latency_ms = s.last_latency_ms;
  return out;
}

}  // extern "C"
