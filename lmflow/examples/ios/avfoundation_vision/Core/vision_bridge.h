#ifndef LMFLOW_IOS_VISION_BRIDGE_H_
#define LMFLOW_IOS_VISION_BRIDGE_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LMFlowIosVisionEngine LMFlowIosVisionEngine;

typedef void (*LMFlowIosFrameReleaseFn)(void* user_data);

typedef enum {
  LMFLOW_IOS_SUBMIT_ACCEPTED = 0,
  LMFLOW_IOS_SUBMIT_DROPPED_BACKPRESSURE = 1,
  LMFLOW_IOS_SUBMIT_PAUSED = 2,
  LMFLOW_IOS_SUBMIT_ERROR = 3,
} LMFlowIosSubmitStatus;

typedef struct {
  uint64_t submitted;
  uint64_t dropped_backpressure;
  uint64_t polled;
  uint64_t options_version;
  uint64_t resize_version;
  bool running;
  double last_latency_ms;
} LMFlowIosVisionStats;

typedef struct {
  int64_t timestamp_us;
  int32_t width;
  int32_t height;
  uint8_t* rgba_bytes;    /* Owned by this struct; release with lmflow_ios_vision_frame_free */
  size_t rgba_byte_count;
  char* metrics_json;     /* NUL-terminated UTF-8; release with lmflow_ios_vision_frame_free */
} LMFlowIosVisionFrame;

LMFlowIosVisionEngine* lmflow_ios_vision_create(void);
void lmflow_ios_vision_destroy(LMFlowIosVisionEngine* engine);

bool lmflow_ios_vision_start(LMFlowIosVisionEngine* engine,
                             const char* pipeline_yaml,
                             char* err_buf,
                             size_t err_buf_size);

bool lmflow_ios_vision_pause(LMFlowIosVisionEngine* engine,
                             char* err_buf,
                             size_t err_buf_size);

bool lmflow_ios_vision_resume(LMFlowIosVisionEngine* engine,
                              char* err_buf,
                              size_t err_buf_size);

void lmflow_ios_vision_stop(LMFlowIosVisionEngine* engine);

/* Zero-copy submits a locked CoreVideo NV12 Y-plane. Always invokes release_fn(user_data)
 * exactly once (immediately on drop/pause/error, or on the LMFlow worker when the last
 * reference to the frame finishes processing). */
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
    size_t err_buf_size);

/* Zero-copy submits a locked CoreVideo 32BGRA (is_bgra=true) or RGBA frame. */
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
    size_t err_buf_size);

/* Submits an animated synthetic frame (for iOS Simulator preview without a physical camera). */
LMFlowIosSubmitStatus lmflow_ios_vision_submit_synthetic_frame(
    LMFlowIosVisionEngine* engine,
    int32_t width,
    int32_t height,
    bool color_bgra,
    char* err_buf,
    size_t err_buf_size);

/* Non-blocking poll for the latest completed overlay + metrics. Returns true if out_frame
 * was populated (caller must then call lmflow_ios_vision_frame_free). */
bool lmflow_ios_vision_poll_latest(LMFlowIosVisionEngine* engine,
                                   LMFlowIosVisionFrame* out_frame,
                                   char* err_buf,
                                   size_t err_buf_size);

void lmflow_ios_vision_frame_free(LMFlowIosVisionFrame* frame);

bool lmflow_ios_vision_update_analyze_options(LMFlowIosVisionEngine* engine,
                                              const char* options_json,
                                              uint64_t* out_version,
                                              char* err_buf,
                                              size_t err_buf_size);

bool lmflow_ios_vision_update_resize(LMFlowIosVisionEngine* engine,
                                     int32_t width,
                                     int32_t height,
                                     uint64_t* out_version,
                                     char* err_buf,
                                     size_t err_buf_size);

LMFlowIosVisionStats lmflow_ios_vision_stats(const LMFlowIosVisionEngine* engine);

#ifdef __cplusplus
}
#endif

#endif  // LMFLOW_IOS_VISION_BRIDGE_H_
