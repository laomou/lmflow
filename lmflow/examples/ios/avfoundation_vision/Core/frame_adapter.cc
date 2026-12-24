#include "frame_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace lmflow_ios_vision {
namespace {

void ReleaseIfRequested(FrameReleaseFn fn, void* user_data, bool release_on_error) {
  if (release_on_error && fn) {
    fn(user_data);
  }
}

}  // namespace

lmflow::Packet AdoptLumaPlaneZeroCopy(const uint8_t* base,
                                      int width,
                                      int height,
                                      int64_t row_stride_bytes,
                                      int64_t timestamp_us,
                                      FrameReleaseFn release_fn,
                                      void* user_data,
                                      bool release_on_error,
                                      std::string* error_out) {
  if (!base || !release_fn || width <= 0 || height <= 0 || row_stride_bytes < width) {
    if (error_out) {
      *error_out = "invalid luma plane descriptor (null pointer, non-positive dims, or row_stride < width)";
    }
    ReleaseIfRequested(release_fn, user_data, release_on_error);
    return lmflow::Packet();
  }

  LMFlowBuffer buf{};
  buf.data = const_cast<uint8_t*>(base);
  buf.ndim = 2;
  buf.dtype = LMFLOW_DTYPE_U8;
  buf.flags = LMFLOW_BUF_FLAG_READONLY;
  buf.device = LMFLOW_DEVICE_CPU;
  buf.shape[0] = height;
  buf.shape[1] = width;
  buf.strides[0] = row_stride_bytes;
  buf.strides[1] = 1;

  LMFlowPacket raw = lmflow_packet_adopt_buffer(&buf, timestamp_us, release_fn, user_data);
  if (raw.type_id == 0) {
    if (error_out) *error_out = lmflow_last_error();
    ReleaseIfRequested(release_fn, user_data, release_on_error);
    return lmflow::Packet();
  }
  return lmflow::Packet::Adopt(raw);
}

lmflow::Packet AdoptColor4PlaneZeroCopy(const uint8_t* base,
                                        int width,
                                        int height,
                                        int64_t row_stride_bytes,
                                        bool is_bgra,
                                        int64_t timestamp_us,
                                        FrameReleaseFn release_fn,
                                        void* user_data,
                                        bool release_on_error,
                                        std::string* error_out) {
  const int64_t min_row_bytes = static_cast<int64_t>(width) * 4;
  if (!base || !release_fn || width <= 0 || height <= 0 || row_stride_bytes < min_row_bytes) {
    if (error_out) {
      *error_out = "invalid color4 plane descriptor (null pointer, non-positive dims, or row_stride < width*4)";
    }
    ReleaseIfRequested(release_fn, user_data, release_on_error);
    return lmflow::Packet();
  }

  LMFlowBuffer buf{};
  buf.data = const_cast<uint8_t*>(base);
  buf.ndim = 3;
  buf.dtype = LMFLOW_DTYPE_U8;
  buf.flags = LMFLOW_BUF_FLAG_READONLY;
  buf.device = LMFLOW_DEVICE_CPU;
  buf.shape[0] = height;
  buf.shape[1] = width;
  buf.shape[2] = 4;
  buf.strides[0] = row_stride_bytes;
  buf.strides[1] = 4;
  buf.strides[2] = 1;

  LMFlowPacket raw = lmflow_packet_adopt_buffer(&buf, timestamp_us, release_fn, user_data);
  if (raw.type_id == 0) {
    if (error_out) *error_out = lmflow_last_error();
    ReleaseIfRequested(release_fn, user_data, release_on_error);
    return lmflow::Packet();
  }

  const char* fmt = is_bgra ? "bgra" : "rgba";
  if (lmflow_packet_set_metadata_str(&raw, "pixel_format", fmt) != LMFLOW_OK) {
    if (error_out) *error_out = lmflow_last_error();
    // Dropping raw invokes release_fn exactly once because adoption succeeded.
    lmflow_packet_drop(&raw);
    return lmflow::Packet();
  }
  return lmflow::Packet::Adopt(raw);
}

void FillSyntheticLumaFrame(uint8_t* dst,
                            int width,
                            int height,
                            int64_t row_stride_bytes,
                            uint64_t frame_index) {
  if (!dst || width <= 0 || height <= 0 || row_stride_bytes < width) return;

  const int cx = static_cast<int>((frame_index * 7) % static_cast<uint64_t>(width));
  const int cy = height / 2 + static_cast<int>(std::sin(static_cast<double>(frame_index) * 0.12) *
                                               (height * 0.25));
  const int radius = std::max(16, std::min(width, height) / 6);
  const int r2 = radius * radius;
  const int bar_x = static_cast<int>((frame_index * 5) % static_cast<uint64_t>(width));

  for (int y = 0; y < height; ++y) {
    uint8_t* row = dst + static_cast<int64_t>(y) * row_stride_bytes;
    const int dy = y - cy;
    for (int x = 0; x < width; ++x) {
      // Smooth diagonal gradient + crisp moving disk & vertical bar (strong edges + motion).
      int val = 28 + ((x * 110) / width) + ((y * 70) / height);
      const int dx = x - cx;
      if (dx * dx + dy * dy <= r2) {
        val = 235;
      } else if (std::abs(x - bar_x) <= 6) {
        val = 215;
      } else if (((x / 32) + (y / 32)) % 2 == 0 && x > width / 2 && y > height / 2) {
        val = std::min(255, val + 55);
      }
      row[x] = static_cast<uint8_t>(std::clamp(val, 0, 255));
    }
  }
}

void FillSyntheticBgraFrame(uint8_t* dst,
                            int width,
                            int height,
                            int64_t row_stride_bytes,
                            uint64_t frame_index) {
  if (!dst || width <= 0 || height <= 0 || row_stride_bytes < static_cast<int64_t>(width) * 4) {
    return;
  }

  const int cx = static_cast<int>((frame_index * 7) % static_cast<uint64_t>(width));
  const int cy = height / 2 + static_cast<int>(std::sin(static_cast<double>(frame_index) * 0.12) *
                                               (height * 0.25));
  const int radius = std::max(16, std::min(width, height) / 6);
  const int r2 = radius * radius;

  for (int y = 0; y < height; ++y) {
    uint8_t* row = dst + static_cast<int64_t>(y) * row_stride_bytes;
    const int dy = y - cy;
    for (int x = 0; x < width; ++x) {
      const int dx = x - cx;
      uint8_t r = static_cast<uint8_t>((x * 200) / width);
      uint8_t g = static_cast<uint8_t>((y * 180) / height);
      uint8_t b = static_cast<uint8_t>(90 + ((frame_index * 3) % 120));
      if (dx * dx + dy * dy <= r2) {
        r = 250;
        g = 210;
        b = 45;
      }
      uint8_t* px = row + static_cast<int64_t>(x) * 4;
      px[0] = b;  // B
      px[1] = g;  // G
      px[2] = r;  // R
      px[3] = 255;
    }
  }
}

}  // namespace lmflow_ios_vision
