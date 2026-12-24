#include "frame_adapter.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>

namespace lmflow_harmonyos {
namespace {

void NoopBufferRelease(void*) {}

bool CheckedMulI64(int64_t a, int64_t b, int64_t* out) {
  if (a < 0 || b < 0) return false;
  if (a != 0 && b > std::numeric_limits<int64_t>::max() / a) return false;
  *out = a * b;
  return true;
}

bool CheckedAddI64(int64_t a, int64_t b, int64_t* out) {
  if (a < 0 || b < 0 || a > std::numeric_limits<int64_t>::max() - b) return false;
  *out = a + b;
  return true;
}

inline uint8_t ClampU8(int v) {
  return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

bool ValidateGeometry(const uint8_t* data, int32_t width, int32_t height,
                      int64_t row_stride, int64_t pixel_stride,
                      int64_t min_pixel_stride, std::string* out_error) {
  if (!data) {
    if (out_error) *out_error = "frame data pointer is null";
    return false;
  }
  if (width < 4 || height < 4 || width > 8192 || height > 8192) {
    if (out_error) *out_error = "frame dimensions out of supported range [4, 8192]";
    return false;
  }
  if (pixel_stride < min_pixel_stride) {
    if (out_error) *out_error = "frame pixel_stride is smaller than pixel byte width";
    return false;
  }
  int64_t min_row_bytes = 0;
  if (!CheckedMulI64(width, pixel_stride, &min_row_bytes) || row_stride < min_row_bytes) {
    if (out_error) *out_error = "frame row_stride is smaller than width * pixel_stride";
    return false;
  }
  int64_t row_ext = 0, col_ext = 0, total = 0;
  if (!CheckedMulI64(height - 1, row_stride, &row_ext) ||
      !CheckedMulI64(width - 1, pixel_stride, &col_ext) ||
      !CheckedAddI64(row_ext, col_ext, &total)) {
    if (out_error) *out_error = "frame stride extent overflows int64";
    return false;
  }
  return true;
}

}  // namespace

const char* PixelFormatName(FramePixelFormat fmt) {
  switch (fmt) {
    case FramePixelFormat::kRgba8888:
      return "RGBA_8888";
    case FramePixelFormat::kYuv420SpNv21:
      return "YUV_420_SP (NV21)";
    case FramePixelFormat::kYuv420SpNv12:
      return "YUV_420_SP (NV12)";
    case FramePixelFormat::kGray8:
      return "GRAY8";
    case FramePixelFormat::kUnknown:
      break;
  }
  return "UNKNOWN";
}

const char* YuvPolicyName(YuvConversionPolicy policy) {
  switch (policy) {
    case YuvConversionPolicy::kZeroCopyLuma:
      return "zero_copy_luma";
    case YuvConversionPolicy::kConvertToRgba:
      return "convert_to_rgba";
  }
  return "zero_copy_luma";
}

bool AdoptRgbaZeroCopy(const uint8_t* data, int32_t width, int32_t height,
                       int64_t row_stride, int64_t pixel_stride,
                       int64_t timestamp_us, FrameLease&& lease,
                       lmflow::Packet* out_packet, std::string* out_error) {
  FrameLease local_lease = std::move(lease);
  if (!out_packet) {
    if (out_error) *out_error = "out_packet is null";
    return false;
  }
  if (!ValidateGeometry(data, width, height, row_stride, pixel_stride, 4, out_error)) {
    return false;
  }

  LMFlowBuffer buf{};
  buf.data = const_cast<uint8_t*>(data);
  buf.ndim = 3;
  buf.dtype = LMFLOW_DTYPE_U8;
  buf.flags = LMFLOW_BUF_FLAG_READONLY;
  buf.device = LMFLOW_DEVICE_CPU;
  buf.shape[0] = height;
  buf.shape[1] = width;
  buf.shape[2] = 4;
  buf.strides[0] = row_stride;
  buf.strides[1] = pixel_stride;
  buf.strides[2] = 1;

  LMFlowBufferReleaseFn rel_fn =
      local_lease.Armed() ? local_lease.release_fn() : &NoopBufferRelease;
  void* rel_ud = local_lease.Armed() ? local_lease.user_data() : nullptr;

  LMFlowPacket raw = lmflow_packet_adopt_buffer(&buf, timestamp_us, rel_fn, rel_ud);
  if (!raw.owner) {
    if (out_error) *out_error = lmflow_last_error();
    return false;
  }
  local_lease.Disarm();
  *out_packet = lmflow::Packet::Adopt(raw);
  return true;
}

bool AdoptLumaPlaneZeroCopy(const uint8_t* y_data, int32_t width, int32_t height,
                            int64_t row_stride, int64_t pixel_stride,
                            int64_t timestamp_us, FrameLease&& lease,
                            lmflow::Packet* out_packet, std::string* out_error) {
  FrameLease local_lease = std::move(lease);
  if (!out_packet) {
    if (out_error) *out_error = "out_packet is null";
    return false;
  }
  if (!ValidateGeometry(y_data, width, height, row_stride, pixel_stride, 1, out_error)) {
    return false;
  }

  LMFlowBuffer buf{};
  buf.data = const_cast<uint8_t*>(y_data);
  buf.ndim = 2;
  buf.dtype = LMFLOW_DTYPE_U8;
  buf.flags = LMFLOW_BUF_FLAG_READONLY;
  buf.device = LMFLOW_DEVICE_CPU;
  buf.shape[0] = height;
  buf.shape[1] = width;
  buf.strides[0] = row_stride;
  buf.strides[1] = pixel_stride;

  LMFlowBufferReleaseFn rel_fn =
      local_lease.Armed() ? local_lease.release_fn() : &NoopBufferRelease;
  void* rel_ud = local_lease.Armed() ? local_lease.user_data() : nullptr;

  LMFlowPacket raw = lmflow_packet_adopt_buffer(&buf, timestamp_us, rel_fn, rel_ud);
  if (!raw.owner) {
    if (out_error) *out_error = lmflow_last_error();
    return false;
  }
  local_lease.Disarm();
  *out_packet = lmflow::Packet::Adopt(raw);
  return true;
}

bool ConvertYuv420SpToRgbaPacket(const uint8_t* y_data, int64_t y_row_stride,
                                 int64_t y_pixel_stride, const uint8_t* uv_data,
                                 int64_t uv_row_stride, int64_t uv_pixel_stride,
                                 int32_t width, int32_t height, bool is_nv21,
                                 int64_t timestamp_us, FrameLease&& lease,
                                 lmflow::Packet* out_packet, std::string* out_error) {
  FrameLease local_lease = std::move(lease);
  if (!out_packet) {
    if (out_error) *out_error = "out_packet is null";
    return false;
  }
  if (!ValidateGeometry(y_data, width, height, y_row_stride, y_pixel_stride, 1, out_error)) {
    return false;
  }
  if (!uv_data) {
    if (out_error) *out_error = "YUV420SP UV plane pointer is null";
    return false;
  }
  if (uv_pixel_stride < 2) {
    if (out_error) *out_error = "YUV420SP uv_pixel_stride must be >= 2";
    return false;
  }
  const int32_t uv_w = (width + 1) / 2;
  const int32_t uv_h = (height + 1) / 2;
  int64_t min_uv_row = 0;
  if (!CheckedMulI64(uv_w, uv_pixel_stride, &min_uv_row) || uv_row_stride < min_uv_row) {
    if (out_error) *out_error = "YUV420SP uv_row_stride too small for chroma width";
    return false;
  }
  int64_t uv_row_ext = 0, uv_col_ext = 0, uv_total = 0;
  if (!CheckedMulI64(uv_h - 1, uv_row_stride, &uv_row_ext) ||
      !CheckedMulI64(uv_w - 1, uv_pixel_stride, &uv_col_ext) ||
      !CheckedAddI64(uv_row_ext, uv_col_ext, &uv_total)) {
    if (out_error) *out_error = "YUV420SP UV stride extent overflows int64";
    return false;
  }

  const int64_t out_shape[3] = {height, width, 4};
  LMFlowBuffer out_buf{};
  LMFlowPacket raw = lmflow_packet_new_buffer_uninit(
      3, out_shape, LMFLOW_DTYPE_U8, timestamp_us, &out_buf);
  if (!raw.owner || !out_buf.data) {
    if (out_error) *out_error = lmflow_last_error();
    return false;
  }

  auto* dst = static_cast<uint8_t*>(out_buf.data);
  for (int32_t y = 0; y < height; ++y) {
    const uint8_t* y_row = y_data + static_cast<int64_t>(y) * y_row_stride;
    const uint8_t* uv_row = uv_data + static_cast<int64_t>(y / 2) * uv_row_stride;
    uint8_t* out_row = dst + static_cast<size_t>(y) * static_cast<size_t>(width) * 4u;

    for (int32_t x = 0; x < width; ++x) {
      const int y_val = static_cast<int>(y_row[static_cast<int64_t>(x) * y_pixel_stride]);
      const uint8_t* uv_px = uv_row + static_cast<int64_t>(x / 2) * uv_pixel_stride;
      const int u_val = static_cast<int>(is_nv21 ? uv_px[1] : uv_px[0]) - 128;
      const int v_val = static_cast<int>(is_nv21 ? uv_px[0] : uv_px[1]) - 128;

      const int r = y_val + ((359 * v_val) >> 8);
      const int g = y_val - ((88 * u_val + 183 * v_val) >> 8);
      const int b = y_val + ((454 * u_val) >> 8);

      uint8_t* px = out_row + static_cast<size_t>(x) * 4u;
      px[0] = ClampU8(r);
      px[1] = ClampU8(g);
      px[2] = ClampU8(b);
      px[3] = 255;
    }
  }

  *out_packet = lmflow::Packet::Adopt(raw);
  return true;
}

}  // namespace lmflow_harmonyos
