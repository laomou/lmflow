#ifndef LMFLOW_IOS_FRAME_ADAPTER_HPP_
#define LMFLOW_IOS_FRAME_ADAPTER_HPP_

#include <cstdint>
#include <string>
#include <vector>

#include "lmflow/flow.hpp"

namespace lmflow_ios_vision {

using FrameReleaseFn = void (*)(void* user_data);

// Zero-copy wraps a 2D [H, W] U8 luma plane (e.g. CoreVideo NV12 plane 0) into an LMFlow Packet.
// Ownership semantics (matching lmflow_packet_adopt_buffer):
//   - On success: returns non-empty Packet; release_fn(user_data) is invoked exactly once when
//     the Packet and all its shared clones are dropped.
//   - On failure: returns empty Packet, populates error_out, and invokes release_fn(user_data)
//     immediately if release_on_error is true (so callers can hand off locked CVPixelBuffers
//     without duplicating cleanup paths).
lmflow::Packet AdoptLumaPlaneZeroCopy(const uint8_t* base,
                                      int width,
                                      int height,
                                      int64_t row_stride_bytes,
                                      int64_t timestamp_us,
                                      FrameReleaseFn release_fn,
                                      void* user_data,
                                      bool release_on_error,
                                      std::string* error_out);

// Zero-copy wraps a 3D [H, W, 4] U8 BGRA or RGBA frame (e.g. CoreVideo kCVPixelFormatType_32BGRA)
// into an LMFlow Packet with metadata pixel_format="bgra"|"rgba".
lmflow::Packet AdoptColor4PlaneZeroCopy(const uint8_t* base,
                                        int width,
                                        int height,
                                        int64_t row_stride_bytes,
                                        bool is_bgra,
                                        int64_t timestamp_us,
                                        FrameReleaseFn release_fn,
                                        void* user_data,
                                        bool release_on_error,
                                        std::string* error_out);

// Generates an animated 2D [H, W] U8 luma pattern with optional row padding for iOS Simulator
// preview and headless CI benchmarks.
void FillSyntheticLumaFrame(uint8_t* dst,
                            int width,
                            int height,
                            int64_t row_stride_bytes,
                            uint64_t frame_index);

// Generates an animated 3D [H, W, 4] U8 BGRA frame with optional row padding.
void FillSyntheticBgraFrame(uint8_t* dst,
                            int width,
                            int height,
                            int64_t row_stride_bytes,
                            uint64_t frame_index);

}  // namespace lmflow_ios_vision

#endif  // LMFLOW_IOS_FRAME_ADAPTER_HPP_
