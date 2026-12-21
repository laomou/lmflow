/*
 * mat.hpp — C++ RAII convenience layer for Rust-native CPU Mat (non-ABI).
 *
 * Mat storage, reference counting, and copy-on-write live in Rust.  This header
 * only exposes the stable C ABI in flow.h and does not introduce a second
 * ownership model.
 */
#ifndef LMFLOW_MAT_HPP_
#define LMFLOW_MAT_HPP_

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

#include "flow.hpp"

namespace lmflow {
namespace mat_detail {

inline std::string LastErrorOr(const char *fallback) {
  const char *message = lmflow_last_error();
  return (message && *message) ? std::string(message) : std::string(fallback);
}

[[noreturn]] inline void ThrowLastError(const char *fallback) {
  throw std::runtime_error(LastErrorOr(fallback));
}

inline void CheckStatus(LMFlowStatus status, const char *fallback) {
  if (status != LMFLOW_OK)
    ThrowLastError(fallback);
}

inline bool IsContiguousBuffer(const LMFlowBuffer &buffer) {
  const size_t element = lmflow_dtype_size(buffer.dtype);
  if (element == 0 || buffer.ndim <= 0 || buffer.ndim > LMFLOW_MAX_DIMS)
    return false;
  bool has_zero = false;
  for (int axis = 0; axis < buffer.ndim; ++axis) {
    if (buffer.shape[axis] < 0 || buffer.strides[axis] < 0)
      return false;
    if (buffer.shape[axis] == 0)
      has_zero = true;
  }
  if (has_zero)
    return true;
  uint64_t expected = element;
  for (int axis = buffer.ndim - 1; axis >= 0; --axis) {
    const int64_t extent = buffer.shape[axis];
    const int64_t step = buffer.strides[axis];
    if (extent > 1 && static_cast<uint64_t>(step) != expected)
      return false;
    if (extent > 1 && expected > UINT64_MAX / static_cast<uint64_t>(extent))
      return false;
    if (extent > 1)
      expected *= static_cast<uint64_t>(extent);
  }
  return true;
}

} // namespace mat_detail

/* Non-owning view descriptor.  It remains valid only while the source Mat is
 * alive and is not mutated.  A MutableMatView is an exclusive borrow: while it
 * is live, do not clone, convert, free, read, mutate, or otherwise access the
 * source Mat, and do not let the view outlive the Mat. */
class MatView {
public:
  MatView() : buffer_{} {}
  explicit MatView(LMFlowBuffer buffer) : buffer_(buffer) {}

  const void *data() const { return buffer_.data; }
  const void *readonly_data() const { return buffer_.data; }
  bool readonly() const {
    return (buffer_.flags & LMFLOW_BUF_FLAG_READONLY) != 0;
  }
  int32_t ndim() const { return buffer_.ndim; }
  int32_t dtype() const { return buffer_.dtype; }
  int32_t device() const { return buffer_.device; }
  size_t element_size() const { return lmflow_dtype_size(buffer_.dtype); }

  int64_t shape(int axis) const { return buffer_.shape[axis]; }
  int64_t stride(int axis) const { return buffer_.strides[axis]; }
  int64_t rows() const { return buffer_.shape[0]; }
  int64_t cols() const { return buffer_.shape[1]; }
  int64_t channels() const { return buffer_.ndim == 3 ? buffer_.shape[2] : 1; }

  bool is_contiguous() const {
    return mat_detail::IsContiguousBuffer(buffer_);
  }

  const LMFlowBuffer &raw() const { return buffer_; }

private:
  LMFlowBuffer buffer_{};
};

/* Non-owning exclusive writable view.  Finish all accesses through this view
 * before cloning or otherwise using the source Mat again. */
class MutableMatView {
public:
  MutableMatView() : buffer_{} {}
  explicit MutableMatView(LMFlowBuffer buffer) : buffer_(buffer) {}

  void *data() const { return buffer_.data; }
  bool readonly() const {
    return (buffer_.flags & LMFLOW_BUF_FLAG_READONLY) != 0;
  }
  int32_t ndim() const { return buffer_.ndim; }
  int32_t dtype() const { return buffer_.dtype; }
  int32_t device() const { return buffer_.device; }
  size_t element_size() const { return lmflow_dtype_size(buffer_.dtype); }

  int64_t shape(int axis) const { return buffer_.shape[axis]; }
  int64_t stride(int axis) const { return buffer_.strides[axis]; }
  int64_t rows() const { return buffer_.shape[0]; }
  int64_t cols() const { return buffer_.shape[1]; }
  int64_t channels() const { return buffer_.ndim == 3 ? buffer_.shape[2] : 1; }

  bool is_contiguous() const {
    return mat_detail::IsContiguousBuffer(buffer_);
  }

  LMFlowBuffer &raw() { return buffer_; }
  const LMFlowBuffer &raw() const { return buffer_; }

private:
  LMFlowBuffer buffer_{};
};

/* Move-only owner of one Rust Mat.  Clone shares storage until either Mat is
 * mutated.  Clone is forbidden while an exclusive mutable view is live. */
class Mat {
public:
  Mat() : handle_(nullptr) {}
  explicit Mat(LMFlowMat *handle) : handle_(handle) {}

  Mat(const Mat &) = delete;
  Mat &operator=(const Mat &) = delete;
  Mat(Mat &&other) noexcept : handle_(other.handle_) {
    other.handle_ = nullptr;
  }
  Mat &operator=(Mat &&other) noexcept {
    if (this != &other) {
      Destroy();
      handle_ = other.handle_;
      other.handle_ = nullptr;
    }
    return *this;
  }
  ~Mat() { Destroy(); }

  static Mat New(int32_t ndim, const int64_t *shape, int32_t dtype) {
    LMFlowMat *handle = lmflow_mat_new(ndim, shape, dtype);
    if (!handle)
      mat_detail::ThrowLastError("failed to allocate Mat");
    return Mat(handle);
  }

  /* Consumes packet.  On failure the restored engine reference is released
   * before throwing, so no packet is leaked or silently dropped. */
  static Mat FromPacket(Packet packet) {
    LMFlowPacket raw = packet.release();
    LMFlowMat *handle = lmflow_mat_from_packet(&raw);
    if (!handle) {
      // Snapshot the diagnostic before dropping the rejected packet: a custom
      // drop_fn or adopted buffer release callback may invoke C ABI calls and
      // overwrite thread-local lmflow_last_error().
      std::string error =
          mat_detail::LastErrorOr("failed to convert BUFFER packet to Mat");
      if (!raw.owner && raw.payload && raw.drop_fn) {
        raw.drop_fn(raw.payload);
      } else {
        Packet restored = Packet::Adopt(raw);
        (void)restored;
      }
      throw std::runtime_error(error);
    }
    return Mat(handle);
  }

  Mat Clone() const {
    if (!handle_)
      throw std::logic_error("cannot clone an empty Mat");
    LMFlowMat *clone = lmflow_mat_clone(handle_);
    if (!clone)
      mat_detail::ThrowLastError("failed to clone Mat");
    return Mat(clone);
  }

  /* Forbidden while a MutableMatView for this Mat is live. */
  MatView View() const {
    Require();
    LMFlowBuffer buffer{};
    mat_detail::CheckStatus(lmflow_mat_as_buffer(handle_, &buffer),
                            "failed to view Mat");
    return MatView(buffer);
  }

  /* The returned view exclusively borrows this Mat until the view is no
   * longer used.  End the view's lifetime before Clone/View/ToPacket/free. */
  MutableMatView MutableView() {
    Require();
    LMFlowBuffer buffer{};
    mat_detail::CheckStatus(lmflow_mat_make_mutable_buffer(handle_, &buffer),
                            "failed to obtain mutable Mat view");
    return MutableMatView(buffer);
  }

  /* Forbidden while a MutableMatView for this Mat is live.  On failure this
   * Mat retains ownership and remains usable. */
  Packet ToPacket() {
    Require();
    LMFlowPacket raw = lmflow_mat_to_packet(handle_);
    if (!raw.owner)
      mat_detail::ThrowLastError("failed to convert Mat to BUFFER packet");
    handle_ = nullptr;
    return Packet::Adopt(raw);
  }

  LMFlowMat *release() {
    LMFlowMat *outgoing = handle_;
    handle_ = nullptr;
    return outgoing;
  }

  LMFlowMat *get() const { return handle_; }
  bool empty() const { return handle_ == nullptr; }

private:
  void Require() const {
    if (!handle_)
      throw std::logic_error("cannot access an empty Mat");
  }
  void Destroy() {
    if (handle_)
      lmflow_mat_free(handle_);
    handle_ = nullptr;
  }

  LMFlowMat *handle_;
};

} // namespace lmflow

#endif // LMFLOW_MAT_HPP_
