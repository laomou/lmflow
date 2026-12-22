// lmflow/gpu_buffer.hpp — C++17 ergonomics for the cross-plugin LMFlowGpuBuffer contract.
//
// Header-only, zero GPU SDK dependencies. Safe to include in any core kernel,
// Vulkan/OpenCL adapter, FFmpeg decoder, or out-of-tree plugin (lmflow-ncnn,
// lmflow-onnx, Android CameraX JNI, etc.).

#ifndef LMFLOW_GPU_BUFFER_HPP
#define LMFLOW_GPU_BUFFER_HPP

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#if !defined(_WIN32)
#include <errno.h>
#include <poll.h>
#include <unistd.h>
#endif

#ifdef LMFLOW_KERNEL_PLUGIN
#include "lmflow/plugin.h"
#endif
#include "lmflow/flow.hpp"
#include "lmflow/gpu_buffer.h"

LMFLOW_DECLARE_TYPE_NAME(LMFlowGpuBuffer, LMFLOW_GPU_BUFFER_TYPE_NAME)

namespace lmflow::gpu {

// Deterministic Core ABI v6 type ID for "lmflow.gpu.Buffer".
inline uint64_t TypeId() noexcept {
  return lmflow::TypeId<LMFlowGpuBuffer>();
}

// Idempotent registration of LMFlowGpuBuffer in the active runtime or plugin host.
inline void RegisterType() {
  lmflow::RegisterType<LMFlowGpuBuffer>();
}

// Zero-initialized descriptor with struct_size and ABI version set.
inline LMFlowGpuBuffer MakeDescriptor() noexcept {
  LMFlowGpuBuffer desc;
  lmflow_gpu_buffer_init(&desc);
  return desc;
}

// Populate tensor shape, ndim, dtype, layout, and byte_size cleanly.
inline void SetTensorShape(LMFlowGpuBuffer& desc,
                           int ndim,
                           const int64_t* shape,
                           int32_t dtype,
                           LMFlowGpuLayout layout = LMFLOW_GPU_LAYOUT_NCHW) {
  if (ndim < 0 || ndim > static_cast<int>(LMFLOW_GPU_MAX_NDIM) || (ndim > 0 && !shape)) {
    throw std::invalid_argument("lmflow::gpu::SetTensorShape: invalid ndim or shape");
  }
  desc.ndim = static_cast<uint32_t>(ndim);
  desc.dtype = dtype;
  desc.layout = static_cast<uint32_t>(layout);
  uint64_t elems = (ndim > 0) ? 1 : 0;
  for (int i = 0; i < static_cast<int>(LMFLOW_GPU_MAX_NDIM); ++i) {
    if (i < ndim) {
      if (shape[i] < 0) {
        throw std::invalid_argument("lmflow::gpu::SetTensorShape: negative dimension");
      }
      desc.tensor_shape[i] = shape[i];
      elems *= static_cast<uint64_t>(shape[i]);
    } else {
      desc.tensor_shape[i] = 0;
    }
  }
  const size_t elem_bytes = lmflow_dtype_size(dtype);
  if (elem_bytes > 0) {
    desc.byte_size = elems * static_cast<uint64_t>(elem_bytes);
  }
  if (desc.format == LMFLOW_GPU_FORMAT_UNKNOWN) {
    desc.format = LMFLOW_GPU_FORMAT_TENSOR;
  }
}

namespace detail {

template <typename Owner>
struct OwnedGpuBuffer {
  LMFlowGpuBuffer desc;
  Owner owner;
};

template <typename Owner>
void DropOwnedGpuBuffer(void* p) {
  delete static_cast<OwnedGpuBuffer<Owner>*>(p);
}

// Note: LMFlowGpuBuffer is always the first member (standard-layout offset 0) of
// OwnedGpuBuffer<Owner>, so LMFlowPacket::payload points directly at LMFlowGpuBuffer.
template <typename Owner>
void AssertZeroOffset() {
  static_assert(offsetof(OwnedGpuBuffer<Owner>, desc) == 0,
                "LMFlowGpuBuffer must be at offset 0 of OwnedGpuBuffer");
}

}  // namespace detail

// Create an LMFlow Packet carrying desc while keeping owner alive until the
// last packet reference (across all fan-out consumers) is dropped.
//
// setup_owner (optional): called as setup_owner(desc, owner) after owner is
// moved into its stable heap address so desc.owner_ctx / desc.sync.sync_ctx
// can safely point at &owner.
template <typename Owner, typename SetupFn>
Packet MakePacket(LMFlowGpuBuffer desc, Owner owner, SetupFn&& setup_owner) {
  detail::AssertZeroOffset<Owner>();
  RegisterType();
  auto box = std::make_unique<detail::OwnedGpuBuffer<Owner>>(
      detail::OwnedGpuBuffer<Owner>{desc, std::move(owner)});
  setup_owner(box->desc, box->owner);
  const int st = lmflow_gpu_buffer_validate(&box->desc);
  if (st != LMFLOW_OK) {
    throw std::invalid_argument("lmflow::gpu::MakePacket: invalid LMFlowGpuBuffer descriptor");
  }
  LMFlowPacket raw{};
  raw.payload = box.get();
  raw.type_id = TypeId();
  raw.timestamp = LMFLOW_TS_UNSET;
  raw.owner = nullptr;
  raw.drop_fn = &detail::DropOwnedGpuBuffer<Owner>;
  box.release();
  return Packet::Adopt(raw);
}

template <typename Owner>
Packet MakePacket(LMFlowGpuBuffer desc, Owner owner) {
  return MakePacket(desc, std::move(owner), [](LMFlowGpuBuffer&, Owner&) {});
}

// Borrow the LMFlowGpuBuffer from a Packet, or nullptr if type does not match.
inline const LMFlowGpuBuffer* TryGet(const Packet& pkt) noexcept {
  const LMFlowGpuBuffer* buf = pkt.TryGet<LMFlowGpuBuffer>();
  if (!buf) return nullptr;
  return (lmflow_gpu_buffer_validate(buf) == LMFLOW_OK) ? buf : nullptr;
}

// Wait on the buffer's synchronization primitive on the host (handles wait_fn
// and POSIX sync_fd via poll()).
inline int WaitReady(const LMFlowGpuBuffer& buf, uint64_t timeout_ns = UINT64_MAX) noexcept {
  if (buf.sync.kind == LMFLOW_GPU_SYNC_NONE) return LMFLOW_OK;
  if (buf.sync.wait_fn) {
    return buf.sync.wait_fn(buf.sync.sync_ctx, timeout_ns);
  }
#if !defined(_WIN32)
  if (buf.sync.kind == LMFLOW_GPU_SYNC_FD) {
    const int fd = buf.sync.native.sync_fd.fd;
    if (fd < 0) return LMFLOW_OK;
    struct pollfd pfd;
    pfd.fd = fd;
    pfd.events = POLLIN;
    pfd.revents = 0;
    int timeout_ms = -1;
    if (timeout_ns != UINT64_MAX) {
      const uint64_t ms = timeout_ns / 1000000ull;
      timeout_ms = (ms > 2147483647ull) ? 2147483647 : static_cast<int>(ms);
    }
    int rc = 0;
    do {
      rc = ::poll(&pfd, 1, timeout_ms);
    } while (rc < 0 && errno == EINTR);
    if (rc > 0) return LMFLOW_OK;
    if (rc == 0) return LMFLOW_ERR_TIMEOUT;
    return LMFLOW_ERR_KERNEL;
  }
#endif
  return lmflow_gpu_buffer_wait(&buf, timeout_ns);
}

// Export a fresh POSIX FD if supported by the producer.
inline int ExportMemoryFd(const LMFlowGpuBuffer& buf,
                          uint32_t handle_type,
                          int* out_fd) noexcept {
  if (!out_fd) return LMFLOW_ERR_INVALID_ARG;
  *out_fd = -1;
  if (buf.export_memory_fd) {
    return buf.export_memory_fd(buf.owner_ctx, handle_type, out_fd);
  }
#if !defined(_WIN32)
  if (buf.handle_kind == LMFLOW_GPU_HANDLE_DMABUF && buf.handle.dmabuf.fd >= 0) {
    const int dup_fd = ::dup(buf.handle.dmabuf.fd);
    if (dup_fd < 0) return LMFLOW_ERR_KERNEL;
    *out_fd = dup_fd;
    return LMFLOW_OK;
  }
#endif
  return LMFLOW_ERR_UNSUPPORTED;
}

// RAII host-access guard: waits for producer sync, then yields a readable host
// pointer either from buf.host_ptr (zero-copy) or buf.host_map/host_unmap.
class HostMapGuard {
 public:
  explicit HostMapGuard(const LMFlowGpuBuffer& buf, uint64_t timeout_ns = UINT64_MAX)
      : buf_(&buf) {
    const int wst = WaitReady(buf, timeout_ns);
    if (wst != LMFLOW_OK) {
      throw std::runtime_error("lmflow::gpu::HostMapGuard: sync wait failed (status=" +
                               std::to_string(wst) + ")");
    }
    if (buf.host_ptr != nullptr) {
      ptr_ = buf.host_ptr;
      bytes_ = static_cast<size_t>(buf.byte_size);
      mapped_via_cb_ = false;
      return;
    }
    if (buf.host_map != nullptr) {
      void* p = nullptr;
      size_t n = 0;
      const int mst = buf.host_map(buf.owner_ctx, &p, &n);
      if (mst != LMFLOW_OK || !p) {
        throw std::runtime_error("lmflow::gpu::HostMapGuard: host_map failed (status=" +
                                 std::to_string(mst) + ")");
      }
      ptr_ = p;
      bytes_ = n;
      mapped_via_cb_ = true;
      return;
    }
    throw std::runtime_error(
        "lmflow::gpu::HostMapGuard: buffer is device-only and provides no host_map callback");
  }

  ~HostMapGuard() {
    if (mapped_via_cb_ && buf_ && buf_->host_unmap && ptr_) {
      buf_->host_unmap(buf_->owner_ctx, ptr_);
    }
  }

  HostMapGuard(const HostMapGuard&) = delete;
  HostMapGuard& operator=(const HostMapGuard&) = delete;

  const void* data() const noexcept { return ptr_; }
  size_t byte_size() const noexcept { return bytes_; }

 private:
  const LMFlowGpuBuffer* buf_ = nullptr;
  void* ptr_ = nullptr;
  size_t bytes_ = 0;
  bool mapped_via_cb_ = false;
};

// Materialize a host-mappable LMFlowGpuBuffer as a standard CPU LMFlowBuffer packet.
inline Packet DownloadToCpuPacket(const LMFlowGpuBuffer& buf,
                                  uint64_t timeout_ns = UINT64_MAX) {
  HostMapGuard map(buf, timeout_ns);
  int ndim = static_cast<int>(buf.ndim);
  int64_t shape[LMFLOW_GPU_MAX_NDIM] = {0, 0, 0, 0};
  int32_t dtype = buf.dtype;
  if (ndim > 0) {
    for (int i = 0; i < ndim; ++i) shape[i] = buf.tensor_shape[i];
  } else if (buf.width > 0 && buf.height > 0 && buf.channels > 0) {
    ndim = 3;
    shape[0] = static_cast<int64_t>(buf.height);
    shape[1] = static_cast<int64_t>(buf.width);
    shape[2] = static_cast<int64_t>(buf.channels);
    if (dtype == 0) dtype = LMFLOW_DTYPE_U8;
  } else {
    ndim = 1;
    shape[0] = static_cast<int64_t>(map.byte_size());
    dtype = LMFLOW_DTYPE_U8;
  }
  LMFlowBuffer out{};
  Packet pkt = Packet::NewBufferUninitialized(ndim, shape, dtype, &out);
  if (pkt.IsEmpty()) {
    throw std::runtime_error("lmflow::gpu::DownloadToCpuPacket: buffer allocation failed");
  }
  size_t out_nbytes = lmflow_dtype_size(out.dtype);
  for (int i = 0; i < out.ndim; ++i) {
    out_nbytes *= static_cast<size_t>(out.shape[i]);
  }
  const size_t copy_bytes = (map.byte_size() < out_nbytes) ? map.byte_size() : out_nbytes;
  if (copy_bytes > 0) {
    std::memcpy(out.data, map.data(), copy_bytes);
  }
  return pkt;
}

}  // namespace lmflow::gpu

// Convenience macro for plugins / adapters to register "lmflow.gpu.Buffer" alongside kernels.
#define LMFLOW_REGISTER_GPU_BUFFER_TYPE()                                     \
  namespace {                                                                 \
  struct LmflowGpuBufferAutoRegister_ {                                       \
    LmflowGpuBufferAutoRegister_() { ::lmflow::gpu::RegisterType(); }         \
  };                                                                          \
  static const LmflowGpuBufferAutoRegister_ g_lmflow_gpu_buffer_auto_reg_{};  \
  }

#endif  // LMFLOW_GPU_BUFFER_HPP
