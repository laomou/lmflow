// gpu_buffer_host.cc — Zero-copy host LMFlowBuffer <-> cross-plugin LMFlowGpuBuffer bridge kernels.
//
// Registers:
// - "GpuBufferFromHost": LMFLOW_TYPE_BUFFER (CPU) -> LMFlowGpuBuffer (zero-copy borrow)
// - "GpuBufferToHost":   LMFlowGpuBuffer -> LMFLOW_TYPE_BUFFER (sync wait + host map/download)
#include <cstdint>
#include <string>

#include <lmflow/gpu_buffer.hpp>

namespace {

struct BorrowedHostOwner {
  lmflow::Packet packet;
  const void* data = nullptr;
  size_t byte_size = 0;
};

int BorrowedHostMap(void* owner_ctx, void** out_ptr, size_t* out_bytes) {
  auto* owner = static_cast<BorrowedHostOwner*>(owner_ctx);
  if (!owner || !owner->data || !out_ptr || !out_bytes) return LMFLOW_ERR_INVALID_ARG;
  *out_ptr = const_cast<void*>(owner->data);
  *out_bytes = owner->byte_size;
  return LMFLOW_OK;
}

void BorrowedHostUnmap(void* /*owner_ctx*/, void* /*mapped_ptr*/) {}

LMFlowGpuLayout ParseLayout(const std::string& s) {
  if (s == "nchw" || s == "NCHW") return LMFLOW_GPU_LAYOUT_NCHW;
  if (s == "nhwc" || s == "NHWC") return LMFLOW_GPU_LAYOUT_NHWC;
  if (s == "linear" || s == "LINEAR") return LMFLOW_GPU_LAYOUT_LINEAR;
  return LMFLOW_GPU_LAYOUT_UNKNOWN;
}

LMFlowGpuFormat ParseFormat(const std::string& s) {
  if (s == "tensor" || s == "TENSOR") return LMFLOW_GPU_FORMAT_TENSOR;
  if (s == "rgb8" || s == "RGB8") return LMFLOW_GPU_FORMAT_RGB8;
  if (s == "rgba8" || s == "RGBA8") return LMFLOW_GPU_FORMAT_RGBA8;
  if (s == "bgr8" || s == "BGR8") return LMFLOW_GPU_FORMAT_BGR8;
  if (s == "bgra8" || s == "BGRA8") return LMFLOW_GPU_FORMAT_BGRA8;
  if (s == "r8" || s == "R8") return LMFLOW_GPU_FORMAT_R8;
  if (s == "rgb_f32" || s == "RGB_F32") return LMFLOW_GPU_FORMAT_RGB_F32;
  return LMFLOW_GPU_FORMAT_UNKNOWN;
}

class GpuBufferFromHostKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
    c.OutputSet<LMFlowGpuBuffer>(0);
  }

  lmflow::Status Initialize(lmflow::Context& cc) override {
    layout_ = ParseLayout(cc.OptionStr("layout", ""));
    format_ = ParseFormat(cc.OptionStr("format", ""));
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    lmflow::Packet input = cc.TakeInput(0);
    LMFlowBuffer buf{};
    if (!input.AsBuffer(&buf) || !buf.data) {
      return cc.Fail("GpuBufferFromHost expects a valid CPU LMFlowBuffer input");
    }
    if (buf.device != LMFLOW_DEVICE_CPU) {
      return cc.Fail("GpuBufferFromHost requires LMFLOW_DEVICE_CPU buffer");
    }
    if (!lmflow::BufferIsContiguous(buf)) {
      return cc.Fail("GpuBufferFromHost requires a contiguous LMFlowBuffer");
    }

    LMFlowGpuBuffer desc = lmflow::gpu::MakeDescriptor();
    desc.handle_kind = LMFLOW_GPU_HANDLE_HOST_BUFFER;
    desc.memory_space = LMFLOW_GPU_MEMORY_HOST_PINNED;
    desc.flags = LMFLOW_GPU_FLAG_READONLY | LMFLOW_GPU_FLAG_HOST_VISIBLE |
                 LMFLOW_GPU_FLAG_HOST_COHERENT;

    const LMFlowGpuLayout resolved_layout =
        (layout_ != LMFLOW_GPU_LAYOUT_UNKNOWN)
            ? layout_
            : (buf.ndim == 3 ? LMFLOW_GPU_LAYOUT_NHWC : LMFLOW_GPU_LAYOUT_NCHW);
    lmflow::gpu::SetTensorShape(desc, buf.ndim, buf.shape, buf.dtype, resolved_layout);
    if (format_ != LMFLOW_GPU_FORMAT_UNKNOWN) {
      desc.format = static_cast<uint32_t>(format_);
    } else if (buf.ndim == 3 && buf.dtype == LMFLOW_DTYPE_U8 && buf.shape[2] == 3) {
      desc.format = LMFLOW_GPU_FORMAT_RGB8;
    } else if (buf.ndim == 3 && buf.dtype == LMFLOW_DTYPE_U8 && buf.shape[2] == 4) {
      desc.format = LMFLOW_GPU_FORMAT_RGBA8;
    }

    if (buf.ndim == 3) {
      if (resolved_layout == LMFLOW_GPU_LAYOUT_NHWC) {
        desc.height = static_cast<uint32_t>(buf.shape[0]);
        desc.width = static_cast<uint32_t>(buf.shape[1]);
        desc.channels = static_cast<uint32_t>(buf.shape[2]);
      } else {
        desc.channels = static_cast<uint32_t>(buf.shape[0]);
        desc.height = static_cast<uint32_t>(buf.shape[1]);
        desc.width = static_cast<uint32_t>(buf.shape[2]);
      }
    } else if (buf.ndim == 4 && resolved_layout == LMFLOW_GPU_LAYOUT_NCHW) {
      desc.channels = static_cast<uint32_t>(buf.shape[1]);
      desc.height = static_cast<uint32_t>(buf.shape[2]);
      desc.width = static_cast<uint32_t>(buf.shape[3]);
    }
    desc.plane_count = 1;
    desc.planes[0].offset = 0;
    desc.planes[0].height = desc.height;
    desc.planes[0].stride = (buf.ndim >= 2) ? static_cast<uint32_t>(buf.strides[0]) : 0;

    size_t buf_nbytes = lmflow_dtype_size(buf.dtype);
    for (int i = 0; i < buf.ndim; ++i) {
      buf_nbytes *= static_cast<size_t>(buf.shape[i]);
    }
    desc.byte_size = static_cast<uint64_t>(buf_nbytes);
    desc.handle.host_buffer.ptr = buf.data;
    desc.handle.host_buffer.size = static_cast<uint64_t>(buf_nbytes);

    BorrowedHostOwner owner;
    owner.data = buf.data;
    owner.byte_size = buf_nbytes;
    owner.packet = std::move(input);

    lmflow::Packet out = lmflow::gpu::MakePacket(
        desc, std::move(owner), [](LMFlowGpuBuffer& d, BorrowedHostOwner& o) {
          d.owner_ctx = &o;
          d.host_map = &BorrowedHostMap;
          d.host_unmap = &BorrowedHostUnmap;
        });
    cc.Emit(0, std::move(out));
    return lmflow::Status::Ok();
  }

 private:
  LMFlowGpuLayout layout_ = LMFLOW_GPU_LAYOUT_UNKNOWN;
  LMFlowGpuFormat format_ = LMFLOW_GPU_FORMAT_UNKNOWN;
};

class GpuBufferToHostKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSet<LMFlowGpuBuffer>(0);
    c.OutputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    lmflow::Packet input = cc.TakeInput(0);
    const LMFlowGpuBuffer* gpu = lmflow::gpu::TryGet(input);
    if (!gpu) return cc.Fail("GpuBufferToHost expects a valid LMFlowGpuBuffer input");
    lmflow::Packet cpu = lmflow::gpu::DownloadToCpuPacket(*gpu);
    cc.Emit(0, std::move(cpu));
    return lmflow::Status::Ok();
  }
};

}  // namespace

LMFLOW_REGISTER_GPU_BUFFER_TYPE()
LMFLOW_REGISTER_KERNEL_AS(GpuBufferFromHostKernel, "GpuBufferFromHost")
LMFLOW_REGISTER_KERNEL_AS(GpuBufferToHostKernel, "GpuBufferToHost")
