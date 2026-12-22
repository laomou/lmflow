// gpu_buffer_bridge.cc — OpenCL <-> cross-plugin LMFlowGpuBuffer bridge kernels.
//
// Registers:
// - "OclExportGpuBuffer": lmflow::ocl::Image -> LMFlowGpuBuffer ("lmflow.gpu.Buffer")
// - "OclImportGpuBuffer": LMFlowGpuBuffer ("lmflow.gpu.Buffer") -> lmflow::ocl::Image
#include <string>

#include <lmflow/gpu_buffer.hpp>
#include <lmflow/opencl.hpp>

namespace {

LMFlowGpuLayout ParseLayoutOption(const std::string& s) {
  if (s == "nchw" || s == "NCHW") return LMFLOW_GPU_LAYOUT_NCHW;
  if (s == "nhwc" || s == "NHWC") return LMFLOW_GPU_LAYOUT_NHWC;
  if (s == "linear" || s == "LINEAR") return LMFLOW_GPU_LAYOUT_LINEAR;
  return LMFLOW_GPU_LAYOUT_UNKNOWN;
}

LMFlowGpuFormat ParseFormatOption(const std::string& s) {
  if (s == "tensor" || s == "TENSOR") return LMFLOW_GPU_FORMAT_TENSOR;
  if (s == "rgb8" || s == "RGB8") return LMFLOW_GPU_FORMAT_RGB8;
  if (s == "rgba8" || s == "RGBA8") return LMFLOW_GPU_FORMAT_RGBA8;
  if (s == "bgr8" || s == "BGR8") return LMFLOW_GPU_FORMAT_BGR8;
  if (s == "bgra8" || s == "BGRA8") return LMFLOW_GPU_FORMAT_BGRA8;
  if (s == "r8" || s == "R8") return LMFLOW_GPU_FORMAT_R8;
  if (s == "rgb_f32" || s == "RGB_F32") return LMFLOW_GPU_FORMAT_RGB_F32;
  return LMFLOW_GPU_FORMAT_UNKNOWN;
}

class OclExportGpuBufferKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSet<lmflow::ocl::Image>(0);
    c.OutputSet<LMFlowGpuBuffer>(0);
  }

  lmflow::Status Initialize(lmflow::Context& cc) override {
    layout_ = ParseLayoutOption(cc.OptionStr("layout", ""));
    format_ = ParseFormatOption(cc.OptionStr("format", ""));
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    lmflow::Packet input = cc.TakeInput(0);
    const lmflow::ocl::Image* image = input.TryGet<lmflow::ocl::Image>();
    if (!image || !image->valid()) {
      return cc.Fail("OclExportGpuBuffer expects a valid ocl::Image input");
    }
    cc.Emit(0, lmflow::ocl::ExportGpuBuffer(std::move(input), format_, layout_));
    return lmflow::Status::Ok();
  }

 private:
  LMFlowGpuLayout layout_ = LMFLOW_GPU_LAYOUT_UNKNOWN;
  LMFlowGpuFormat format_ = LMFLOW_GPU_FORMAT_UNKNOWN;
};

class OclImportGpuBufferKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSet<LMFlowGpuBuffer>(0);
    c.OutputSet<lmflow::ocl::Image>(0);
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    lmflow::Packet input = cc.TakeInput(0);
    if (!lmflow::gpu::TryGet(input)) {
      return cc.Fail("OclImportGpuBuffer expects a valid LMFlowGpuBuffer input");
    }
    lmflow::ocl::Image img = lmflow::ocl::ImportGpuBuffer(input, lmflow::ocl::Context::Shared());
    cc.Emit(0, lmflow::Packet::Make<lmflow::ocl::Image>(std::move(img)));
    return lmflow::Status::Ok();
  }
};

}  // namespace

LMFLOW_REGISTER_GPU_BUFFER_TYPE()
LMFLOW_REGISTER_KERNEL_AS(OclExportGpuBufferKernel, "OclExportGpuBuffer")
LMFLOW_REGISTER_KERNEL_AS(OclImportGpuBufferKernel, "OclImportGpuBuffer")
