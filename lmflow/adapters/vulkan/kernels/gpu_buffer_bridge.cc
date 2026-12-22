// gpu_buffer_bridge.cc — Vulkan <-> cross-plugin LMFlowGpuBuffer bridge kernels.
//
// Registers:
// - "VkExportGpuBuffer": lmflow::vk::Image -> LMFlowGpuBuffer ("lmflow.gpu.Buffer")
// - "VkImportGpuBuffer": LMFlowGpuBuffer ("lmflow.gpu.Buffer") -> lmflow::vk::Image
#include <string>

#include <lmflow/gpu_buffer.hpp>
#include <lmflow/vulkan.hpp>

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

class VkExportGpuBufferKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSet<lmflow::vk::Image>(0);
    c.OutputSet<LMFlowGpuBuffer>(0);
  }

  lmflow::Status Initialize(lmflow::Context& cc) override {
    ensure_exportable_fd_ = cc.OptionBool("export_fd", false) ||
                            cc.OptionBool("require_exportable", false);
    layout_ = ParseLayoutOption(cc.OptionStr("layout", ""));
    format_ = ParseFormatOption(cc.OptionStr("format", ""));
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    lmflow::Packet input = cc.TakeInput(0);
    const lmflow::vk::Image* image = input.TryGet<lmflow::vk::Image>();
    if (!image || !image->valid()) {
      return cc.Fail("VkExportGpuBuffer expects a valid vk::Image input");
    }
    lmflow::Packet out = lmflow::vk::ExportGpuBuffer(
        std::move(input), format_, layout_, ensure_exportable_fd_);
    cc.Emit(0, std::move(out));
    return lmflow::Status::Ok();
  }

 private:
  bool ensure_exportable_fd_ = false;
  LMFlowGpuLayout layout_ = LMFLOW_GPU_LAYOUT_UNKNOWN;
  LMFlowGpuFormat format_ = LMFLOW_GPU_FORMAT_UNKNOWN;
};

class VkImportGpuBufferKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSet<LMFlowGpuBuffer>(0);
    c.OutputSet<lmflow::vk::Image>(0);
  }

  lmflow::Status Initialize(lmflow::Context& cc) override {
    exportable_ = cc.OptionBool("exportable", false);
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    lmflow::Packet input = cc.TakeInput(0);
    if (!lmflow::gpu::TryGet(input)) {
      return cc.Fail("VkImportGpuBuffer expects a valid LMFlowGpuBuffer input");
    }
    lmflow::vk::Image img = lmflow::vk::ImportGpuBuffer(
        input, lmflow::vk::Context::Shared(), exportable_);
    cc.Emit(0, lmflow::Packet::Make<lmflow::vk::Image>(std::move(img)));
    return lmflow::Status::Ok();
  }

 private:
  bool exportable_ = false;
};

}  // namespace

LMFLOW_REGISTER_GPU_BUFFER_TYPE()
LMFLOW_REGISTER_KERNEL_AS(VkExportGpuBufferKernel, "VkExportGpuBuffer")
LMFLOW_REGISTER_KERNEL_AS(VkImportGpuBufferKernel, "VkImportGpuBuffer")
