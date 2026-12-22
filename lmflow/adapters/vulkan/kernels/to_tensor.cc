// to_tensor.cc — Vulkan fused image-to-tensor preprocessing kernel ("VkToTensor").
//
// Converts a 3D [H, W, C] (or 2D [H, W]) U8 or F32 vk::Image into a normalized
// F32 NCHW [out_c, out_h, out_w] (or [1, out_c, out_h, out_w] when add_batch=true)
// or NHWC [out_h, out_w, out_c] vk::Image in a single GPU compute dispatch.
// Supports optional fused bilinear resize, RGBA->RGB alpha strip, BGR<->RGB swap,
// and exportable external-memory allocation for zero-copy cross-plugin handoff.
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <lmflow/vulkan.hpp>

#include "to_tensor_spv.h"

namespace {

struct ToTensorParams {
  uint32_t in_h;
  uint32_t in_w;
  uint32_t in_c;
  uint32_t out_h;
  uint32_t out_w;
  uint32_t out_c;
  uint32_t is_u8;
  uint32_t swap_rb;
  uint32_t layout_nchw;
  float scale_y;
  float scale_x;
  float value_scale;
  float mean0;
  float mean1;
  float mean2;
  float inv_std0;
  float inv_std1;
  float inv_std2;
};
static_assert(sizeof(ToTensorParams) == 72, "ToTensorParams must match push_constant layout");

constexpr uint32_t kLocalSize = 8;

class VkToTensorKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSet<lmflow::vk::Image>(0);
    c.OutputSet<lmflow::vk::Image>(0);
  }

  lmflow::Status Initialize(lmflow::Context& cc) override {
    lmflow::vk::detail::WarnIfForcedStaging(cc);
    out_h_ = cc.HasOption("out_h") ? cc.OptionI64("out_h", 0) : cc.OptionI64("height", 0);
    out_w_ = cc.HasOption("out_w") ? cc.OptionI64("out_w", 0) : cc.OptionI64("width", 0);
    if (out_h_ < 0 || out_w_ < 0) {
      return cc.Fail("VkToTensor out_h and out_w must be >= 0 (0 = keep input size)");
    }
    has_scale_ = cc.HasOption("scale");
    if (has_scale_) {
      scale_ = static_cast<float>(cc.OptionF64("scale", 1.0));
      if (!std::isfinite(scale_)) return cc.Fail("VkToTensor scale must be finite");
    }
    swap_rb_ = cc.OptionBool("swap_rb", false);
    add_batch_ = cc.OptionBool("add_batch", false);
    exportable_ = cc.OptionBool("exportable", false);
    drop_alpha_ = cc.OptionBool("drop_alpha", true);

    std::string layout = cc.OptionStr("layout", "nchw");
    if (layout == "nchw" || layout == "NCHW") {
      layout_nchw_ = true;
    } else if (layout == "nhwc" || layout == "NHWC") {
      layout_nchw_ = false;
    } else {
      return cc.Fail("VkToTensor layout must be 'nchw' or 'nhwc'");
    }

    if (cc.HasOption("mean")) {
      double m[4] = {};
      const size_t n = cc.OptionArray("mean", m, 4);
      if (n != 1 && n != 3) {
        return cc.Fail("VkToTensor mean must be an array of 1 or 3 numbers");
      }
      for (size_t i = 0; i < 3; ++i) {
        const double v = (n == 1) ? m[0] : m[i];
        if (!std::isfinite(v)) return cc.Fail("VkToTensor mean entries must be finite");
        mean_[i] = static_cast<float>(v);
      }
    }
    if (cc.HasOption("std")) {
      double s[4] = {};
      const size_t n = cc.OptionArray("std", s, 4);
      if (n != 1 && n != 3) {
        return cc.Fail("VkToTensor std must be an array of 1 or 3 numbers");
      }
      for (size_t i = 0; i < 3; ++i) {
        const double v = (n == 1) ? s[0] : s[i];
        if (!std::isfinite(v) || v == 0.0) {
          return cc.Fail("VkToTensor std entries must be finite and non-zero");
        }
        inv_std_[i] = static_cast<float>(1.0 / v);
      }
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    lmflow::Packet input = cc.TakeInput(0);
    const lmflow::vk::Image* image = input.TryGet<lmflow::vk::Image>();
    if (!image || !image->valid()) {
      return cc.Fail("VkToTensor expects a valid vk::Image input");
    }
    const bool is_u8 = (image->dtype() == LMFLOW_DTYPE_U8);
    if (!is_u8 && image->dtype() != LMFLOW_DTYPE_F32) {
      return cc.Fail("VkToTensor supports LMFLOW_DTYPE_U8 and LMFLOW_DTYPE_F32 inputs only");
    }
    const int ndim = image->ndim();
    if (ndim != 2 && ndim != 3) {
      return cc.Fail("VkToTensor expects a 2D [H,W] or 3D [H,W,C] image");
    }

    const int64_t in_h = image->shape(0);
    const int64_t in_w = image->shape(1);
    const int64_t in_c = (ndim == 3) ? image->shape(2) : 1;
    if (in_c != 1 && in_c != 3 && in_c != 4) {
      return cc.Fail("VkToTensor supports 1, 3, or 4 input channels");
    }
    const int64_t out_h = (out_h_ > 0) ? out_h_ : in_h;
    const int64_t out_w = (out_w_ > 0) ? out_w_ : in_w;
    const int64_t out_c = (in_c == 4 && drop_alpha_) ? 3 : in_c;
    if (out_c > 3) {
      return cc.Fail("VkToTensor output channel count must be 1 or 3 (set drop_alpha: true for RGBA)");
    }

    // For U8 inputs whose byte count is not a multiple of 4, pad to a 4-byte multiple
    // so uint32 storage buffer reads in to_tensor.comp never step past the buffer range.
    const lmflow::vk::Image* src_img = image;
    lmflow::vk::Image padded_u8;
    if (is_u8 && (image->byte_size() % 4 != 0)) {
      const size_t raw_bytes = image->byte_size();
      const size_t padded_bytes = (raw_bytes + 3u) & ~size_t{3};
      int64_t pad_shape[1] = {static_cast<int64_t>(padded_bytes)};
      padded_u8 = lmflow::vk::Image::Allocate(image->context(), LMFLOW_DTYPE_U8, 1, pad_shape);
      VkCommandBuffer cmd = VK_NULL_HANDLE;
      auto ctx = image->context();
      {
        std::lock_guard<std::mutex> guard(ctx->submit_mutex());
        ctx->ReclaimCompletedLocked();
        ctx->AllocateCommandLocked(&cmd);
        auto cleanup = lmflow::vk::detail::MakeScopeGuard(
            [&] { ctx->FreeDispatchLocked(cmd, VK_NULL_HANDLE, VK_NULL_HANDLE); });
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        lmflow::vk::Check(vkBeginCommandBuffer(cmd, &begin), "vkBeginCommandBuffer");
        VkBufferCopy region{};
        region.size = static_cast<VkDeviceSize>(raw_bytes);
        vkCmdCopyBuffer(cmd, image->buffer(), padded_u8.buffer(), 1, &region);
        lmflow::vk::Check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
        const uint64_t sig =
            ctx->SubmitLocked(cmd, image->ready(), VK_PIPELINE_STAGE_TRANSFER_BIT);
        padded_u8.SetReady(sig);
        padded_u8.RetainDispatch(cmd, VK_NULL_HANDLE, VK_NULL_HANDLE);
        cleanup.Release();
      }
      src_img = &padded_u8;
    }

    ToTensorParams params{};
    params.in_h = static_cast<uint32_t>(in_h);
    params.in_w = static_cast<uint32_t>(in_w);
    params.in_c = static_cast<uint32_t>(in_c);
    params.out_h = static_cast<uint32_t>(out_h);
    params.out_w = static_cast<uint32_t>(out_w);
    params.out_c = static_cast<uint32_t>(out_c);
    params.is_u8 = is_u8 ? 1u : 0u;
    params.swap_rb = swap_rb_ ? 1u : 0u;
    params.layout_nchw = layout_nchw_ ? 1u : 0u;
    params.scale_y = static_cast<float>(in_h) / static_cast<float>(out_h);
    params.scale_x = static_cast<float>(in_w) / static_cast<float>(out_w);
    params.value_scale = has_scale_ ? scale_ : (is_u8 ? (1.0f / 255.0f) : 1.0f);
    params.mean0 = mean_[0];
    params.mean1 = mean_[1];
    params.mean2 = mean_[2];
    params.inv_std0 = inv_std_[0];
    params.inv_std1 = inv_std_[1];
    params.inv_std2 = inv_std_[2];

    int64_t out_shape[4] = {0, 0, 0, 0};
    int out_ndim = 0;
    if (layout_nchw_) {
      if (add_batch_) {
        out_ndim = 4;
        out_shape[0] = 1;
        out_shape[1] = out_c;
        out_shape[2] = out_h;
        out_shape[3] = out_w;
      } else {
        out_ndim = 3;
        out_shape[0] = out_c;
        out_shape[1] = out_h;
        out_shape[2] = out_w;
      }
    } else {
      if (add_batch_) {
        out_ndim = 4;
        out_shape[0] = 1;
        out_shape[1] = out_h;
        out_shape[2] = out_w;
        out_shape[3] = out_c;
      } else {
        out_ndim = 3;
        out_shape[0] = out_h;
        out_shape[1] = out_w;
        out_shape[2] = out_c;
      }
    }

    lmflow::vk::DispatchSpec spec;
    spec.dtype = LMFLOW_DTYPE_F32;
    spec.ndim = out_ndim;
    spec.shape = out_shape;
    spec.work_dim = 2;
    spec.global[0] = static_cast<uint32_t>(out_w);
    spec.global[1] = static_cast<uint32_t>(out_h);
    spec.local_size[0] = kLocalSize;
    spec.local_size[1] = kLocalSize;
    spec.exportable = exportable_;

    lmflow::vk::Image output = lmflow::vk::Enqueue(
        *src_img, spec, kToTensorSpv, sizeof(kToTensorSpv) / sizeof(kToTensorSpv[0]),
        "main", &params, sizeof(params));
    cc.Emit(0, lmflow::Packet::Make<lmflow::vk::Image>(std::move(output)));
    return lmflow::Status::Ok();
  }

 private:
  int64_t out_h_ = 0;
  int64_t out_w_ = 0;
  bool has_scale_ = false;
  float scale_ = 1.0f;
  bool swap_rb_ = false;
  bool add_batch_ = false;
  bool exportable_ = false;
  bool drop_alpha_ = true;
  bool layout_nchw_ = true;
  float mean_[3] = {0.0f, 0.0f, 0.0f};
  float inv_std_[3] = {1.0f, 1.0f, 1.0f};
};

}  // namespace

LMFLOW_REGISTER_KERNEL_AS(VkToTensorKernel, "VkToTensor")
