// color_convert.cc —— OpenCL 色彩空间与通道顺序转换算子(注册名 "OclColorConvert")。
//
// 支持 GPU 驻留的 ocl::Image -> ocl::Image 转换,避免在图像流水线中回落主机:
//   - "rgb_to_gray" / "bgr_to_gray": [H, W, 3] -> [H, W] (或 keep_dim=true 时 [H, W, 1]),
//     采用 ITU-R BT.601 亮度权重 Y = 0.299*R + 0.587*G + 0.114*B (支持 F32 与 U8)。
//   - "gray_to_rgb": [H, W] 或 [H, W, 1] -> [H, W, 3] (支持 F32 与 U8)。
//   - "rgb_to_bgr" / "bgr_to_rgb": [H, W, 3] -> [H, W, 3] (支持 F32 与 U8)。
//   - "rgb_to_yuv" / "yuv_to_rgb": [H, W, 3] -> [H, W, 3],线性 BT.601 矩阵(仅 F32):
//       Y = 0.299*R + 0.587*G + 0.114*B
//       U = 0.49211104*(B - Y), V = 0.87728322*(R - Y)
//       R = Y + 1.1398374*V, G = Y - 0.3946517*U - 0.5805986*V, B = Y + 2.0321101*U
//     该线性矩阵与输入量程无关([0, 1] 与 [0, 255] 均精确可逆),因 U/V 为有符号分量故拒绝 U8。
#include <cstdint>
#include <limits>
#include <string>

#include <lmflow/opencl.hpp>

namespace {

const char* kColorConvertSource = R"CLC(
__kernel void rgb_to_gray_f32(__global const float* src, __global float* dst,
                              const int height, const int width, const int is_bgr) {
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if (x >= width || y >= height) return;
  const long idx = (long)y * width + x;
  const long base = idx * 3;
  const float c0 = src[base + 0];
  const float c1 = src[base + 1];
  const float c2 = src[base + 2];
  const float r = is_bgr ? c2 : c0;
  const float b = is_bgr ? c0 : c2;
  dst[idx] = 0.299f * r + 0.587f * c1 + 0.114f * b;
}

__kernel void rgb_to_gray_u8(__global const uchar* src, __global uchar* dst,
                             const int height, const int width, const int is_bgr) {
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if (x >= width || y >= height) return;
  const long idx = (long)y * width + x;
  const long base = idx * 3;
  const float c0 = (float)src[base + 0];
  const float c1 = (float)src[base + 1];
  const float c2 = (float)src[base + 2];
  const float r = is_bgr ? c2 : c0;
  const float b = is_bgr ? c0 : c2;
  const float luma = 0.299f * r + 0.587f * c1 + 0.114f * b;
  const float rounded = floor(luma + 0.5f);
  dst[idx] = (uchar)clamp(rounded, 0.0f, 255.0f);
}

__kernel void gray_to_rgb_f32(__global const float* src, __global float* dst,
                              const int height, const int width) {
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if (x >= width || y >= height) return;
  const long idx = (long)y * width + x;
  const float v = src[idx];
  const long base = idx * 3;
  dst[base + 0] = v;
  dst[base + 1] = v;
  dst[base + 2] = v;
}

__kernel void gray_to_rgb_u8(__global const uchar* src, __global uchar* dst,
                             const int height, const int width) {
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if (x >= width || y >= height) return;
  const long idx = (long)y * width + x;
  const uchar v = src[idx];
  const long base = idx * 3;
  dst[base + 0] = v;
  dst[base + 1] = v;
  dst[base + 2] = v;
}

__kernel void swap_rb_f32(__global const float* src, __global float* dst,
                          const int height, const int width) {
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if (x >= width || y >= height) return;
  const long base = ((long)y * width + x) * 3;
  dst[base + 0] = src[base + 2];
  dst[base + 1] = src[base + 1];
  dst[base + 2] = src[base + 0];
}

__kernel void swap_rb_u8(__global const uchar* src, __global uchar* dst,
                         const int height, const int width) {
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if (x >= width || y >= height) return;
  const long base = ((long)y * width + x) * 3;
  dst[base + 0] = src[base + 2];
  dst[base + 1] = src[base + 1];
  dst[base + 2] = src[base + 0];
}

__kernel void rgb_to_yuv_f32(__global const float* src, __global float* dst,
                             const int height, const int width) {
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if (x >= width || y >= height) return;
  const long base = ((long)y * width + x) * 3;
  const float r = src[base + 0];
  const float g = src[base + 1];
  const float b = src[base + 2];
  const float luma = 0.299f * r + 0.587f * g + 0.114f * b;
  const float u = 0.49211104f * (b - luma);
  const float v = 0.87728322f * (r - luma);
  dst[base + 0] = luma;
  dst[base + 1] = u;
  dst[base + 2] = v;
}

__kernel void yuv_to_rgb_f32(__global const float* src, __global float* dst,
                             const int height, const int width) {
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if (x >= width || y >= height) return;
  const long base = ((long)y * width + x) * 3;
  const float luma = src[base + 0];
  const float u = src[base + 1];
  const float v = src[base + 2];
  dst[base + 0] = luma + 1.1398374f * v;
  dst[base + 1] = luma - 0.3946517f * u - 0.5805986f * v;
  dst[base + 2] = luma + 2.0321101f * u;
}
)CLC";

enum class ConvertMode {
  kRgbToGray,
  kBgrToGray,
  kGrayToRgb,
  kSwapRb,
  kRgbToYuv,
  kYuvToRgb,
};

class OclColorConvertKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSet<lmflow::ocl::Image>(0);
    c.OutputSet<lmflow::ocl::Image>(0);
  }

  lmflow::Status Initialize(lmflow::Context& cc) override {
    mode_ = ConvertMode::kRgbToGray;
    keep_dim_ = false;

    const char* mode_str = nullptr;
    if (cc.RequireOption("mode", &mode_str) != LMFLOW_OK || mode_str == nullptr) {
      return cc.Fail(
          "OclColorConvert requires string option mode "
          "(rgb_to_gray, bgr_to_gray, gray_to_rgb, rgb_to_bgr, bgr_to_rgb, rgb_to_yuv, yuv_to_rgb)");
    }
    const std::string mode(mode_str);
    if (mode == "rgb_to_gray") {
      mode_ = ConvertMode::kRgbToGray;
    } else if (mode == "bgr_to_gray") {
      mode_ = ConvertMode::kBgrToGray;
    } else if (mode == "gray_to_rgb") {
      mode_ = ConvertMode::kGrayToRgb;
    } else if (mode == "rgb_to_bgr" || mode == "bgr_to_rgb") {
      mode_ = ConvertMode::kSwapRb;
    } else if (mode == "rgb_to_yuv") {
      mode_ = ConvertMode::kRgbToYuv;
    } else if (mode == "yuv_to_rgb") {
      mode_ = ConvertMode::kYuvToRgb;
    } else {
      const std::string msg = "OclColorConvert unknown mode: " + mode;
      return cc.Fail(msg.c_str());
    }

    if (cc.HasOption("keep_dim")) {
      if (cc.RequireOption("keep_dim", &keep_dim_) != LMFLOW_OK) {
        return cc.Fail("OclColorConvert option keep_dim must be a boolean");
      }
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    lmflow::Packet input = cc.TakeInput(0);
    const lmflow::ocl::Image* image = input.TryGet<lmflow::ocl::Image>();
    if (!image || !image->valid()) {
      return cc.Fail("OclColorConvert expects a valid ocl::Image input");
    }

    const int32_t dtype = image->dtype();
    const bool is_yuv_mode =
        mode_ == ConvertMode::kRgbToYuv || mode_ == ConvertMode::kYuvToRgb;
    if (is_yuv_mode) {
      if (dtype != LMFLOW_DTYPE_F32) {
        return cc.Fail("OclColorConvert rgb_to_yuv / yuv_to_rgb supports LMFLOW_DTYPE_F32 only");
      }
    } else if (dtype != LMFLOW_DTYPE_F32 && dtype != LMFLOW_DTYPE_U8) {
      return cc.Fail("OclColorConvert supports LMFLOW_DTYPE_F32 and LMFLOW_DTYPE_U8 only");
    }

    const int ndim = image->ndim();
    constexpr int64_t kMaxDim = std::numeric_limits<int32_t>::max();
    if (ndim < 2 || ndim > 3) {
      return cc.Fail("OclColorConvert expects a 2D [H,W] or 3D [H,W,C] image");
    }
    const int64_t h64 = image->shape(0);
    const int64_t w64 = image->shape(1);
    if (h64 <= 0 || w64 <= 0 || h64 > kMaxDim || w64 > kMaxDim) {
      return cc.Fail("OclColorConvert height and width must be within [1, INT32_MAX]");
    }
    const int32_t height = static_cast<int32_t>(h64);
    const int32_t width = static_cast<int32_t>(w64);

    int64_t out_shape[3] = {h64, w64, 1};
    lmflow::ocl::DispatchSpec spec;
    spec.work_dim = 2;
    spec.global[0] = static_cast<size_t>(width);
    spec.global[1] = static_cast<size_t>(height);

    const char* entry = nullptr;
    bool pass_is_bgr = false;
    int32_t is_bgr = 0;

    switch (mode_) {
      case ConvertMode::kRgbToGray:
      case ConvertMode::kBgrToGray:
        if (ndim != 3 || image->shape(2) != 3) {
          return cc.Fail("OclColorConvert rgb_to_gray / bgr_to_gray expects [H, W, 3] input");
        }
        spec.ndim = keep_dim_ ? 3 : 2;
        out_shape[2] = 1;
        spec.shape = out_shape;
        entry = (dtype == LMFLOW_DTYPE_F32) ? "rgb_to_gray_f32" : "rgb_to_gray_u8";
        pass_is_bgr = true;
        is_bgr = (mode_ == ConvertMode::kBgrToGray) ? 1 : 0;
        break;

      case ConvertMode::kGrayToRgb:
        if (!(ndim == 2 || (ndim == 3 && image->shape(2) == 1))) {
          return cc.Fail("OclColorConvert gray_to_rgb expects [H, W] or [H, W, 1] input");
        }
        spec.ndim = 3;
        out_shape[2] = 3;
        spec.shape = out_shape;
        entry = (dtype == LMFLOW_DTYPE_F32) ? "gray_to_rgb_f32" : "gray_to_rgb_u8";
        break;

      case ConvertMode::kSwapRb:
        if (ndim != 3 || image->shape(2) != 3) {
          return cc.Fail("OclColorConvert rgb_to_bgr / bgr_to_rgb expects [H, W, 3] input");
        }
        spec.ndim = 3;
        out_shape[2] = 3;
        spec.shape = out_shape;
        entry = (dtype == LMFLOW_DTYPE_F32) ? "swap_rb_f32" : "swap_rb_u8";
        break;

      case ConvertMode::kRgbToYuv:
      case ConvertMode::kYuvToRgb:
        if (ndim != 3 || image->shape(2) != 3) {
          return cc.Fail("OclColorConvert rgb_to_yuv / yuv_to_rgb expects [H, W, 3] input");
        }
        spec.ndim = 3;
        out_shape[2] = 3;
        spec.shape = out_shape;
        entry = (mode_ == ConvertMode::kRgbToYuv) ? "rgb_to_yuv_f32" : "yuv_to_rgb_f32";
        break;
    }

    lmflow::ocl::Image output = lmflow::ocl::Enqueue(
        *image, spec, kColorConvertSource, entry, [&](cl_kernel kernel) {
          lmflow::ocl::Check(clSetKernelArg(kernel, 2, sizeof height, &height), "arg height");
          lmflow::ocl::Check(clSetKernelArg(kernel, 3, sizeof width, &width), "arg width");
          if (pass_is_bgr) {
            lmflow::ocl::Check(clSetKernelArg(kernel, 4, sizeof is_bgr, &is_bgr), "arg is_bgr");
          }
        });

    cc.Emit(0, lmflow::Packet::Make<lmflow::ocl::Image>(std::move(output)));
    return lmflow::Status::Ok();
  }

 private:
  ConvertMode mode_ = ConvertMode::kRgbToGray;
  bool keep_dim_ = false;
};

}  // namespace

LMFLOW_REGISTER_KERNEL_AS(OclColorConvertKernel, "OclColorConvert")
