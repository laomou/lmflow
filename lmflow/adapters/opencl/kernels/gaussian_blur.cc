// gaussian_blur.cc —— OpenCL 可分离二维高斯模糊算子(注册名 "OclGaussianBlur")。
//
// 实现为水平 + 垂直两趟可分离卷积(O(2K) 代替 O(K^2)),中间缓冲保持 GPU 驻留并走 Context
// 缓冲池复用,零主机回传;边界采用边缘复制(clamp-to-edge,与 OpenCV BORDER_REPLICATE 一致)。
//
// 选项:
//   - kernel_size: 可选整数(默认 3),必须为 [3, 31] 内的奇数。
//   - sigma:       可选浮点数(默认 0.0,表示按 OpenCV 公式 0.3*((ksize-1)*0.5-1)+0.8 自动计算);
//                  显式指定时必须为有限非负数。
//
// 输入/输出:ocl::Image(LMFLOW_DTYPE_F32,2D [H, W] 或 3D [H, W, C])。
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

#include <lmflow/opencl.hpp>

namespace {

constexpr int kMaxRadius = 15;  // kernel_size <= 31

const char* kGaussianBlurSource = R"CLC(
__kernel void gaussian_blur_h_f32(__global const float* src, __global float* dst,
                                  const int height, const int width, const int channels,
                                  const int radius, const float16 weights) {
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if (x >= width || y >= height) return;

  const float w[16] = {
      weights.s0, weights.s1, weights.s2, weights.s3,
      weights.s4, weights.s5, weights.s6, weights.s7,
      weights.s8, weights.s9, weights.sa, weights.sb,
      weights.sc, weights.sd, weights.se, weights.sf
  };

  const long row_base = (long)y * width;
  for (int c = 0; c < channels; ++c) {
    float acc = w[0] * src[(row_base + x) * channels + c];
    for (int d = 1; d <= radius; ++d) {
      const int xl = max(x - d, 0);
      const int xr = min(x + d, width - 1);
      acc += w[d] * (src[(row_base + xl) * channels + c] +
                     src[(row_base + xr) * channels + c]);
    }
    dst[(row_base + x) * channels + c] = acc;
  }
}

__kernel void gaussian_blur_v_f32(__global const float* src, __global float* dst,
                                  const int height, const int width, const int channels,
                                  const int radius, const float16 weights) {
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if (x >= width || y >= height) return;

  const float w[16] = {
      weights.s0, weights.s1, weights.s2, weights.s3,
      weights.s4, weights.s5, weights.s6, weights.s7,
      weights.s8, weights.s9, weights.sa, weights.sb,
      weights.sc, weights.sd, weights.se, weights.sf
  };

  for (int c = 0; c < channels; ++c) {
    float acc = w[0] * src[((long)y * width + x) * channels + c];
    for (int d = 1; d <= radius; ++d) {
      const int yt = max(y - d, 0);
      const int yb = min(y + d, height - 1);
      acc += w[d] * (src[((long)yt * width + x) * channels + c] +
                     src[((long)yb * width + x) * channels + c]);
    }
    dst[((long)y * width + x) * channels + c] = acc;
  }
}
)CLC";

class OclGaussianBlurKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSet<lmflow::ocl::Image>(0);
    c.OutputSet<lmflow::ocl::Image>(0);
  }

  lmflow::Status Initialize(lmflow::Context& cc) override {
    int64_t kernel_size = 3;
    if (cc.HasOption("kernel_size")) {
      if (cc.RequireOption("kernel_size", &kernel_size) != LMFLOW_OK) {
        return cc.Fail("OclGaussianBlur option kernel_size must be an integer");
      }
    }
    if (kernel_size < 3 || kernel_size > 2 * kMaxRadius + 1 || (kernel_size % 2) == 0) {
      return cc.Fail("OclGaussianBlur kernel_size must be an odd integer within [3, 31]");
    }

    double sigma = 0.0;
    if (cc.HasOption("sigma")) {
      if (cc.RequireOption("sigma", &sigma) != LMFLOW_OK) {
        return cc.Fail("OclGaussianBlur option sigma must be a number");
      }
    }
    if (!std::isfinite(sigma) || sigma < 0.0) {
      return cc.Fail("OclGaussianBlur sigma must be finite and >= 0");
    }
    if (sigma == 0.0) {
      sigma = 0.3 * ((static_cast<double>(kernel_size) - 1.0) * 0.5 - 1.0) + 0.8;
    }

    radius_ = static_cast<int32_t>(kernel_size / 2);
    double raw[kMaxRadius + 1] = {};
    const double inv_two_sigma_sq = 1.0 / (2.0 * sigma * sigma);
    raw[0] = 1.0;
    double sum = 1.0;
    for (int d = 1; d <= radius_; ++d) {
      raw[d] = std::exp(-static_cast<double>(d * d) * inv_two_sigma_sq);
      sum += 2.0 * raw[d];
    }
    if (!std::isfinite(sum) || sum <= 0.0) {
      return cc.Fail("OclGaussianBlur computed non-finite Gaussian weights");
    }
    weights_ = cl_float16{};
    for (int i = 0; i < 16; ++i) {
      weights_.s[i] = (i <= radius_) ? static_cast<cl_float>(raw[i] / sum) : 0.0f;
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    lmflow::Packet input = cc.TakeInput(0);
    const lmflow::ocl::Image* image = input.TryGet<lmflow::ocl::Image>();
    if (!image || !image->valid()) {
      return cc.Fail("OclGaussianBlur expects a valid ocl::Image input");
    }
    if (image->dtype() != LMFLOW_DTYPE_F32) {
      return cc.Fail("OclGaussianBlur supports LMFLOW_DTYPE_F32 only");
    }
    const int ndim = image->ndim();
    if (ndim != 2 && ndim != 3) {
      return cc.Fail("OclGaussianBlur expects a 2D [H,W] or 3D [H,W,C] image");
    }

    const int64_t h64 = image->shape(0);
    const int64_t w64 = image->shape(1);
    const int64_t c64 = (ndim == 3) ? image->shape(2) : 1;
    constexpr int64_t kMaxDim = std::numeric_limits<int32_t>::max();
    if (h64 <= 0 || w64 <= 0 || c64 <= 0 || h64 > kMaxDim || w64 > kMaxDim || c64 > kMaxDim) {
      return cc.Fail("OclGaussianBlur input dimensions must be within [1, INT32_MAX]");
    }

    const int32_t height = static_cast<int32_t>(h64);
    const int32_t width = static_cast<int32_t>(w64);
    const int32_t channels = static_cast<int32_t>(c64);
    const int32_t radius = radius_;
    const cl_float16 weights = weights_;

    lmflow::ocl::DispatchSpec spec;
    spec.work_dim = 2;
    spec.global[0] = static_cast<size_t>(width);
    spec.global[1] = static_cast<size_t>(height);

    auto bind_args = [&](cl_kernel kernel) {
      lmflow::ocl::Check(clSetKernelArg(kernel, 2, sizeof height, &height), "arg height");
      lmflow::ocl::Check(clSetKernelArg(kernel, 3, sizeof width, &width), "arg width");
      lmflow::ocl::Check(clSetKernelArg(kernel, 4, sizeof channels, &channels), "arg channels");
      lmflow::ocl::Check(clSetKernelArg(kernel, 5, sizeof radius, &radius), "arg radius");
      lmflow::ocl::Check(clSetKernelArg(kernel, 6, sizeof weights, &weights), "arg weights");
    };

    lmflow::ocl::Image horiz =
        lmflow::ocl::Enqueue(*image, spec, kGaussianBlurSource, "gaussian_blur_h_f32", bind_args);
    lmflow::ocl::Image output =
        lmflow::ocl::Enqueue(horiz, spec, kGaussianBlurSource, "gaussian_blur_v_f32", bind_args);

    cc.Emit(0, lmflow::Packet::Make<lmflow::ocl::Image>(std::move(output)));
    return lmflow::Status::Ok();
  }

 private:
  int32_t radius_ = 1;
  cl_float16 weights_{};
};

}  // namespace

LMFLOW_REGISTER_KERNEL_AS(OclGaussianBlurKernel, "OclGaussianBlur")
