// kernels_test.cc —— OclColorConvert / OclGaussianBlur / OclToTensor 的
// KernelRunner CPU 参考逐点对照、契约/参数校验、无设备错误报告与多算子 GPU 驻留链测试。
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <lmflow/flow.hpp>
#include <lmflow/opencl.hpp>

namespace {

int g_failures = 0;

void Check(bool ok, const char* what) {
  std::printf("  %s %s\n", ok ? "ok  :" : "FAIL:", what);
  if (!ok) ++g_failures;
}

class BufferProducerKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
    c.OutputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
  }
  lmflow::Status Process(lmflow::Context& cc) override {
    cc.Emit(0, cc.TakeInput(0));
    return lmflow::Status::Ok();
  }
};

LMFLOW_REGISTER_KERNEL_AS(BufferProducerKernel, "OclTestCpuBufferPass")

lmflow::Packet MakeF32BufferPacket(const std::vector<float>& data,
                                   const std::vector<int64_t>& shape,
                                   int64_t ts = 0) {
  LMFlowBuffer buf{};
  buf.data = const_cast<float*>(data.data());
  buf.ndim = static_cast<int32_t>(shape.size());
  buf.dtype = LMFLOW_DTYPE_F32;
  int64_t stride = sizeof(float);
  for (int i = buf.ndim - 1; i >= 0; --i) {
    buf.shape[i] = shape[static_cast<size_t>(i)];
    buf.strides[i] = stride;
    stride *= buf.shape[i];
  }
  return lmflow::Packet::Adopt(lmflow_packet_from_buffer(&buf, ts));
}

lmflow::Packet MakeU8BufferPacket(const std::vector<uint8_t>& data,
                                  const std::vector<int64_t>& shape,
                                  int64_t ts = 0) {
  LMFlowBuffer buf{};
  buf.data = const_cast<uint8_t*>(data.data());
  buf.ndim = static_cast<int32_t>(shape.size());
  buf.dtype = LMFLOW_DTYPE_U8;
  int64_t stride = sizeof(uint8_t);
  for (int i = buf.ndim - 1; i >= 0; --i) {
    buf.shape[i] = shape[static_cast<size_t>(i)];
    buf.strides[i] = stride;
    stride *= buf.shape[i];
  }
  return lmflow::Packet::Adopt(lmflow_packet_from_buffer(&buf, ts));
}

lmflow::Packet MakeI32BufferPacket(const std::vector<int32_t>& data,
                                   const std::vector<int64_t>& shape,
                                   int64_t ts = 0) {
  LMFlowBuffer buf{};
  buf.data = const_cast<int32_t*>(data.data());
  buf.ndim = static_cast<int32_t>(shape.size());
  buf.dtype = LMFLOW_DTYPE_I32;
  int64_t stride = sizeof(int32_t);
  for (int i = buf.ndim - 1; i >= 0; --i) {
    buf.shape[i] = shape[static_cast<size_t>(i)];
    buf.strides[i] = stride;
    stride *= buf.shape[i];
  }
  return lmflow::Packet::Adopt(lmflow_packet_from_buffer(&buf, ts));
}

std::vector<float> MakeF32Texture(size_t count) {
  std::vector<float> v(count);
  for (size_t i = 0; i < count; ++i) {
    v[i] = static_cast<float>(((i * 37 + 13) % 251)) / 255.0f;
  }
  return v;
}

std::vector<uint8_t> MakeU8Texture(size_t count) {
  std::vector<uint8_t> v(count);
  for (size_t i = 0; i < count; ++i) {
    v[i] = static_cast<uint8_t>((i * 53 + 19) % 256);
  }
  return v;
}

bool ShapeMatches(const LMFlowBuffer& view, int32_t dtype,
                  const std::vector<int64_t>& expected_shape) {
  if (view.dtype != dtype || view.ndim != static_cast<int32_t>(expected_shape.size())) {
    return false;
  }
  for (size_t i = 0; i < expected_shape.size(); ++i) {
    if (view.shape[i] != expected_shape[i]) return false;
  }
  return true;
}

void CompareF32(const char* label, const LMFlowBuffer& view,
                const std::vector<int64_t>& expected_shape,
                const std::vector<float>& want, double tol) {
  const bool shape_ok = ShapeMatches(view, LMFLOW_DTYPE_F32, expected_shape);
  double worst = 0.0;
  size_t worst_idx = 0;
  if (shape_ok) {
    const float* got = static_cast<const float*>(view.data);
    for (size_t i = 0; i < want.size(); ++i) {
      const double diff = std::fabs(static_cast<double>(got[i]) - want[i]);
      if (diff > worst) {
        worst = diff;
        worst_idx = i;
      }
    }
  }
  const bool ok = shape_ok && worst <= tol;
  std::printf("  %s %s (max diff %.3g%s)\n", ok ? "ok  :" : "FAIL:", label, worst,
              shape_ok ? "" : ", shape/dtype mismatch");
  if (!ok) {
    if (shape_ok) {
      const float* got = static_cast<const float*>(view.data);
      std::printf("        worst idx=%zu got=%f want=%f\n", worst_idx, got[worst_idx],
                  want[worst_idx]);
    }
    ++g_failures;
  }
}

void CompareU8(const char* label, const LMFlowBuffer& view,
               const std::vector<int64_t>& expected_shape,
               const std::vector<uint8_t>& want, int max_diff_allowed) {
  const bool shape_ok = ShapeMatches(view, LMFLOW_DTYPE_U8, expected_shape);
  int worst = 0;
  size_t worst_idx = 0;
  if (shape_ok) {
    const uint8_t* got = static_cast<const uint8_t*>(view.data);
    for (size_t i = 0; i < want.size(); ++i) {
      const int diff = std::abs(static_cast<int>(got[i]) - static_cast<int>(want[i]));
      if (diff > worst) {
        worst = diff;
        worst_idx = i;
      }
    }
  }
  const bool ok = shape_ok && worst <= max_diff_allowed;
  std::printf("  %s %s (max u8 diff %d%s)\n", ok ? "ok  :" : "FAIL:", label, worst,
              shape_ok ? "" : ", shape/dtype mismatch");
  if (!ok) {
    if (shape_ok) {
      const uint8_t* got = static_cast<const uint8_t*>(view.data);
      std::printf("        worst idx=%zu got=%u want=%u\n", worst_idx,
                  static_cast<unsigned>(got[worst_idx]),
                  static_cast<unsigned>(want[worst_idx]));
    }
    ++g_failures;
  }
}

// Run one GPU kernel via KernelRunner, surrounded by KernelRunner("OclUpload") and
// KernelRunner("OclDownload") so every kernel is exercised directly through KernelRunner.
lmflow::Packet RunViaKernelRunner(const char* kernel_name, const char* options_json,
                                  lmflow::Packet host_input) {
  lmflow::KernelRunner upload("OclUpload");
  if (!upload.initialize().ok() || !upload.begin_run().ok() ||
      !upload.add_input(0, std::move(host_input)).ok() || !upload.process(0).ok()) {
    throw std::runtime_error(std::string("OclUpload runner failed: ") + lmflow_last_error());
  }
  std::optional<lmflow::Packet> gpu_in = upload.try_next(0);
  if (!gpu_in || !gpu_in->Is<lmflow::ocl::Image>()) {
    throw std::runtime_error("OclUpload did not emit an ocl::Image packet");
  }
  (void)upload.end_run();
  (void)upload.shutdown();

  lmflow::KernelRunner op(kernel_name);
  if (options_json && *options_json) {
    if (!op.set_options_json(options_json).ok()) {
      throw std::runtime_error(std::string(kernel_name) + " set_options_json failed: " +
                               lmflow_last_error());
    }
  }
  if (!op.initialize().ok() || !op.begin_run().ok() ||
      !op.add_input(0, std::move(*gpu_in)).ok() || !op.process(0).ok()) {
    throw std::runtime_error(std::string(kernel_name) + " runner failed: " + lmflow_last_error());
  }
  std::optional<lmflow::Packet> gpu_out = op.try_next(0);
  if (!gpu_out || !gpu_out->Is<lmflow::ocl::Image>()) {
    throw std::runtime_error(std::string(kernel_name) + " did not emit an ocl::Image packet");
  }
  (void)op.end_run();
  (void)op.shutdown();

  lmflow::KernelRunner download("OclDownload");
  if (!download.initialize().ok() || !download.begin_run().ok() ||
      !download.add_input(0, std::move(*gpu_out)).ok() || !download.process(0).ok()) {
    throw std::runtime_error(std::string("OclDownload runner failed: ") + lmflow_last_error());
  }
  std::optional<lmflow::Packet> host_out = download.try_next(0);
  if (!host_out) {
    throw std::runtime_error("OclDownload did not emit a buffer packet");
  }
  (void)download.end_run();
  (void)download.shutdown();
  return std::move(*host_out);
}

bool ExpectInitRejected(const char* kernel_name, const char* options_json) {
  lmflow::KernelRunner runner(kernel_name);
  if (options_json && *options_json) {
    if (!runner.set_options_json(options_json).ok()) return true;
  }
  const bool ok = runner.initialize().ok();
  (void)runner.shutdown();
  return !ok;
}

bool ExpectProcessRejected(const char* kernel_name, const char* options_json,
                           lmflow::Packet host_input) {
  lmflow::KernelRunner upload("OclUpload");
  if (!upload.initialize().ok() || !upload.begin_run().ok() ||
      !upload.add_input(0, std::move(host_input)).ok() || !upload.process(0).ok()) {
    return false;
  }
  std::optional<lmflow::Packet> gpu_in = upload.try_next(0);
  (void)upload.end_run();
  (void)upload.shutdown();
  if (!gpu_in) return false;

  lmflow::KernelRunner op(kernel_name);
  if (options_json && *options_json) {
    if (!op.set_options_json(options_json).ok()) return false;
  }
  if (!op.initialize().ok() || !op.begin_run().ok()) return false;
  if (!op.add_input(0, std::move(*gpu_in)).ok()) return false;
  const bool failed = !op.process(0).ok();
  (void)op.end_run();
  (void)op.shutdown();
  return failed;
}

// ── CPU Reference Implementations ────────────────────────────────────────────

std::vector<float> RefResizeF32(const std::vector<float>& src, int in_h, int in_w, int channels,
                                int out_h, int out_w) {
  std::vector<float> dst(static_cast<size_t>(out_h) * out_w * channels);
  const float scale_y = static_cast<float>(in_h) / static_cast<float>(out_h);
  const float scale_x = static_cast<float>(in_w) / static_cast<float>(out_w);
  for (int y = 0; y < out_h; ++y) {
    for (int x = 0; x < out_w; ++x) {
      float sy = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
      float sx = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
      sy = sy < 0.0f ? 0.0f : sy;
      sx = sx < 0.0f ? 0.0f : sx;
      int y0 = std::min(static_cast<int>(sy), in_h - 1);
      int x0 = std::min(static_cast<int>(sx), in_w - 1);
      const int y1 = std::min(y0 + 1, in_h - 1);
      const int x1 = std::min(x0 + 1, in_w - 1);
      const float wy = sy - static_cast<float>(y0);
      const float wx = sx - static_cast<float>(x0);
      for (int c = 0; c < channels; ++c) {
        const float v00 = src[(static_cast<size_t>(y0) * in_w + x0) * channels + c];
        const float v01 = src[(static_cast<size_t>(y0) * in_w + x1) * channels + c];
        const float v10 = src[(static_cast<size_t>(y1) * in_w + x0) * channels + c];
        const float v11 = src[(static_cast<size_t>(y1) * in_w + x1) * channels + c];
        const float top = v00 + (v01 - v00) * wx;
        const float bottom = v10 + (v11 - v10) * wx;
        dst[(static_cast<size_t>(y) * out_w + x) * channels + c] = top + (bottom - top) * wy;
      }
    }
  }
  return dst;
}

std::vector<float> RefRgbToGrayF32(const std::vector<float>& src, int h, int w, bool is_bgr) {
  std::vector<float> dst(static_cast<size_t>(h) * w);
  for (size_t i = 0; i < dst.size(); ++i) {
    const float r = src[i * 3 + (is_bgr ? 2 : 0)];
    const float g = src[i * 3 + 1];
    const float b = src[i * 3 + (is_bgr ? 0 : 2)];
    dst[i] = 0.299f * r + 0.587f * g + 0.114f * b;
  }
  return dst;
}

std::vector<uint8_t> RefRgbToGrayU8(const std::vector<uint8_t>& src, int h, int w, bool is_bgr) {
  std::vector<uint8_t> dst(static_cast<size_t>(h) * w);
  for (size_t i = 0; i < dst.size(); ++i) {
    const float r = static_cast<float>(src[i * 3 + (is_bgr ? 2 : 0)]);
    const float g = static_cast<float>(src[i * 3 + 1]);
    const float b = static_cast<float>(src[i * 3 + (is_bgr ? 0 : 2)]);
    const float rounded = std::floor(0.299f * r + 0.587f * g + 0.114f * b + 0.5f);
    dst[i] = static_cast<uint8_t>(std::clamp(rounded, 0.0f, 255.0f));
  }
  return dst;
}

std::vector<float> RefRgbToYuvF32(const std::vector<float>& src, int h, int w) {
  std::vector<float> dst(static_cast<size_t>(h) * w * 3);
  for (size_t i = 0; i < static_cast<size_t>(h) * w; ++i) {
    const float r = src[i * 3 + 0];
    const float g = src[i * 3 + 1];
    const float b = src[i * 3 + 2];
    const float y = 0.299f * r + 0.587f * g + 0.114f * b;
    dst[i * 3 + 0] = y;
    dst[i * 3 + 1] = 0.49211104f * (b - y);
    dst[i * 3 + 2] = 0.87728322f * (r - y);
  }
  return dst;
}

std::vector<float> RefYuvToRgbF32(const std::vector<float>& src, int h, int w) {
  std::vector<float> dst(static_cast<size_t>(h) * w * 3);
  for (size_t i = 0; i < static_cast<size_t>(h) * w; ++i) {
    const float y = src[i * 3 + 0];
    const float u = src[i * 3 + 1];
    const float v = src[i * 3 + 2];
    dst[i * 3 + 0] = y + 1.1398374f * v;
    dst[i * 3 + 1] = y - 0.3946517f * u - 0.5805986f * v;
    dst[i * 3 + 2] = y + 2.0321101f * u;
  }
  return dst;
}

std::vector<float> RefGaussianBlurF32(const std::vector<float>& src, int h, int w, int channels,
                                      int kernel_size, double sigma) {
  const int radius = kernel_size / 2;
  if (sigma == 0.0) {
    sigma = 0.3 * ((static_cast<double>(kernel_size) - 1.0) * 0.5 - 1.0) + 0.8;
  }
  std::vector<double> weights(static_cast<size_t>(radius + 1));
  weights[0] = 1.0;
  double sum = 1.0;
  const double inv_two_sigma_sq = 1.0 / (2.0 * sigma * sigma);
  for (int d = 1; d <= radius; ++d) {
    weights[static_cast<size_t>(d)] = std::exp(-static_cast<double>(d * d) * inv_two_sigma_sq);
    sum += 2.0 * weights[static_cast<size_t>(d)];
  }
  for (double& wt : weights) wt /= sum;

  std::vector<float> horiz(src.size());
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      for (int c = 0; c < channels; ++c) {
        double acc = weights[0] * src[(static_cast<size_t>(y) * w + x) * channels + c];
        for (int d = 1; d <= radius; ++d) {
          const int xl = std::max(x - d, 0);
          const int xr = std::min(x + d, w - 1);
          acc += weights[static_cast<size_t>(d)] *
                 (src[(static_cast<size_t>(y) * w + xl) * channels + c] +
                  src[(static_cast<size_t>(y) * w + xr) * channels + c]);
        }
        horiz[(static_cast<size_t>(y) * w + x) * channels + c] = static_cast<float>(acc);
      }
    }
  }

  std::vector<float> dst(src.size());
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      for (int c = 0; c < channels; ++c) {
        double acc = weights[0] * horiz[(static_cast<size_t>(y) * w + x) * channels + c];
        for (int d = 1; d <= radius; ++d) {
          const int yt = std::max(y - d, 0);
          const int yb = std::min(y + d, h - 1);
          acc += weights[static_cast<size_t>(d)] *
                 (horiz[(static_cast<size_t>(yt) * w + x) * channels + c] +
                  horiz[(static_cast<size_t>(yb) * w + x) * channels + c]);
        }
        dst[(static_cast<size_t>(y) * w + x) * channels + c] = static_cast<float>(acc);
      }
    }
  }
  return dst;
}

template <typename T>
std::vector<float> RefToTensor(const std::vector<T>& src, int h, int w, int channels, bool planar,
                               bool swap_rb, double scale, const std::vector<double>& mean,
                               const std::vector<double>& stddev) {
  std::vector<float> dst(static_cast<size_t>(h) * w * channels);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      for (int c = 0; c < channels; ++c) {
        int src_c = c;
        if (swap_rb && c < 3) {
          src_c = (c == 0) ? 2 : ((c == 2) ? 0 : c);
        }
        const double m = mean.size() == 1 ? mean[0] : mean[static_cast<size_t>(c)];
        const double s = stddev.size() == 1 ? stddev[0] : stddev[static_cast<size_t>(c)];
        const double raw = static_cast<double>(src[(static_cast<size_t>(y) * w + x) * channels + src_c]);
        const float out_val = static_cast<float>((raw * scale - m) / s);
        const size_t idx = planar ? ((static_cast<size_t>(c) * h + y) * w + x)
                                  : ((static_cast<size_t>(y) * w + x) * channels + c);
        dst[idx] = out_val;
      }
    }
  }
  return dst;
}

void TestDeviceIndependentContractsAndOptions() {
  std::printf("契约与选项校验(无设备依赖):\n");

  // Build-time contract check: CPU Buffer output cannot connect to GPU Image kernels.
  const char* kernels[] = {"OclColorConvert", "OclGaussianBlur", "OclToTensor"};
  const char* valid_opts[] = {"mode: rgb_to_gray", "kernel_size: 3", "layout: nchw"};
  for (int i = 0; i < 3; ++i) {
    const std::string yaml =
        std::string(
            "executors:\n"
            "  - { name: gpu, type: ThreadPoolExecutor, num_threads: 1 }\n"
            "nodes:\n"
            "  - { name: cpu, kernel: OclTestCpuBufferPass, executor: gpu, "
            "input_ports: [in], output_ports: [mid] }\n"
            "  - { name: op, kernel: ") +
        kernels[i] + ", executor: gpu, input_ports: [mid], output_ports: [out], options: { " +
        valid_opts[i] + " } }\ninput_ports: [in]\noutput_ports: [out]\n";
    bool rejected = false;
    std::string reason;
    try {
      lmflow::Graph g = lmflow::Graph::from_yaml(yaml.c_str());
      rejected = !g.valid();
    } catch (const std::exception& e) {
      rejected = true;
      reason = e.what();
    }
    const std::string label = std::string("建图期拒绝 Buffer -> ") + kernels[i];
    Check(rejected && reason.find("lmflow.opencl.Image") != std::string::npos &&
              reason.find("Buffer") != std::string::npos,
          label.c_str());
  }

  // OclColorConvert option validation
  Check(ExpectInitRejected("OclColorConvert", "{}"), "OclColorConvert 拒绝缺 mode");
  Check(ExpectInitRejected("OclColorConvert", R"({"mode": "hsv"})"),
        "OclColorConvert 拒绝未知 mode");
  Check(ExpectInitRejected("OclColorConvert", R"({"mode": 42})"),
        "OclColorConvert 拒绝非字符串 mode");
  Check(ExpectInitRejected("OclColorConvert", R"({"mode": "rgb_to_gray", "keep_dim": "yes"})"),
        "OclColorConvert 拒绝非布尔 keep_dim");

  // OclGaussianBlur option validation
  Check(ExpectInitRejected("OclGaussianBlur", R"({"kernel_size": 4})"),
        "OclGaussianBlur 拒绝偶数 kernel_size");
  Check(ExpectInitRejected("OclGaussianBlur", R"({"kernel_size": 1})"),
        "OclGaussianBlur 拒绝 kernel_size < 3");
  Check(ExpectInitRejected("OclGaussianBlur", R"({"kernel_size": 33})"),
        "OclGaussianBlur 拒绝 kernel_size > 31");
  Check(ExpectInitRejected("OclGaussianBlur", R"({"kernel_size": 3.5})"),
        "OclGaussianBlur 拒绝浮点 kernel_size");
  Check(ExpectInitRejected("OclGaussianBlur", R"({"sigma": -0.5})"),
        "OclGaussianBlur 拒绝负 sigma");
  Check(ExpectInitRejected("OclGaussianBlur", R"({"sigma": "auto"})"),
        "OclGaussianBlur 拒绝非数字 sigma");

  // OclToTensor option validation
  Check(ExpectInitRejected("OclToTensor", R"({"layout": "chwn"})"),
        "OclToTensor 拒绝未知 layout");
  Check(ExpectInitRejected("OclToTensor", R"({"layout": 1})"),
        "OclToTensor 拒绝非字符串 layout");
  Check(ExpectInitRejected("OclToTensor", R"({"scale": "bad"})"),
        "OclToTensor 拒绝非数字 scale");
  Check(ExpectInitRejected("OclToTensor", R"({"swap_rb": "true"})"),
        "OclToTensor 拒绝非布尔 swap_rb");
  Check(ExpectInitRejected("OclToTensor", R"({"mean": []})"),
        "OclToTensor 拒绝空 mean 数组");
  Check(ExpectInitRejected("OclToTensor", R"({"mean": [0.1, "bad", 0.3]})"),
        "OclToTensor 拒绝含非数字元素的 mean 数组");
  Check(ExpectInitRejected("OclToTensor", R"({"mean": [1, 2, 3, 4, 5]})"),
        "OclToTensor 拒绝超过 4 通道的 mean 数组");
  Check(ExpectInitRejected("OclToTensor", R"({"std": 0.0})"),
        "OclToTensor 拒绝 std == 0");
  Check(ExpectInitRejected("OclToTensor", R"({"std": [1.0, -0.5, 1.0]})"),
        "OclToTensor 拒绝负 std");
  Check(ExpectInitRejected("OclToTensor", R"({"std": 1e-300})"),
        "OclToTensor 拒绝导致 1/std 溢出的次正规 std");
}

void TestColorConvert() {
  std::printf("OclColorConvert (KernelRunner CPU 参考对照):\n");

  const int h = 9;
  const int w = 11;
  const std::vector<float> rgb_f32 = MakeF32Texture(static_cast<size_t>(h) * w * 3);
  const std::vector<uint8_t> rgb_u8 = MakeU8Texture(static_cast<size_t>(h) * w * 3);

  // rgb_to_gray F32 -> [H, W] and keep_dim -> [H, W, 1]
  {
    lmflow::Packet out = RunViaKernelRunner("OclColorConvert", R"({"mode": "rgb_to_gray"})",
                                            MakeF32BufferPacket(rgb_f32, {h, w, 3}));
    LMFlowBuffer view{};
    Check(out.AsBuffer(&view), "rgb_to_gray F32 输出为 Buffer");
    CompareF32("rgb_to_gray F32 [9,11,3] -> [9,11]", view, {h, w},
               RefRgbToGrayF32(rgb_f32, h, w, false), 1e-5);
  }
  {
    lmflow::Packet out =
        RunViaKernelRunner("OclColorConvert", R"({"mode": "rgb_to_gray", "keep_dim": true})",
                           MakeF32BufferPacket(rgb_f32, {h, w, 3}));
    LMFlowBuffer view{};
    Check(out.AsBuffer(&view), "rgb_to_gray keep_dim F32 输出为 Buffer");
    CompareF32("rgb_to_gray F32 keep_dim [9,11,3] -> [9,11,1]", view, {h, w, 1},
               RefRgbToGrayF32(rgb_f32, h, w, false), 1e-5);
  }
  // bgr_to_gray F32
  {
    lmflow::Packet out = RunViaKernelRunner("OclColorConvert", R"({"mode": "bgr_to_gray"})",
                                            MakeF32BufferPacket(rgb_f32, {h, w, 3}));
    LMFlowBuffer view{};
    Check(out.AsBuffer(&view), "bgr_to_gray F32 输出为 Buffer");
    CompareF32("bgr_to_gray F32 [9,11,3] -> [9,11]", view, {h, w},
               RefRgbToGrayF32(rgb_f32, h, w, true), 1e-5);
  }
  // rgb_to_gray & bgr_to_gray U8
  {
    lmflow::Packet out = RunViaKernelRunner("OclColorConvert", R"({"mode": "rgb_to_gray"})",
                                            MakeU8BufferPacket(rgb_u8, {h, w, 3}));
    LMFlowBuffer view{};
    Check(out.AsBuffer(&view), "rgb_to_gray U8 输出为 Buffer");
    CompareU8("rgb_to_gray U8 [9,11,3] -> [9,11]", view, {h, w},
              RefRgbToGrayU8(rgb_u8, h, w, false), 1);
  }
  {
    lmflow::Packet out =
        RunViaKernelRunner("OclColorConvert", R"({"mode": "bgr_to_gray", "keep_dim": true})",
                           MakeU8BufferPacket(rgb_u8, {h, w, 3}));
    LMFlowBuffer view{};
    Check(out.AsBuffer(&view), "bgr_to_gray U8 keep_dim 输出为 Buffer");
    CompareU8("bgr_to_gray U8 keep_dim [9,11,3] -> [9,11,1]", view, {h, w, 1},
              RefRgbToGrayU8(rgb_u8, h, w, true), 1);
  }
  // gray_to_rgb F32 (2D) & U8 (3D [H,W,1])
  {
    const std::vector<float> gray = MakeF32Texture(static_cast<size_t>(h) * w);
    std::vector<float> want(static_cast<size_t>(h) * w * 3);
    for (size_t i = 0; i < gray.size(); ++i) {
      want[i * 3 + 0] = want[i * 3 + 1] = want[i * 3 + 2] = gray[i];
    }
    lmflow::Packet out = RunViaKernelRunner("OclColorConvert", R"({"mode": "gray_to_rgb"})",
                                            MakeF32BufferPacket(gray, {h, w}));
    LMFlowBuffer view{};
    Check(out.AsBuffer(&view), "gray_to_rgb F32 输出为 Buffer");
    CompareF32("gray_to_rgb F32 [9,11] -> [9,11,3]", view, {h, w, 3}, want, 0.0);
  }
  {
    const std::vector<uint8_t> gray = MakeU8Texture(static_cast<size_t>(h) * w);
    std::vector<uint8_t> want(static_cast<size_t>(h) * w * 3);
    for (size_t i = 0; i < gray.size(); ++i) {
      want[i * 3 + 0] = want[i * 3 + 1] = want[i * 3 + 2] = gray[i];
    }
    lmflow::Packet out = RunViaKernelRunner("OclColorConvert", R"({"mode": "gray_to_rgb"})",
                                            MakeU8BufferPacket(gray, {h, w, 1}));
    LMFlowBuffer view{};
    Check(out.AsBuffer(&view), "gray_to_rgb U8 输出为 Buffer");
    CompareU8("gray_to_rgb U8 [9,11,1] -> [9,11,3]", view, {h, w, 3}, want, 0);
  }
  // rgb_to_bgr / bgr_to_rgb F32 & U8
  {
    std::vector<uint8_t> want(rgb_u8.size());
    for (size_t i = 0; i < static_cast<size_t>(h) * w; ++i) {
      want[i * 3 + 0] = rgb_u8[i * 3 + 2];
      want[i * 3 + 1] = rgb_u8[i * 3 + 1];
      want[i * 3 + 2] = rgb_u8[i * 3 + 0];
    }
    lmflow::Packet out = RunViaKernelRunner("OclColorConvert", R"({"mode": "rgb_to_bgr"})",
                                            MakeU8BufferPacket(rgb_u8, {h, w, 3}));
    LMFlowBuffer view{};
    Check(out.AsBuffer(&view), "rgb_to_bgr U8 输出为 Buffer");
    CompareU8("rgb_to_bgr U8 [9,11,3]", view, {h, w, 3}, want, 0);
  }
  {
    std::vector<float> want(rgb_f32.size());
    for (size_t i = 0; i < static_cast<size_t>(h) * w; ++i) {
      want[i * 3 + 0] = rgb_f32[i * 3 + 2];
      want[i * 3 + 1] = rgb_f32[i * 3 + 1];
      want[i * 3 + 2] = rgb_f32[i * 3 + 0];
    }
    lmflow::Packet out = RunViaKernelRunner("OclColorConvert", R"({"mode": "bgr_to_rgb"})",
                                            MakeF32BufferPacket(rgb_f32, {h, w, 3}));
    LMFlowBuffer view{};
    Check(out.AsBuffer(&view), "bgr_to_rgb F32 输出为 Buffer");
    CompareF32("bgr_to_rgb F32 [9,11,3]", view, {h, w, 3}, want, 0.0);
  }
  // rgb_to_yuv & yuv_to_rgb F32
  {
    const std::vector<float> want_yuv = RefRgbToYuvF32(rgb_f32, h, w);
    lmflow::Packet yuv_pkt = RunViaKernelRunner("OclColorConvert", R"({"mode": "rgb_to_yuv"})",
                                                MakeF32BufferPacket(rgb_f32, {h, w, 3}));
    LMFlowBuffer yuv_view{};
    Check(yuv_pkt.AsBuffer(&yuv_view), "rgb_to_yuv F32 输出为 Buffer");
    CompareF32("rgb_to_yuv F32 [9,11,3]", yuv_view, {h, w, 3}, want_yuv, 1e-5);

    lmflow::Packet rt_pkt = RunViaKernelRunner("OclColorConvert", R"({"mode": "yuv_to_rgb"})",
                                               std::move(yuv_pkt));
    LMFlowBuffer rt_view{};
    Check(rt_pkt.AsBuffer(&rt_view), "yuv_to_rgb F32 输出为 Buffer");
    CompareF32("yuv_to_rgb F32 CPU 参考对照", rt_view, {h, w, 3},
               RefYuvToRgbF32(want_yuv, h, w), 1e-5);
    CompareF32("rgb -> yuv -> rgb 往返精度", rt_view, {h, w, 3}, rgb_f32, 1e-4);
  }

  // Runtime input validation via KernelRunner
  Check(ExpectProcessRejected("OclColorConvert", R"({"mode": "rgb_to_yuv"})",
                              MakeU8BufferPacket(rgb_u8, {h, w, 3})),
        "OclColorConvert rgb_to_yuv 拒绝 U8 输入");
  Check(ExpectProcessRejected("OclColorConvert", R"({"mode": "rgb_to_gray"})",
                              MakeF32BufferPacket(MakeF32Texture(4 * 4 * 4), {4, 4, 4})),
        "OclColorConvert rgb_to_gray 拒绝 4 通道输入");
  Check(ExpectProcessRejected("OclColorConvert", R"({"mode": "gray_to_rgb"})",
                              MakeF32BufferPacket(rgb_f32, {h, w, 3})),
        "OclColorConvert gray_to_rgb 拒绝 3 通道输入");
  Check(ExpectProcessRejected("OclColorConvert", R"({"mode": "rgb_to_bgr"})",
                              MakeI32BufferPacket(std::vector<int32_t>(3 * 3 * 3, 1), {3, 3, 3})),
        "OclColorConvert 拒绝 I32 dtype");
}

void TestGaussianBlur() {
  std::printf("OclGaussianBlur (KernelRunner CPU 参考对照):\n");

  struct Case {
    const char* label;
    int h;
    int w;
    int c;
    int ksize;
    double sigma;
    const char* opts;
  };
  const Case cases[] = {
      {"2D 11x15 k=3 auto-sigma", 11, 15, 1, 3, 0.0, "{}"},
      {"2D 11x15 k=5 sigma=1.4", 11, 15, 1, 5, 1.4, R"({"kernel_size": 5, "sigma": 1.4})"},
      {"3D 13x17x3 k=5 auto-sigma", 13, 17, 3, 5, 0.0, R"({"kernel_size": 5})"},
      {"3D 8x6x4 k=7 sigma=2.0", 8, 6, 4, 7, 2.0, R"({"kernel_size": 7, "sigma": 2.0})"},
      {"2D 1x1 退化边界 k=5", 1, 1, 1, 5, 1.0, R"({"kernel_size": 5, "sigma": 1.0})"},
      {"3D 2x3x3 半径大于尺寸 k=7", 2, 3, 3, 7, 1.5, R"({"kernel_size": 7, "sigma": 1.5})"},
      {"2D 17x19 最大核 k=31 sigma=4.0", 17, 19, 1, 31, 4.0,
       R"({"kernel_size": 31, "sigma": 4.0})"},
  };

  for (const Case& tc : cases) {
    const std::vector<float> src = MakeF32Texture(static_cast<size_t>(tc.h) * tc.w * tc.c);
    const std::vector<int64_t> shape =
        tc.c == 1 ? std::vector<int64_t>{tc.h, tc.w} : std::vector<int64_t>{tc.h, tc.w, tc.c};
    lmflow::Packet out =
        RunViaKernelRunner("OclGaussianBlur", tc.opts, MakeF32BufferPacket(src, shape));
    LMFlowBuffer view{};
    Check(out.AsBuffer(&view), (std::string(tc.label) + " 输出为 Buffer").c_str());
    CompareF32(tc.label, view, shape,
               RefGaussianBlurF32(src, tc.h, tc.w, tc.c, tc.ksize, tc.sigma), 1e-4);
  }

  // Multi-run lifecycle on a single KernelRunner instance.
  {
    const auto& ctx = lmflow::ocl::Context::Shared();
    const std::vector<float> src1 = MakeF32Texture(6 * 8);
    const std::vector<float> src2 = MakeF32Texture(6 * 8);
    lmflow::KernelRunner blur("OclGaussianBlur");
    Check(blur.set_options_json(R"({"kernel_size": 3, "sigma": 0.9})").ok() &&
              blur.initialize().ok(),
          "OclGaussianBlur 多 run KernelRunner 初始化");
    for (int run = 0; run < 2; ++run) {
      LMFlowBuffer buf{};
      buf.data = const_cast<float*>(run == 0 ? src1.data() : src2.data());
      buf.ndim = 2;
      buf.dtype = LMFLOW_DTYPE_F32;
      buf.shape[0] = 6;
      buf.shape[1] = 8;
      buf.strides[1] = sizeof(float);
      buf.strides[0] = 8 * sizeof(float);
      lmflow::ocl::Image gpu_in = lmflow::ocl::Upload(ctx, buf);
      Check(blur.begin_run().ok() &&
                blur.add_input(0, lmflow::Packet::Make<lmflow::ocl::Image>(std::move(gpu_in)))
                    .ok() &&
                blur.process(run).ok(),
            run == 0 ? "OclGaussianBlur run 0 执行" : "OclGaussianBlur run 1 执行");
      auto gpu_out = blur.try_next(0);
      Check(gpu_out.has_value() && gpu_out->Is<lmflow::ocl::Image>(),
            run == 0 ? "OclGaussianBlur run 0 输出有效" : "OclGaussianBlur run 1 输出有效");
      if (gpu_out) {
        lmflow::Packet host_out = lmflow::ocl::Download(*gpu_out->TryGet<lmflow::ocl::Image>());
        LMFlowBuffer view{};
        Check(host_out.AsBuffer(&view), "OclGaussianBlur multi-run 下载有效");
        CompareF32(run == 0 ? "OclGaussianBlur multi-run 0 数值" : "OclGaussianBlur multi-run 1 数值",
                   view, {6, 8}, RefGaussianBlurF32(run == 0 ? src1 : src2, 6, 8, 1, 3, 0.9), 1e-4);
      }
      Check(blur.end_run().ok(), "OclGaussianBlur end_run");
    }
    Check(blur.shutdown().ok(), "OclGaussianBlur shutdown");
  }

  // Runtime rejection checks
  Check(ExpectProcessRejected("OclGaussianBlur", "{}", MakeU8BufferPacket(MakeU8Texture(16), {4, 4})),
        "OclGaussianBlur 拒绝 U8 输入");
  Check(ExpectProcessRejected("OclGaussianBlur", "{}", MakeF32BufferPacket(MakeF32Texture(16), {16})),
        "OclGaussianBlur 拒绝 1D 输入");
}

void TestToTensor() {
  std::printf("OclToTensor (KernelRunner CPU 参考对照):\n");

  // U8 HWC -> NCHW with ImageNet norm + swap_rb
  {
    const int h = 10;
    const int w = 14;
    const std::vector<uint8_t> src = MakeU8Texture(static_cast<size_t>(h) * w * 3);
    const double scale = 1.0 / 255.0;
    const std::string opts =
        R"({"layout": "nchw", "scale": 0.00392156862745098, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225], "swap_rb": true})";
    lmflow::Packet out =
        RunViaKernelRunner("OclToTensor", opts.c_str(), MakeU8BufferPacket(src, {h, w, 3}));
    LMFlowBuffer view{};
    Check(out.AsBuffer(&view), "OclToTensor ImageNet NCHW 输出为 Buffer");
    CompareF32("OclToTensor U8 [10,14,3] -> NCHW [1,3,10,14] ImageNet + swap_rb", view,
               {1, 3, h, w},
               RefToTensor(src, h, w, 3, true, true, scale, {0.485, 0.456, 0.406},
                           {0.229, 0.224, 0.225}),
               1e-4);
  }

  // CHW / NHWC (uppercase) / HWC layouts
  {
    const int h = 7;
    const int w = 9;
    const std::vector<uint8_t> src = MakeU8Texture(static_cast<size_t>(h) * w * 3);

    lmflow::Packet chw = RunViaKernelRunner("OclToTensor", R"({"layout": "chw", "mean": 127.5, "std": 127.5})",
                                            MakeU8BufferPacket(src, {h, w, 3}));
    LMFlowBuffer chw_view{};
    Check(chw.AsBuffer(&chw_view), "OclToTensor CHW 输出为 Buffer");
    CompareF32("OclToTensor U8 -> CHW [3,7,9]", chw_view, {3, h, w},
               RefToTensor(src, h, w, 3, true, false, 1.0, {127.5}, {127.5}), 1e-4);

    lmflow::Packet nhwc = RunViaKernelRunner("OclToTensor", R"({"layout": "NHWC", "scale": 0.5})",
                                             MakeU8BufferPacket(src, {h, w, 3}));
    LMFlowBuffer nhwc_view{};
    Check(nhwc.AsBuffer(&nhwc_view), "OclToTensor NHWC 输出为 Buffer");
    CompareF32("OclToTensor U8 -> NHWC [1,7,9,3]", nhwc_view, {1, h, w, 3},
               RefToTensor(src, h, w, 3, false, false, 0.5, {0.0}, {1.0}), 1e-5);

    lmflow::Packet hwc = RunViaKernelRunner("OclToTensor", R"({"layout": "hwc", "swap_rb": true})",
                                            MakeU8BufferPacket(src, {h, w, 3}));
    LMFlowBuffer hwc_view{};
    Check(hwc.AsBuffer(&hwc_view), "OclToTensor HWC 输出为 Buffer");
    CompareF32("OclToTensor U8 -> HWC [7,9,3] swap_rb", hwc_view, {h, w, 3},
               RefToTensor(src, h, w, 3, false, true, 1.0, {0.0}, {1.0}), 1e-5);
  }

  // F32 2D [H, W] -> NCHW [1, 1, H, W]
  {
    const int h = 8;
    const int w = 12;
    const std::vector<float> src = MakeF32Texture(static_cast<size_t>(h) * w);
    lmflow::Packet out = RunViaKernelRunner(
        "OclToTensor", R"({"layout": "nchw", "scale": 2.0, "mean": 0.5, "std": 0.25})",
        MakeF32BufferPacket(src, {h, w}));
    LMFlowBuffer view{};
    Check(out.AsBuffer(&view), "OclToTensor F32 2D 输出为 Buffer");
    CompareF32("OclToTensor F32 [8,12] -> NCHW [1,1,8,12]", view, {1, 1, h, w},
               RefToTensor(src, h, w, 1, true, false, 2.0, {0.5}, {0.25}), 1e-4);
  }

  // U8 4-channel RGBA -> NCHW [1, 4, H, W] with swap_rb (swaps ch0/ch2, preserves ch1/ch3)
  {
    const int h = 5;
    const int w = 6;
    const std::vector<uint8_t> src = MakeU8Texture(static_cast<size_t>(h) * w * 4);
    const char* opts =
        R"({"layout": "nchw", "mean": [10, 20, 30, 40], "std": [2, 4, 5, 8], "swap_rb": true})";
    lmflow::Packet out =
        RunViaKernelRunner("OclToTensor", opts, MakeU8BufferPacket(src, {h, w, 4}));
    LMFlowBuffer view{};
    Check(out.AsBuffer(&view), "OclToTensor RGBA 输出为 Buffer");
    CompareF32("OclToTensor U8 RGBA [5,6,4] -> NCHW [1,4,5,6] swap_rb", view, {1, 4, h, w},
               RefToTensor(src, h, w, 4, true, true, 1.0, {10, 20, 30, 40}, {2, 4, 5, 8}), 1e-4);
  }

  // Runtime rejection checks
  Check(ExpectProcessRejected("OclToTensor", "{}",
                              MakeI32BufferPacket(std::vector<int32_t>(4 * 4 * 3, 1), {4, 4, 3})),
        "OclToTensor 拒绝 I32 输入");
  Check(ExpectProcessRejected("OclToTensor", "{}",
                              MakeU8BufferPacket(MakeU8Texture(4 * 4 * 5), {4, 4, 5})),
        "OclToTensor 拒绝 5 通道输入");
  Check(ExpectProcessRejected("OclToTensor", R"({"mean": [0.1, 0.2]})",
                              MakeU8BufferPacket(MakeU8Texture(4 * 4 * 3), {4, 4, 3})),
        "OclToTensor 拒绝 mean 长度与通道数不匹配");
  Check(ExpectProcessRejected("OclToTensor", R"({"std": [1.0, 2.0]})",
                              MakeU8BufferPacket(MakeU8Texture(4 * 4 * 3), {4, 4, 3})),
        "OclToTensor 拒绝 std 长度与通道数不匹配");
  Check(ExpectProcessRejected("OclToTensor", R"({"swap_rb": true})",
                              MakeU8BufferPacket(MakeU8Texture(4 * 4), {4, 4})),
        "OclToTensor 拒绝单通道启用 swap_rb");
}

void TestGpuResidentChainsAndPooling() {
  std::printf("多算子 GPU 驻留链与缓冲池复用:\n");

  // Chain A: OclUpload (U8) -> OclColorConvert (rgb_to_bgr) -> OclToTensor (nchw, swap_rb=true) -> OclDownload
  // Since rgb_to_bgr + swap_rb cancel out, output matches direct RGB -> NCHW ImageNet norm.
  {
    const int h = 16;
    const int w = 20;
    const std::vector<uint8_t> src = MakeU8Texture(static_cast<size_t>(h) * w * 3);
    const std::vector<float> want =
        RefToTensor(src, h, w, 3, true, false, 1.0 / 255.0, {0.485, 0.456, 0.406},
                    {0.229, 0.224, 0.225});

    const char* yaml = R"YAML(
executors:
  - { name: gpu, type: ThreadPoolExecutor, num_threads: 1 }
nodes:
  - { name: up,   kernel: OclUpload,       executor: gpu, input_ports: [in], output_ports: [a] }
  - { name: bgr,  kernel: OclColorConvert, executor: gpu, input_ports: [a],  output_ports: [b],
      options: { mode: rgb_to_bgr } }
  - { name: ten,  kernel: OclToTensor,     executor: gpu, input_ports: [b],  output_ports: [c],
      options: { layout: nchw, scale: 0.00392156862745098, mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225], swap_rb: true } }
  - { name: down, kernel: OclDownload,     executor: gpu, input_ports: [c],  output_ports: [out] }
input_ports: [in]
output_ports: [out]
)YAML";

    lmflow::Graph graph = lmflow::Graph::from_yaml(yaml);
    lmflow::Poller poller = graph.add_poller("out");
    lmflow::Input input = graph.input("in");
    Check(graph.start().ok(), "Chain A 启动");

    // Warmup 2 frames so all intermediate buffer capacities are populated in Context's pool.
    for (int f = 0; f < 2; ++f) {
      Check(input.send(MakeU8BufferPacket(src, {h, w, 3}, f)).ok(), "Chain A warmup send");
      auto out = poller.next();
      Check(out.has_value(), "Chain A warmup receive");
    }

    const auto& ctx = lmflow::ocl::Context::Shared();
    const auto before = ctx->image_pool_stats();
    constexpr int kSteadyFrames = 8;
    for (int f = 0; f < kSteadyFrames; ++f) {
      Check(input.send(MakeU8BufferPacket(src, {h, w, 3}, 10 + f)).ok(), "Chain A steady send");
      auto out = poller.next();
      Check(out.has_value(), "Chain A steady receive");
      if (out && f == kSteadyFrames - 1) {
        LMFlowBuffer view{};
        Check(out->AsBuffer(&view), "Chain A 输出为 Buffer");
        CompareF32("Chain A U8->BGR->ToTensor(NCHW,swap_rb) CPU 对照", view, {1, 3, h, w}, want,
                   1e-4);
      }
    }
    const auto after = ctx->image_pool_stats();
    Check(after.allocations == before.allocations && after.reuses > before.reuses,
          "Chain A 稳态多帧零新分配且命中设备缓冲池");

    input.close();
    graph.wait_done();
  }

  // Chain B: OclUpload (F32) -> OclResize -> OclGaussianBlur -> OclColorConvert (rgb_to_gray) -> OclDownload
  {
    const int in_h = 14;
    const int in_w = 18;
    const int out_h = 7;
    const int out_w = 9;
    const std::vector<float> src = MakeF32Texture(static_cast<size_t>(in_h) * in_w * 3);
    const std::vector<float> resized = RefResizeF32(src, in_h, in_w, 3, out_h, out_w);
    const std::vector<float> blurred = RefGaussianBlurF32(resized, out_h, out_w, 3, 5, 1.2);
    const std::vector<float> want = RefRgbToGrayF32(blurred, out_h, out_w, false);

    const char* yaml = R"YAML(
executors:
  - { name: gpu, type: ThreadPoolExecutor, num_threads: 1 }
nodes:
  - { name: up,   kernel: OclUpload,       executor: gpu, input_ports: [in], output_ports: [a] }
  - { name: rs,   kernel: OclResize,       executor: gpu, input_ports: [a],  output_ports: [b],
      options: { out_h: 7, out_w: 9 } }
  - { name: blur, kernel: OclGaussianBlur, executor: gpu, input_ports: [b],  output_ports: [c],
      options: { kernel_size: 5, sigma: 1.2 } }
  - { name: gray, kernel: OclColorConvert, executor: gpu, input_ports: [c],  output_ports: [d],
      options: { mode: rgb_to_gray } }
  - { name: down, kernel: OclDownload,     executor: gpu, input_ports: [d],  output_ports: [out] }
input_ports: [in]
output_ports: [out]
)YAML";

    lmflow::Graph graph = lmflow::Graph::from_yaml(yaml);
    lmflow::Poller poller = graph.add_poller("out");
    lmflow::Input input = graph.input("in");
    Check(graph.start().ok(), "Chain B 启动");
    Check(input.send(MakeF32BufferPacket(src, {in_h, in_w, 3}, 0)).ok(), "Chain B send");
    input.close();
    auto out = poller.next();
    Check(out.has_value(), "Chain B receive");
    if (out) {
      LMFlowBuffer view{};
      Check(out->AsBuffer(&view), "Chain B 输出为 Buffer");
      CompareF32("Chain B Resize->GaussianBlur->RgbToGray CPU 对照", view, {out_h, out_w}, want,
                 1e-3);
    }
    graph.wait_done();
  }
}

}  // namespace

int main() {
  TestDeviceIndependentContractsAndOptions();

  try {
    lmflow::ocl::Context::Shared();
  } catch (const std::exception& e) {
    // Verify clean error reporting through KernelRunner when no OpenCL device is available.
    lmflow::KernelRunner upload("OclUpload");
    const std::vector<float> dummy = {1.0f, 2.0f, 3.0f, 4.0f};
    const bool init_ok = upload.initialize().ok() && upload.begin_run().ok() &&
                         upload.add_input(0, MakeF32BufferPacket(dummy, {2, 2})).ok();
    const lmflow::Status proc = init_ok ? upload.process(0) : lmflow::Status::Ok();
    const char* err = lmflow_last_error();
    const std::string err_str = err ? err : "";
    (void)upload.end_run();
    (void)upload.shutdown();
    Check(init_ok && !proc.ok() && err_str.find("flow/ocl:") != std::string::npos,
          "无 OpenCL 设备时 KernelRunner(OclUpload) 干净返回错误文本");
    std::printf("skipping: no usable OpenCL device (%s)\n", e.what());
    return g_failures == 0 ? 77 : 1;
  }

  try {
    TestColorConvert();
    TestGaussianBlur();
    TestToTensor();
    TestGpuResidentChainsAndPooling();
  } catch (const std::exception& e) {
    std::printf("  FAIL: uncaught exception: %s\n", e.what());
    ++g_failures;
  }

  std::printf("%s\n", g_failures == 0 ? "lmflow_opencl_kernels_test: all checks passed"
                                      : "lmflow_opencl_kernels_test: FAILED");
  return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
