// clamp.cc —— 逐元素钳位:输出 = clamp(输入, min, max)。dtype 不变。
// options: min(默认 -inf)、max(默认 +inf)—— 只设一侧即单侧钳位。
#include <limits>

#include "kernel_api.hpp"

#include "buffer_util.hpp"
namespace {
class ClampKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
    c.OutputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
  }
  lmflow::Status BeginRun(lmflow::Context& cc) override {
    return LoadOptions(cc);
  }
  lmflow::Status OnOptionsUpdated(lmflow::Context& cc) override {
    return LoadOptions(cc);
  }
  lmflow::Status Process(lmflow::Context& cc) override {
    LMFlowBuffer in{};
    LMFLOW_RET_CHECK_MSG(cc, cc.Input(0).AsBuffer(&in), "input is not a buffer");
    LMFLOW_RET_CHECK_MSG(cc, lmflow_bufutil::is_cpu_buffer(in),
                         "input buffer must be CPU-backed");
    LMFLOW_RET_CHECK_MSG(cc, lmflow_bufutil::is_math_dtype(in.dtype),
                         "input dtype is not a supported numeric dtype");
    LMFLOW_RET_CHECK_MSG(cc, lmflow_bufutil::is_contiguous(in), "input buffer must be contiguous");
    int64_t n = 0;
    LMFLOW_RET_CHECK_MSG(cc, lmflow_bufutil::elem_count(in, &n),
                         "input buffer shape is invalid or overflows");
    LMFLOW_RET_CHECK_MSG(cc, lmflow_bufutil::has_data_for_count(in, n),
                         "input buffer data must be non-null for a non-empty view");

    LMFlowBuffer out{};
    lmflow::Packet p = lmflow::Packet::NewBuffer(in.ndim, in.shape, in.dtype, &out);
    LMFLOW_RET_CHECK_MSG(cc, !p.IsEmpty(), "failed to allocate output buffer");
    const size_t es = lmflow_dtype_size(in.dtype);
    const auto* src = static_cast<const uint8_t*>(in.data);
    auto* dst = static_cast<uint8_t*>(out.data);
    for (int64_t i = 0; i < n; ++i) {
      double v = lmflow_bufutil::read_f64(src + i * es, in.dtype);
      if (v < min_) v = min_;
      if (v > max_) v = max_;
      lmflow_bufutil::write_f64(dst + i * es, in.dtype, v);
    }
    cc.Emit(0, std::move(p));
    return lmflow::Status::Ok();
  }

 private:
  lmflow::Status LoadOptions(lmflow::Context& cc) {
    const double next_min = cc.OptionF64("min", -std::numeric_limits<double>::infinity());
    const double next_max = cc.OptionF64("max", std::numeric_limits<double>::infinity());
    if (next_min > next_max) {
      return cc.Fail("clamp options.min must be <= options.max");
    }
    min_ = next_min;
    max_ = next_max;
    return lmflow::Status::Ok();
  }
  double min_ = 0.0, max_ = 0.0;
};
}  // namespace

namespace {
lmflow::KernelRegistration<ClampKernel> g_register_ClampKernel("ClampKernel");
}  // namespace
