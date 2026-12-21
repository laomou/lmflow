#include "lmflow/plugin.hpp"

#include <cstdint>

namespace {

class SdkSmokeScaleKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSetBuiltin(0, LMFLOW_TYPE_I64);
    c.OutputSetBuiltin(0, LMFLOW_TYPE_I64);
  }

  lmflow::Status Initialize(lmflow::Context& cc) override {
    factor_ = cc.OptionI64("factor", 2);
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    int64_t value = 0;
    LMFLOW_RET_CHECK_MSG(cc, cc.Input(0).AsI64(&value), "expected I64 input");
    cc.Emit(0, lmflow::Packet::FromI64(value * factor_));
    return lmflow::Status::Ok();
  }

 private:
  int64_t factor_ = 2;
};

}  // namespace

LMFLOW_REGISTER_KERNEL_AS(SdkSmokeScaleKernel, "SdkSmokeScale")
LMFLOW_DEFINE_KERNEL_PLUGIN()
