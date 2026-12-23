#include <cstdint>
#include <lmflow/plugin.hpp>

namespace {

class SmokePluginDouble final : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSetBuiltin(0, LMFLOW_TYPE_I64);
    c.OutputSetBuiltin(0, LMFLOW_TYPE_I64);
  }

  lmflow::Status BeginRun(lmflow::Context& cc) override {
    return LoadOptions(cc);
  }

  lmflow::Status OnOptionsUpdated(lmflow::Context& cc) override {
    return LoadOptions(cc);
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    if (cc.InputIsEmpty(0)) return LMFLOW_OK;
    int64_t v = 0;
    if (!cc.Input(0).AsI64(&v)) {
      return cc.Fail("SmokePluginDouble expects i64 input");
    }
    cc.Emit(0, lmflow::Packet::FromI64(v * multiplier_).At(cc.InputTimestamp()));
    return LMFLOW_OK;
  }

 private:
  lmflow::Status LoadOptions(lmflow::Context& cc) {
    const int64_t next = cc.OptionI64("multiplier", 2);
    if (next <= 0) {
      return cc.Fail("multiplier must be > 0");
    }
    multiplier_ = next;
    return LMFLOW_OK;
  }

  int64_t multiplier_ = 2;
};

LMFLOW_REGISTER_KERNEL(SmokePluginDouble);

}  // namespace

LMFLOW_DEFINE_KERNEL_PLUGIN()
