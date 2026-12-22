#include "lmflow/plugin.hpp"

#include <cstdint>

namespace {

class PluginLiveGainKernel final : public lmflow::Kernel {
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
    int64_t v = 0;
    LMFLOW_RET_CHECK_MSG(cc, cc.Input(0).AsI64(&v), "input must be i64");
    const int64_t out = v * gain_ + bias_;
    auto pkt = lmflow::Packet::FromI64(out).At(cc.InputTimestamp());
    pkt.SetMetadata("plugin.options_version", static_cast<int64_t>(cc.OptionsVersion()));
    cc.Emit(0, std::move(pkt));
    return lmflow::Status::Ok();
  }

 private:
  lmflow::Status LoadOptions(lmflow::Context& cc) {
    const int64_t next_gain = cc.OptionI64("gain", 1);
    const int64_t next_bias = cc.OptionI64("bias", 0);
    if (next_gain <= 0) {
      return cc.Fail("PluginLiveGainKernel options.gain must be positive");
    }
    gain_ = next_gain;
    bias_ = next_bias;
    return lmflow::Status::Ok();
  }

  int64_t gain_ = 1;
  int64_t bias_ = 0;
};

}  // namespace

LMFLOW_REGISTER_KERNEL_AS(PluginLiveGainKernel, "PluginLiveGain");
LMFLOW_DEFINE_KERNEL_PLUGIN()
