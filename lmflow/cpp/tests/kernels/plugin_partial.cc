// Test-only plugin that publishes one kernel before failing on a duplicate.
#include "lmflow/plugin.hpp"

namespace {

class PluginPartialBeforeKernel final : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.OutputSetBuiltin(0, LMFLOW_TYPE_I64);
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    cc.Emit(0, lmflow::Packet::FromI64(23).At(0));
    cc.SourceDone();
    return lmflow::Status::Ok();
  }
};

class PluginPartialDuplicateKernel final : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract&) {}
  lmflow::Status Process(lmflow::Context&) override { return lmflow::Status::Ok(); }
};

}  // namespace

LMFLOW_REGISTER_KERNEL_AS(PluginPartialBeforeKernel, "PluginPartialBefore")
LMFLOW_REGISTER_KERNEL_AS(PluginPartialDuplicateKernel, "PluginScale")
LMFLOW_DEFINE_KERNEL_PLUGIN()
