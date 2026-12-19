#include "lmflow/plugin.hpp"

extern "C" int lmflow_windows_private_dep_value();

namespace {

class WindowsPrivateValueKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& contract) {
    contract.OutputSetBuiltin(0, LMFLOW_TYPE_I64);
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    cc.Emit(0, lmflow::Packet::FromI64(lmflow_windows_private_dep_value()).At(0));
    cc.SourceDone();
    return lmflow::Status::Ok();
  }
};

}  // namespace

LMFLOW_REGISTER_KERNEL_AS(WindowsPrivateValueKernel, "WindowsPrivateValue")
LMFLOW_DEFINE_KERNEL_PLUGIN()
