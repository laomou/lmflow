#include <jni.h>
#include <android/log.h>
#include <lmflow/flow.hpp>
#include <lmflow/gpu_buffer.hpp>

namespace {

class SmokeAddOffset final : public lmflow::Kernel {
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
      return cc.Fail("SmokeAddOffset expects i64 input");
    }
    cc.Emit(0, lmflow::Packet::FromI64(v + offset_).At(cc.InputTimestamp()));
    return LMFLOW_OK;
  }

 private:
  lmflow::Status LoadOptions(lmflow::Context& cc) {
    const int64_t next = cc.OptionI64("offset", 0);
    if (next < 0) {
      return cc.Fail("offset must be >= 0");
    }
    offset_ = next;
    return LMFLOW_OK;
  }

  int64_t offset_ = 0;
};

LMFLOW_REGISTER_KERNEL(SmokeAddOffset);

}  // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_dev_lmflow_smoke_SmokeActivity_nativeGpuBufferTypeId(JNIEnv*, jclass) {
  lmflow::gpu::RegisterType();
  const uint64_t tid = lmflow::gpu::TypeId();
  __android_log_print(ANDROID_LOG_INFO, "LmFlowSmoke",
                      "Loaded smoke_native (ABI=%u, gpu_type_id=%llu)",
                      lmflow_abi_version(),
                      static_cast<unsigned long long>(tid));
  return static_cast<jlong>(tid);
}
