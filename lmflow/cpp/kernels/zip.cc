// zip.cc —— 汇合:2 进 1 出,按 tag(A/B)定位端口,时间戳对齐后两口都有值才产出和。
#include "kernel_api.hpp"

#include "integer_util.hpp"

namespace {
class ZipKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSetBuiltin(0, LMFLOW_TYPE_I64);
    c.InputSetBuiltin(1, LMFLOW_TYPE_I64);
    c.OutputSetBuiltin(0, LMFLOW_TYPE_I64);
  }
  lmflow::Status BeginRun(lmflow::Context& cc) override {
    // 按 tag 定位,不依赖 YAML 书写顺序 —— 端口声明形如:
    //     input_ports: ["A:left_stream", "B:right_stream"]
    // 于是不管两者谁先写、边名叫什么,LHS 永远是 tag 为 A 的那个口。
    const size_t tagged_lhs = cc.InputId("A");
    const size_t tagged_rhs = cc.InputId("B");
    const bool has_lhs = tagged_lhs != LMFLOW_INVALID_ID;
    const bool has_rhs = tagged_rhs != LMFLOW_INVALID_ID;
    if (has_lhs && has_rhs) {
      lhs_ = tagged_lhs;
      rhs_ = tagged_rhs;
    } else if (!has_lhs && !has_rhs) {
      // 两个 tag 都没写:按声明顺序取序号 0/1。
      lhs_ = 0;
      rhs_ = 1;
    } else if (has_lhs) {
      // 只写了一个 tag:另一个 operand 使用前两个声明序号中未被占用的一员,
      // 避免 ["A:left", "right"] / ["left", "A:right"] 退化成同一输入。
      lhs_ = tagged_lhs;
      rhs_ = tagged_lhs == 0 ? 1 : 0;
    } else {
      // 同理,["B:right", "left"] 必须解析为 lhs=1、rhs=0,而不是两个 0。
      rhs_ = tagged_rhs;
      lhs_ = tagged_rhs == 0 ? 1 : 0;
    }
    if (lhs_ == rhs_) return cc.Fail("ZipKernel requires two distinct inputs");
    return lmflow::Status::Ok();
  }
  lmflow::Status Process(lmflow::Context& cc) override {
    int64_t a = 0, b = 0;
    // 时间戳对齐后某口仍可能无数据(该时刻它就是没有)—— 这时不产出
    if (!cc.Input(lhs_).AsI64(&a) || !cc.Input(rhs_).AsI64(&b)) {
      return lmflow::Status::Ok();
    }
    int64_t result = 0;
    LMFLOW_RET_CHECK_MSG(cc, lmflow_numeric::checked_add_i64(a, b, result),
                         "integer addition overflow");
    cc.Emit(0, lmflow::Packet::FromI64(result));
    return lmflow::Status::Ok();
  }

 private:
  size_t lhs_ = 0, rhs_ = 1;
};
}  // namespace

namespace {
lmflow::KernelRegistration<ZipKernel> g_register_ZipKernel("ZipKernel");
}  // namespace
