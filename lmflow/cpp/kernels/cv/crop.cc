#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "image_buffer.hpp"
#include "image_geometry.hpp"
#include "../kernel_api.hpp"

namespace {
class CropKernel : public lmflow::Kernel {
public:
  static void GetContract(lmflow::Contract &c) {
    c.InputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
    c.OutputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
  }

  lmflow::Status BeginRun(lmflow::Context &cc) override {
    return LoadOptions(cc);
  }

  lmflow::Status OnOptionsUpdated(lmflow::Context &cc) override {
    return LoadOptions(cc);
  }

  lmflow::Status Process(lmflow::Context &cc) override {
    const auto &packet = cc.Input(0);
    LMFlowBuffer buffer{};
    LMFLOW_RET_CHECK_MSG(cc, packet.AsBuffer(&buffer),
                         "CropKernel input must be a BUFFER packet");
    lmflow::detail::ImageShape shape;
    std::vector<uint8_t> pixels;
    std::string error;
    if (!lmflow::detail::ReadImageBuffer(buffer, &shape, &pixels, &error)) {
      return cc.Fail(("CropKernel: " + error).c_str());
    }
    if (x_ > shape.width || y_ > shape.height || width_ > shape.width - x_ ||
        height_ > shape.height - y_) {
      return cc.Fail("crop rectangle is outside the source image");
    }
    std::vector<uint8_t> cropped;
    if (!lmflow::detail::CropImage(
            pixels.data(), shape.width, shape.height, shape.channels,
            static_cast<int>(x_), static_cast<int>(y_),
            static_cast<int>(width_), static_cast<int>(height_), &cropped,
            &error)) {
      return cc.Fail(("CropKernel: " + error).c_str());
    }
    lmflow::detail::ImageShape output_shape{
        static_cast<int>(width_), static_cast<int>(height_), shape.channels};
    LMFlowBuffer output{};
    lmflow::Packet result =
        lmflow::detail::NewImagePacket(output_shape, &output);
    if (result.IsEmpty())
      return cc.Fail(lmflow_last_error());
    std::memcpy(output.data, cropped.data(), cropped.size());
    cc.CounterAdd("images_cropped");
    cc.Emit(0, std::move(result).At(cc.InputTimestamp()));
    return lmflow::Status::Ok();
  }

private:
  lmflow::Status LoadOptions(lmflow::Context &cc) {
    int64_t next_width = 0;
    int64_t next_height = 0;
    LMFLOW_RET_CHECK_MSG(
        cc, cc.RequireOption("width", &next_width) == LMFLOW_OK,
        "options.width missing or type mismatch (required option)");
    LMFLOW_RET_CHECK_MSG(
        cc, cc.RequireOption("height", &next_height) == LMFLOW_OK,
        "options.height missing or type mismatch (required option)");
    const int64_t next_x = cc.OptionI64("x", 0);
    const int64_t next_y = cc.OptionI64("y", 0);
    if (next_x < 0 || next_y < 0 || next_width <= 0 || next_height <= 0) {
      return cc.Fail(
          "crop x/y must be non-negative and width/height must be positive");
    }
    x_ = next_x;
    y_ = next_y;
    width_ = next_width;
    height_ = next_height;
    return lmflow::Status::Ok();
  }

  int64_t x_ = 0;
  int64_t y_ = 0;
  int64_t width_ = 0;
  int64_t height_ = 0;
};
} // namespace

namespace {
lmflow::KernelRegistration<CropKernel> g_register_CropKernel("CropKernel");
}  // namespace
