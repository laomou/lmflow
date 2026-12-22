#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <vector>

#include <lmflow/flow.hpp>
#include <lmflow/mat.hpp>

#include "image_kernel.hpp"

namespace lmflow_image {
LMFLOW_REGISTER_KERNEL_AS(LetterboxResizeKernel, "LetterboxResize");
LMFLOW_REGISTER_KERNEL_AS(ImageToTensorKernel, "ImageToTensor");
}  // namespace lmflow_image

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": "   \
                << #cond << "\n";                                              \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

namespace {

lmflow::Packet MakeHwc(int64_t height, int64_t width, int64_t channels,
                       const std::vector<uint8_t>& pixels) {
  const int64_t shape[3] = {height, width, channels};
  CHECK(pixels.size() == static_cast<size_t>(height * width * channels));
  lmflow::Mat mat = lmflow::Mat::New(3, shape, LMFLOW_DTYPE_U8);
  lmflow::MutableMatView view = mat.MutableView();
  CHECK(view.data() != nullptr);
  std::memcpy(view.data(), pixels.data(), pixels.size());
  return mat.ToPacket();
}

lmflow::Packet MakeF32Hwc() {
  const int64_t shape[3] = {1, 1, 3};
  lmflow::Mat mat = lmflow::Mat::New(3, shape, LMFLOW_DTYPE_F32);
  lmflow::MutableMatView view = mat.MutableView();
  CHECK(view.data() != nullptr);
  std::memset(view.data(), 0, 3 * sizeof(float));
  return mat.ToPacket();
}

lmflow::Packet MakeHw() {
  const int64_t shape[2] = {1, 1};
  lmflow::Mat mat = lmflow::Mat::New(2, shape, LMFLOW_DTYPE_U8);
  lmflow::MutableMatView view = mat.MutableView();
  CHECK(view.data() != nullptr);
  *static_cast<uint8_t*>(view.data()) = 0;
  return mat.ToPacket();
}

const uint8_t* Pixel(const LMFlowBuffer& buffer, int64_t y, int64_t x) {
  return static_cast<const uint8_t*>(buffer.data) + y * buffer.strides[0] +
         x * buffer.strides[1];
}

const float* TensorElement(const LMFlowBuffer& buffer, int64_t index) {
  return static_cast<const float*>(buffer.data) + index;
}

void CheckShape(const LMFlowBuffer& buffer, std::initializer_list<int64_t> shape) {
  CHECK(buffer.ndim == static_cast<int32_t>(shape.size()));
  int64_t index = 0;
  for (int64_t dimension : shape) {
    CHECK(buffer.shape[index++] == dimension);
  }
}

void CheckNear(float actual, double expected) {
  CHECK(std::fabs(static_cast<double>(actual) - expected) < 1e-6);
}

void ExpectProcessFailure(const char* kernel, const char* options,
                          lmflow::Packet input) {
  lmflow::KernelRunner runner(kernel, 1, 1);
  CHECK(runner.set_options_json(options).ok());
  CHECK(runner.initialize().ok());
  CHECK(runner.begin_run().ok());
  CHECK(runner.add_input(0, std::move(input)).ok());
  CHECK(!runner.process(0).ok());
  CHECK(runner.end_run(LMFLOW_TERMINATION_ERROR, "invalid image input").ok());
  CHECK(runner.shutdown().ok());
}

void ExpectInitializeFailure(const char* kernel, const char* options) {
  lmflow::KernelRunner runner(kernel, 1, 1);
  CHECK(runner.set_options_json(options).ok());
  CHECK(!runner.initialize().ok());
  CHECK(runner.shutdown().ok());
}

void TestLetterboxAspectRatioPaddingMetadataAndReset() {
  std::vector<uint8_t> pixels;
  for (int64_t y = 0; y < 2; ++y) {
    for (int64_t x = 0; x < 4; ++x) {
      pixels.push_back(static_cast<uint8_t>(10 * x + y));
      pixels.push_back(static_cast<uint8_t>(50 + 10 * x + y));
      pixels.push_back(static_cast<uint8_t>(100 + 10 * x + y));
    }
  }

  lmflow::KernelRunner runner("LetterboxResize", 1, 1);
  CHECK(runner.set_options_json(R"({"width":4,"height":4,"pad_value":7})").ok());
  CHECK(runner.initialize().ok());

  for (int64_t run = 0; run < 2; ++run) {
    CHECK(runner.begin_run().ok());
    CHECK(runner.add_input(0, MakeHwc(2, 4, 3, pixels)).ok());
    CHECK(runner.process(42 + run).ok());
    auto output = runner.try_next(0);
    CHECK(output.has_value());
    CHECK(output->Timestamp() == 42 + run);

    LMFlowBuffer buffer{};
    CHECK(output->AsBuffer(&buffer));
    CheckShape(buffer, {4, 4, 3});
    CHECK(buffer.dtype == LMFLOW_DTYPE_U8);
    CHECK(buffer.device == LMFLOW_DEVICE_CPU);

    double scale = 0.0;
    int64_t scaled_width = 0;
    int64_t scaled_height = 0;
    int64_t pad_left = -1;
    int64_t pad_top = -1;
    int64_t pad_right = -1;
    int64_t pad_bottom = -1;
    CHECK(output->Metadata("scale", &scale));
    CHECK(output->Metadata("scaled_width", &scaled_width));
    CHECK(output->Metadata("scaled_height", &scaled_height));
    CHECK(output->Metadata("pad_left", &pad_left));
    CHECK(output->Metadata("pad_top", &pad_top));
    CHECK(output->Metadata("pad_right", &pad_right));
    CHECK(output->Metadata("pad_bottom", &pad_bottom));
    CheckNear(static_cast<float>(scale), 1.0);
    CHECK(scaled_width == 4);
    CHECK(scaled_height == 2);
    CHECK(pad_left == 0 && pad_right == 0);
    CHECK(pad_top == 1 && pad_bottom == 1);

    for (int64_t x = 0; x < 4; ++x) {
      for (int64_t channel = 0; channel < 3; ++channel) {
        CHECK(Pixel(buffer, 0, x)[channel] == 7);
        CHECK(Pixel(buffer, 3, x)[channel] == 7);
      }
    }
    for (int64_t y = 0; y < 2; ++y) {
      for (int64_t x = 0; x < 4; ++x) {
        for (int64_t channel = 0; channel < 3; ++channel) {
          const uint8_t expected =
              static_cast<uint8_t>(channel * 50 + 10 * x + y);
          CHECK(Pixel(buffer, y + 1, x)[channel] == expected);
        }
      }
    }
    CHECK(runner.end_run().ok());
  }

  CHECK(runner.shutdown().ok());
  CHECK(runner.shutdown().ok());
}

void TestLetterboxDownsampleAndMetadataOff() {
  lmflow::KernelRunner runner("LetterboxResize", 1, 1);
  CHECK(runner.set_options_json(
            R"({"width":1,"height":1,"emit_metadata":false})").ok());
  CHECK(runner.initialize().ok());
  CHECK(runner.begin_run().ok());
  CHECK(runner.add_input(0, MakeHwc(2, 2, 1, {0, 100, 200, 255})).ok());
  CHECK(runner.process(0).ok());
  auto output = runner.try_next(0);
  CHECK(output.has_value());
  LMFlowBuffer buffer{};
  CHECK(output->AsBuffer(&buffer));
  CheckShape(buffer, {1, 1, 1});
  CHECK(Pixel(buffer, 0, 0)[0] == 139);
  CHECK(!output->HasMetadata("scale"));
  CHECK(runner.end_run().ok());
  CHECK(runner.shutdown().ok());
}

void TestTensorDefaultNchw() {
  lmflow::KernelRunner runner("ImageToTensor", 1, 1);
  CHECK(runner.set_options_json("{}").ok());
  CHECK(runner.initialize().ok());
  CHECK(runner.begin_run().ok());
  CHECK(runner.add_input(0, MakeHwc(1, 2, 3, {10, 20, 30, 40, 50, 60})).ok());
  CHECK(runner.process(9).ok());
  auto output = runner.try_next(0);
  CHECK(output.has_value());
  CHECK(output->Timestamp() == 9);
  LMFlowBuffer buffer{};
  CHECK(output->AsBuffer(&buffer));
  CheckShape(buffer, {3, 1, 2});
  CHECK(buffer.dtype == LMFLOW_DTYPE_F32);
  const float expected[6] = {10, 40, 20, 50, 30, 60};
  for (int64_t index = 0; index < 6; ++index) {
    CheckNear(*TensorElement(buffer, index), expected[index]);
  }
  CHECK(runner.end_run().ok());
  CHECK(runner.shutdown().ok());
}

void TestTensorNhwcNormalizationBgrAndReset() {
  lmflow::KernelRunner runner("ImageToTensor", 1, 1);
  CHECK(runner.set_options_json(
            R"({"layout":"nhwc","mean":[1,2,3],"std":[3,2,1],"bgr_to_rgb":true})").ok());
  CHECK(runner.initialize().ok());

  for (int64_t run = 0; run < 2; ++run) {
    CHECK(runner.begin_run().ok());
    CHECK(runner.add_input(0, MakeHwc(1, 2, 3, {10, 20, 30, 40, 50, 60})).ok());
    CHECK(runner.process(run).ok());
    auto output = runner.try_next(0);
    CHECK(output.has_value());
    LMFlowBuffer buffer{};
    CHECK(output->AsBuffer(&buffer));
    CheckShape(buffer, {1, 2, 3});
    const double expected[6] = {29.0 / 3.0, 9.0, 7.0,
                                59.0 / 3.0, 24.0, 37.0};
    for (int64_t index = 0; index < 6; ++index) {
      CheckNear(*TensorElement(buffer, index), expected[index]);
    }
    CHECK(runner.end_run().ok());
  }
  CHECK(runner.shutdown().ok());
}

void TestTensorSingletonNormalizationBroadcast() {
  lmflow::KernelRunner runner("ImageToTensor", 1, 1);
  CHECK(runner.set_options_json(R"({"mean":[2],"std":[2]})").ok());
  CHECK(runner.initialize().ok());
  CHECK(runner.begin_run().ok());
  CHECK(runner.add_input(0, MakeHwc(1, 1, 3, {2, 4, 6})).ok());
  CHECK(runner.process(0).ok());
  auto output = runner.try_next(0);
  CHECK(output.has_value());
  LMFlowBuffer buffer{};
  CHECK(output->AsBuffer(&buffer));
  CheckShape(buffer, {3, 1, 1});
  CheckNear(*TensorElement(buffer, 0), 0.0);
  CheckNear(*TensorElement(buffer, 1), 1.0);
  CheckNear(*TensorElement(buffer, 2), 2.0);
  CHECK(runner.end_run().ok());
  CHECK(runner.shutdown().ok());
}

void TestTensorNonContiguousInput() {
  auto* storage = new uint8_t[31]{};
  const uint8_t values[12] = {1, 2, 3, 4, 5, 6,
                              7, 8, 9, 10, 11, 12};
  for (int64_t y = 0; y < 2; ++y) {
    for (int64_t x = 0; x < 2; ++x) {
      for (int64_t channel = 0; channel < 3; ++channel) {
        storage[y * 16 + x * 10 + channel * 2] =
            values[(y * 2 + x) * 3 + channel];
      }
    }
  }
  LMFlowBuffer descriptor{};
  descriptor.data = storage;
  descriptor.shape[0] = 2;
  descriptor.shape[1] = 2;
  descriptor.shape[2] = 3;
  descriptor.strides[0] = 16;
  descriptor.strides[1] = 10;
  descriptor.strides[2] = 2;
  descriptor.ndim = 3;
  descriptor.dtype = LMFLOW_DTYPE_U8;
  descriptor.device = LMFLOW_DEVICE_CPU;
  lmflow::Packet packet = lmflow::Packet::AdoptBuffer(
      descriptor, [](void* user_data) { delete[] static_cast<uint8_t*>(user_data); },
      storage);
  CHECK(!packet.IsEmpty());
  lmflow::KernelRunner runner("ImageToTensor", 1, 1);
  CHECK(runner.set_options_json(R"({"layout":"NHWC"})").ok());
  CHECK(runner.initialize().ok());
  CHECK(runner.begin_run().ok());
  CHECK(runner.add_input(0, std::move(packet)).ok());
  CHECK(runner.process(0).ok());
  auto output = runner.try_next(0);
  CHECK(output.has_value());
  LMFlowBuffer buffer{};
  CHECK(output->AsBuffer(&buffer));
  CheckShape(buffer, {2, 2, 3});
  for (int64_t index = 0; index < 12; ++index) {
    CheckNear(*TensorElement(buffer, index), values[index]);
  }
  CHECK(runner.end_run().ok());
  CHECK(runner.shutdown().ok());
}

void TestOptionAndPayloadValidation() {
  ExpectInitializeFailure("LetterboxResize", "{}");
  ExpectInitializeFailure("LetterboxResize", R"({"width":0,"height":4})");
  ExpectInitializeFailure("LetterboxResize", R"({"width":"4","height":4})");
  ExpectInitializeFailure("LetterboxResize",
                          R"({"width":4,"height":4,"pad_value":256})");
  ExpectInitializeFailure("LetterboxResize",
                          R"({"width":4,"height":4,"emit_metadata":"yes"})");

  ExpectInitializeFailure("ImageToTensor", R"({"layout":"HWC"})");
  ExpectInitializeFailure("ImageToTensor", R"({"layout":4})");
  ExpectInitializeFailure("ImageToTensor", R"({"std":0})");
  ExpectInitializeFailure("ImageToTensor", R"({"std":[1,0,1]})");
  ExpectInitializeFailure("ImageToTensor", R"({"mean":"bad"})");

  ExpectProcessFailure("LetterboxResize", R"({"width":2,"height":2})",
                       lmflow::Packet::FromI64(1));
  ExpectProcessFailure("ImageToTensor", "{}", lmflow::Packet::FromI64(1));
  ExpectProcessFailure("LetterboxResize", R"({"width":2,"height":2})",
                       MakeF32Hwc());
  ExpectProcessFailure("ImageToTensor", "{}", MakeF32Hwc());
  ExpectProcessFailure("LetterboxResize", R"({"width":2,"height":2})", MakeHw());
  ExpectProcessFailure("ImageToTensor", "{}", MakeHw());
  ExpectProcessFailure("ImageToTensor", R"({"mean":[1,2]})",
                       MakeHwc(1, 1, 3, {1, 2, 3}));
  ExpectProcessFailure("ImageToTensor", R"({"std":[1,2]})",
                       MakeHwc(1, 1, 3, {1, 2, 3}));
  ExpectProcessFailure("ImageToTensor", R"({"bgr_to_rgb":true})",
                       MakeHwc(1, 1, 1, {1}));

  auto* storage = new uint8_t[3]{1, 2, 3};
  LMFlowBuffer negative_stride{};
  negative_stride.data = storage;
  negative_stride.shape[0] = 1;
  negative_stride.shape[1] = 1;
  negative_stride.shape[2] = 3;
  negative_stride.strides[0] = 3;
  negative_stride.strides[1] = 3;
  negative_stride.strides[2] = -1;
  negative_stride.ndim = 3;
  negative_stride.dtype = LMFLOW_DTYPE_U8;
  negative_stride.device = LMFLOW_DEVICE_CPU;
  lmflow::Packet invalid = lmflow::Packet::AdoptBuffer(
      negative_stride,
      [](void* user_data) { delete[] static_cast<uint8_t*>(user_data); }, storage);
  CHECK(!invalid.IsEmpty());
  ExpectProcessFailure("ImageToTensor", "{}", std::move(invalid));
}

}  // namespace

int main() {
  TestLetterboxAspectRatioPaddingMetadataAndReset();
  TestLetterboxDownsampleAndMetadataOff();
  TestTensorDefaultNchw();
  TestTensorNhwcNormalizationBgrAndReset();
  TestTensorSingletonNormalizationBroadcast();
  TestTensorNonContiguousInput();
  TestOptionAndPayloadValidation();
  std::cout << "image_kernel_test: all assertions passed\n";
  return 0;
}
