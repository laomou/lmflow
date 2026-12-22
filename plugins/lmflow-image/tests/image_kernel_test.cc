#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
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

using GraphPtr = std::unique_ptr<LMFlowGraph, decltype(&lmflow_graph_free)>;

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

lmflow::Packet MakeStridedHwc(int64_t height, int64_t width, int64_t channels,
                              int64_t row_stride, int64_t col_stride, int64_t ch_stride,
                              const std::vector<uint8_t>& pixels) {
  CHECK(pixels.size() == static_cast<size_t>(height * width * channels));
  const size_t total = static_cast<size_t>((height - 1) * row_stride +
                                           (width - 1) * col_stride +
                                           (channels - 1) * ch_stride + 1);
  auto* storage = new uint8_t[total]{};
  for (int64_t y = 0; y < height; ++y) {
    for (int64_t x = 0; x < width; ++x) {
      for (int64_t c = 0; c < channels; ++c) {
        storage[y * row_stride + x * col_stride + c * ch_stride] =
            pixels[static_cast<size_t>((y * width + x) * channels + c)];
      }
    }
  }
  LMFlowBuffer descriptor{};
  descriptor.data = storage;
  descriptor.shape[0] = height;
  descriptor.shape[1] = width;
  descriptor.shape[2] = channels;
  descriptor.strides[0] = row_stride;
  descriptor.strides[1] = col_stride;
  descriptor.strides[2] = ch_stride;
  descriptor.ndim = 3;
  descriptor.dtype = LMFLOW_DTYPE_U8;
  descriptor.device = LMFLOW_DEVICE_CPU;
  lmflow::Packet packet = lmflow::Packet::AdoptBuffer(
      descriptor, [](void* user_data) { delete[] static_cast<uint8_t*>(user_data); },
      storage);
  CHECK(!packet.IsEmpty());
  return packet;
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

void TestLetterboxNonContiguousStridesAndAsymmetricPadding() {
  // 2x3 RGB image placed in a padded non-contiguous buffer, letterboxed to 3x5 ->
  // scale = 1.0, scaled_width = 3, scaled_height = 2, pad_top = 1, pad_bottom = 2.
  const std::vector<uint8_t> pixels = {
      11, 22, 33,  44, 55, 66,  77, 88, 99,
      10, 20, 30,  40, 50, 60,  70, 80, 90,
  };
  lmflow::Packet input = MakeStridedHwc(2, 3, 3, 32, 8, 2, pixels);

  lmflow::KernelRunner runner("LetterboxResize", 1, 1);
  CHECK(runner.set_options_json(R"({"width":3,"height":5,"pad_value":114})").ok());
  CHECK(runner.initialize().ok());
  CHECK(runner.begin_run().ok());
  CHECK(runner.add_input(0, std::move(input)).ok());
  CHECK(runner.process(5).ok());
  auto output = runner.try_next(0);
  CHECK(output.has_value());

  LMFlowBuffer buffer{};
  CHECK(output->AsBuffer(&buffer));
  CheckShape(buffer, {5, 3, 3});
  int64_t pad_top = -1, pad_bottom = -1, pad_left = -1, pad_right = -1;
  CHECK(output->Metadata("pad_top", &pad_top));
  CHECK(output->Metadata("pad_bottom", &pad_bottom));
  CHECK(output->Metadata("pad_left", &pad_left));
  CHECK(output->Metadata("pad_right", &pad_right));
  CHECK(pad_left == 0 && pad_right == 0);
  CHECK(pad_top == 1 && pad_bottom == 2);

  for (int64_t y : {0, 3, 4}) {
    for (int64_t x = 0; x < 3; ++x) {
      for (int64_t c = 0; c < 3; ++c) {
        CHECK(Pixel(buffer, y, x)[c] == 114);
      }
    }
  }
  for (int64_t y = 0; y < 2; ++y) {
    for (int64_t x = 0; x < 3; ++x) {
      for (int64_t c = 0; c < 3; ++c) {
        CHECK(Pixel(buffer, y + 1, x)[c] == pixels[static_cast<size_t>((y * 3 + x) * 3 + c)]);
      }
    }
  }
  CHECK(runner.end_run().ok());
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

void TestTensorDefaultNchwAndMetadataForwarding() {
  lmflow::Packet input = MakeHwc(1, 2, 3, {10, 20, 30, 40, 50, 60});
  CHECK(input.SetMetadata("scale", 0.5) == LMFLOW_OK);
  CHECK(input.SetMetadata("pad_left", static_cast<int64_t>(8)) == LMFLOW_OK);
  CHECK(input.SetMetadata("is_keyframe", true) == LMFLOW_OK);
  CHECK(input.SetMetadata("camera", "front") == LMFLOW_OK);

  lmflow::KernelRunner runner("ImageToTensor", 1, 1);
  CHECK(runner.set_options_json("{}").ok());
  CHECK(runner.initialize().ok());
  CHECK(runner.begin_run().ok());
  CHECK(runner.add_input(0, std::move(input)).ok());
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
  double scale = 0.0;
  int64_t pad_left = 0;
  bool is_keyframe = false;
  const char* camera = nullptr;
  CHECK(output->Metadata("scale", &scale) && std::fabs(scale - 0.5) < 1e-9);
  CHECK(output->Metadata("pad_left", &pad_left) && pad_left == 8);
  CHECK(output->Metadata("is_keyframe", &is_keyframe) && is_keyframe);
  CHECK(output->Metadata("camera", &camera) && std::string(camera) == "front");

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
  const std::vector<uint8_t> values = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  lmflow::Packet packet = MakeStridedHwc(2, 2, 3, 16, 10, 2, values);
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
    CheckNear(*TensorElement(buffer, index), values[static_cast<size_t>(index)]);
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
  ExpectInitializeFailure("ImageToTensor", R"({"mean":["not_a_number","oops",true]})");
  ExpectInitializeFailure("ImageToTensor", R"({"mean":[1,null,3]})");
  ExpectInitializeFailure("ImageToTensor", R"({"mean":[]})");
  ExpectInitializeFailure("ImageToTensor", R"({"std":["1",1,1]})");
  ExpectInitializeFailure("ImageToTensor", R"({"std":[true]})");
  {
    lmflow::KernelRunner runner("ImageToTensor", 1, 1);
    CHECK(!runner.set_options_json(R"({"mean":[1e400]})").ok());
    CHECK(runner.shutdown().ok());
  }
  ExpectProcessFailure("ImageToTensor", R"({"mean":[1e40]})",
                       MakeHwc(1, 1, 3, {1, 2, 3}));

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

  {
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

  {
    auto* storage = new uint8_t[1]{0};
    LMFlowBuffer overflow_stride{};
    overflow_stride.data = storage;
    overflow_stride.shape[0] = 2;
    overflow_stride.shape[1] = 1;
    overflow_stride.shape[2] = 1;
    overflow_stride.strides[0] = std::numeric_limits<int64_t>::max();
    overflow_stride.strides[1] = 1;
    overflow_stride.strides[2] = 1;
    overflow_stride.ndim = 3;
    overflow_stride.dtype = LMFLOW_DTYPE_U8;
    overflow_stride.device = LMFLOW_DEVICE_CPU;
    lmflow::Packet invalid = lmflow::Packet::AdoptBuffer(
        overflow_stride,
        [](void* user_data) { delete[] static_cast<uint8_t*>(user_data); }, storage);
    CHECK(!invalid.IsEmpty());
    ExpectProcessFailure("LetterboxResize", R"({"width":2,"height":2})", std::move(invalid));
  }
}

void TestGraphChainedCountersMetadataAndReset() {
  const char* yaml = R"(
stats: full
input_ports: [raw]
output_ports: [tensor]
nodes:
  - name: resize
    kernel: LetterboxResize
    input_ports: [raw]
    output_ports: [resized]
    options:
      width: 4
      height: 4
      pad_value: 0
      emit_metadata: true
  - name: to_tensor
    kernel: ImageToTensor
    input_ports: [resized]
    output_ports: [tensor]
    options:
      layout: NCHW
      mean: [0, 0, 0]
      std: [255, 255, 255]
)";

  GraphPtr graph(lmflow_graph_new(), &lmflow_graph_free);
  CHECK(graph != nullptr);
  CHECK(lmflow_graph_init_from_yaml(graph.get(), yaml) == LMFLOW_OK);
  LMFlowPoller* poller = lmflow_graph_add_poller(graph.get(), "tensor");
  CHECK(poller != nullptr);

  const std::vector<uint8_t> frame(2 * 4 * 3, 255);
  const int counts_per_run[2] = {3, 1};
  for (int run = 0; run < 2; ++run) {
    if (run > 0) CHECK(lmflow_graph_reset(graph.get()) == LMFLOW_OK);
    CHECK(lmflow_graph_start(graph.get()) == LMFLOW_OK);
    LMFlowInput* input = lmflow_graph_input(graph.get(), "raw");
    CHECK(input != nullptr);
    for (int i = 0; i < counts_per_run[run]; ++i) {
      lmflow::Packet pkt = MakeHwc(2, 4, 3, frame).At(i);
      CHECK(lmflow_input_send(input, pkt.release()) == LMFLOW_OK);
    }
    lmflow_input_free(input);
    lmflow_graph_close_all_inputs(graph.get());

    int received = 0;
    while (true) {
      LMFlowPacket out_raw{};
      const LMFlowStatus st = lmflow_poller_next_status(poller, &out_raw);
      if (st == LMFLOW_ERR_CLOSED) break;
      CHECK(st == LMFLOW_OK);
      lmflow::Packet out = lmflow::Packet::Adopt(out_raw);
      int64_t pad_top = -1;
      CHECK(out.Metadata("pad_top", &pad_top) && pad_top == 1);
      ++received;
    }
    CHECK(lmflow_graph_wait_done(graph.get()) == LMFLOW_OK);
    CHECK(received == counts_per_run[run]);
    CHECK(lmflow_graph_counter_value(graph.get(), "letterbox.images_processed") ==
          counts_per_run[run]);
    CHECK(lmflow_graph_counter_value(graph.get(), "image_to_tensor.images_processed") ==
          counts_per_run[run]);
  }
  lmflow_poller_free(poller);
}

}  // namespace

int main() {
  TestLetterboxAspectRatioPaddingMetadataAndReset();
  TestLetterboxNonContiguousStridesAndAsymmetricPadding();
  TestLetterboxDownsampleAndMetadataOff();
  TestTensorDefaultNchwAndMetadataForwarding();
  TestTensorNhwcNormalizationBgrAndReset();
  TestTensorSingletonNormalizationBroadcast();
  TestTensorNonContiguousInput();
  TestOptionAndPayloadValidation();
  TestGraphChainedCountersMetadataAndReset();
  std::cout << "image_kernel_test: all assertions passed\n";
  return 0;
}
