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
#include "matting_kernels.hpp"

namespace lmflow_image {
LMFLOW_REGISTER_KERNEL_AS(LetterboxResizeKernel, "LetterboxResize");
LMFLOW_REGISTER_KERNEL_AS(UnletterboxKernel, "Unletterbox");
LMFLOW_REGISTER_KERNEL_AS(ImageToTensorKernel, "ImageToTensor");
LMFLOW_REGISTER_KERNEL_AS(GuidedFilterKernel, "GuidedFilter");
LMFLOW_REGISTER_KERNEL_AS(GaussianBlurKernel, "GaussianBlur");
LMFLOW_REGISTER_KERNEL_AS(AlphaComposeKernel, "AlphaCompose");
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
    lmflow::Packet in_pkt = MakeHwc(2, 4, 3, pixels);
    CHECK(in_pkt.SetMetadata("camera", "front") == LMFLOW_OK);
    CHECK(runner.add_input(0, std::move(in_pkt)).ok());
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
    int64_t orig_width = 0;
    int64_t orig_height = 0;
    int64_t scaled_width = 0;
    int64_t scaled_height = 0;
    int64_t pad_left = -1;
    int64_t pad_top = -1;
    int64_t pad_right = -1;
    int64_t pad_bottom = -1;
    const char* camera = nullptr;
    CHECK(output->Metadata("orig_width", &orig_width));
    CHECK(output->Metadata("orig_height", &orig_height));
    CHECK(output->Metadata("scale", &scale));
    CHECK(output->Metadata("scaled_width", &scaled_width));
    CHECK(output->Metadata("scaled_height", &scaled_height));
    CHECK(output->Metadata("pad_left", &pad_left));
    CHECK(output->Metadata("pad_top", &pad_top));
    CHECK(output->Metadata("pad_right", &pad_right));
    CHECK(output->Metadata("pad_bottom", &pad_bottom));
    CHECK(output->Metadata("camera", &camera) && std::string(camera) == "front");
    CHECK(orig_width == 4 && orig_height == 2);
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


lmflow::Packet MakeF32Plane(int64_t height, int64_t width, int32_t ndim,
                            const std::vector<float>& values) {
  const int64_t shape[3] = {height, width, 1};
  CHECK(ndim == 2 || ndim == 3);
  CHECK(values.size() == static_cast<size_t>(height * width));
  lmflow::Mat mat = lmflow::Mat::New(ndim, shape, LMFLOW_DTYPE_F32);
  lmflow::MutableMatView view = mat.MutableView();
  CHECK(view.data() != nullptr);
  std::memcpy(view.data(), values.data(), values.size() * sizeof(float));
  return mat.ToPacket();
}

lmflow::Packet MakeU8Plane(int64_t height, int64_t width, int32_t ndim,
                           const std::vector<uint8_t>& values) {
  const int64_t shape[3] = {height, width, 1};
  CHECK(ndim == 2 || ndim == 3);
  CHECK(values.size() == static_cast<size_t>(height * width));
  lmflow::Mat mat = lmflow::Mat::New(ndim, shape, LMFLOW_DTYPE_U8);
  lmflow::MutableMatView view = mat.MutableView();
  CHECK(view.data() != nullptr);
  std::memcpy(view.data(), values.data(), values.size());
  return mat.ToPacket();
}

void ExpectInitializeFailureN(const char* kernel, size_t num_inputs, const char* options) {
  lmflow::KernelRunner runner(kernel, num_inputs, 1);
  CHECK(runner.set_options_json(options).ok());
  CHECK(!runner.initialize().ok());
  CHECK(runner.shutdown().ok());
}

void ExpectProcessFailure2(const char* kernel, const char* options,
                           lmflow::Packet in0, lmflow::Packet in1) {
  lmflow::KernelRunner runner(kernel, 2, 1);
  CHECK(runner.set_options_json(options).ok());
  CHECK(runner.initialize().ok());
  CHECK(runner.begin_run().ok());
  CHECK(runner.add_input(0, std::move(in0)).ok());
  CHECK(runner.add_input(1, std::move(in1)).ok());
  CHECK(!runner.process(0).ok());
  CHECK(runner.end_run(LMFLOW_TERMINATION_ERROR, "invalid matting input").ok());
  CHECK(runner.shutdown().ok());
}

// Brute-force edge-clamped 2D box mean used as an independent oracle for BoxMean.
std::vector<double> NaiveBoxMean(const std::vector<double>& src, int64_t h, int64_t w, int64_t r) {
  std::vector<double> out(static_cast<size_t>(h * w), 0.0);
  const double inv = 1.0 / static_cast<double>((2 * r + 1) * (2 * r + 1));
  for (int64_t y = 0; y < h; ++y) {
    for (int64_t x = 0; x < w; ++x) {
      double sum = 0.0;
      for (int64_t dy = -r; dy <= r; ++dy) {
        const int64_t sy = std::clamp<int64_t>(y + dy, 0, h - 1);
        for (int64_t dx = -r; dx <= r; ++dx) {
          const int64_t sx = std::clamp<int64_t>(x + dx, 0, w - 1);
          sum += src[static_cast<size_t>(sy * w + sx)];
        }
      }
      out[static_cast<size_t>(y * w + x)] = sum * inv;
    }
  }
  return out;
}

void TestGuidedFilterFull3x3ColorCovarianceOnCorrelatedRamp() {
  // Correlated RGB ramp (R == G == B): a buggy 3x1D diagonal approximation overshoots by ~3x
  // (max error ~0.25 on a 4-px soft hair ramp). Full 3x3 covariance solve preserves it within < 0.005.
  constexpr int64_t H = 16;
  constexpr int64_t W = 24;
  std::vector<uint8_t> guide_rgb(static_cast<size_t>(H * W * 3), 0);
  std::vector<float> mask_f32(static_cast<size_t>(H * W), 0.0f);
  for (int64_t y = 0; y < H; ++y) {
    for (int64_t x = 0; x < W; ++x) {
      double t = 0.0;
      if (x <= 9) {
        t = 0.0;
      } else if (x >= 14) {
        t = 1.0;
      } else {
        t = static_cast<double>(x - 10) / 4.0;  // 0.0, 0.25, 0.5, 0.75
      }
      const uint8_t v = static_cast<uint8_t>(std::round(t * 255.0));
      const size_t idx = static_cast<size_t>(y * W + x);
      guide_rgb[idx * 3 + 0] = v;
      guide_rgb[idx * 3 + 1] = v;
      guide_rgb[idx * 3 + 2] = v;
      mask_f32[idx] = static_cast<float>(v) / 255.0f;
    }
  }

  lmflow::KernelRunner runner("GuidedFilter", 2, 1);
  CHECK(runner.set_options_json(R"({"radius":2,"eps":0.0001,"output_dtype":"f32"})").ok());
  CHECK(runner.initialize().ok());
  CHECK(runner.begin_run().ok());
  CHECK(runner.add_input(0, MakeHwc(H, W, 3, guide_rgb)).ok());
  CHECK(runner.add_input(1, MakeF32Plane(H, W, 2, mask_f32)).ok());
  CHECK(runner.process(10).ok());

  auto output = runner.try_next(0);
  CHECK(output.has_value());
  LMFlowBuffer out_buf{};
  CHECK(output->AsBuffer(&out_buf));
  CheckShape(out_buf, {H, W});
  CHECK(out_buf.dtype == LMFLOW_DTYPE_F32);

  double max_err = 0.0;
  for (int64_t i = 0; i < H * W; ++i) {
    const double err = std::fabs(static_cast<double>(*TensorElement(out_buf, i)) -
                                 static_cast<double>(mask_f32[static_cast<size_t>(i)]));
    if (err > max_err) max_err = err;
  }
  CHECK(max_err < 0.005);
  CHECK(runner.end_run().ok());
  CHECK(runner.shutdown().ok());

  // Also test fast guided filter (subsample=2) + U8 output conversion.
  lmflow::KernelRunner fast_runner("GuidedFilter", 2, 1);
  CHECK(fast_runner.set_options_json(
            R"({"radius":4,"eps":0.001,"subsample":2,"output_dtype":"u8"})").ok());
  CHECK(fast_runner.initialize().ok());
  CHECK(fast_runner.begin_run().ok());
  CHECK(fast_runner.add_input(0, MakeHwc(H, W, 3, guide_rgb)).ok());
  CHECK(fast_runner.add_input(1, MakeF32Plane(H, W, 3, mask_f32)).ok());
  CHECK(fast_runner.process(11).ok());
  auto fast_out = fast_runner.try_next(0);
  CHECK(fast_out.has_value());
  LMFlowBuffer fast_buf{};
  CHECK(fast_out->AsBuffer(&fast_buf));
  CheckShape(fast_buf, {H, W, 1});
  CHECK(fast_buf.dtype == LMFLOW_DTYPE_U8);
  CHECK(Pixel(fast_buf, 8, 2)[0] <= 2);
  CHECK(Pixel(fast_buf, 8, 21)[0] >= 253);
  CHECK(fast_runner.end_run().ok());
  CHECK(fast_runner.shutdown().ok());
}

void TestGuidedFilterGrayscaleOracleAutoResizeRgbaGuideAndStrides() {
  constexpr int64_t H = 6;
  constexpr int64_t W = 7;
  constexpr int64_t R = 2;
  constexpr double kEps = 0.01;
  std::vector<uint8_t> g_u8(static_cast<size_t>(H * W));
  std::vector<float> p_f32(static_cast<size_t>(H * W));
  std::vector<double> g_d(static_cast<size_t>(H * W));
  std::vector<double> p_d(static_cast<size_t>(H * W));
  for (int64_t y = 0; y < H; ++y) {
    for (int64_t x = 0; x < W; ++x) {
      const size_t idx = static_cast<size_t>(y * W + x);
      g_u8[idx] = static_cast<uint8_t>((y * 37 + x * 23) % 256);
      p_f32[idx] = static_cast<float>((y * 19 + x * 31) % 100) / 100.0f;
      g_d[idx] = static_cast<double>(g_u8[idx]) / 255.0;
      p_d[idx] = static_cast<double>(p_f32[idx]);
    }
  }

  // Independent brute-force grayscale guided filter oracle.
  const auto mean_i = NaiveBoxMean(g_d, H, W, R);
  const auto mean_p = NaiveBoxMean(p_d, H, W, R);
  std::vector<double> ii(H * W), ip(H * W);
  for (size_t k = 0; k < static_cast<size_t>(H * W); ++k) {
    ii[k] = g_d[k] * g_d[k];
    ip[k] = g_d[k] * p_d[k];
  }
  const auto mean_ii = NaiveBoxMean(ii, H, W, R);
  const auto mean_ip = NaiveBoxMean(ip, H, W, R);
  std::vector<double> a(H * W), b(H * W);
  for (size_t k = 0; k < static_cast<size_t>(H * W); ++k) {
    const double var_i = std::max(0.0, mean_ii[k] - mean_i[k] * mean_i[k]);
    const double cov_ip = mean_ip[k] - mean_i[k] * mean_p[k];
    a[k] = cov_ip / (var_i + kEps);
    b[k] = mean_p[k] - a[k] * mean_i[k];
  }
  const auto mean_a = NaiveBoxMean(a, H, W, R);
  const auto mean_b = NaiveBoxMean(b, H, W, R);

  lmflow::KernelRunner runner("GuidedFilter", 2, 1);
  CHECK(runner.set_options_json(R"({"radius":2,"eps":0.01,"output_dtype":"f32"})").ok());
  CHECK(runner.initialize().ok());
  CHECK(runner.begin_run().ok());
  // Use non-contiguous strided guide buffer.
  CHECK(runner.add_input(0, MakeStridedHwc(H, W, 1, W * 4 + 3, 4, 1, g_u8)).ok());
  CHECK(runner.add_input(1, MakeF32Plane(H, W, 2, p_f32)).ok());
  CHECK(runner.process(1).ok());
  auto out = runner.try_next(0);
  CHECK(out.has_value());
  LMFlowBuffer out_buf{};
  CHECK(out->AsBuffer(&out_buf));
  CheckShape(out_buf, {H, W});
  for (size_t k = 0; k < static_cast<size_t>(H * W); ++k) {
    const double expected = std::clamp(mean_a[k] * g_d[k] + mean_b[k], 0.0, 1.0);
    CHECK(std::fabs(static_cast<double>(*TensorElement(out_buf, static_cast<int64_t>(k))) -
                    expected) < 1e-5);
  }
  CHECK(runner.end_run().ok());
  CHECK(runner.shutdown().ok());

  // Mismatched mask auto-resize + 4-channel RGBA guide + radius=0 passthrough.
  lmflow::KernelRunner resize_runner("GuidedFilter", 2, 1);
  CHECK(resize_runner.set_options_json(R"({"radius":0,"auto_resize_mask":true})").ok());
  CHECK(resize_runner.initialize().ok());
  CHECK(resize_runner.begin_run().ok());
  std::vector<uint8_t> rgba_guide(4 * 4 * 4, 200);
  lmflow::Packet mask_in = MakeU8Plane(2, 2, 3, {0, 255, 0, 255});
  CHECK(mask_in.SetMetadata("source_tag", "u2net") == LMFLOW_OK);
  CHECK(resize_runner.add_input(0, MakeHwc(4, 4, 4, rgba_guide)).ok());
  CHECK(resize_runner.add_input(1, std::move(mask_in)).ok());
  CHECK(resize_runner.process(2).ok());
  auto resized_out = resize_runner.try_next(0);
  CHECK(resized_out.has_value());
  LMFlowBuffer rb{};
  CHECK(resized_out->AsBuffer(&rb));
  CheckShape(rb, {4, 4, 1});
  CHECK(rb.dtype == LMFLOW_DTYPE_U8);
  CHECK(Pixel(rb, 0, 0)[0] == 0);
  CHECK(Pixel(rb, 0, 3)[0] == 255);
  const char* tag = nullptr;
  CHECK(resized_out->Metadata("source_tag", &tag) && std::string(tag) == "u2net");
  CHECK(resize_runner.end_run().ok());
  CHECK(resize_runner.shutdown().ok());
}

void TestGaussianBlurU8F32ZeroCopyAndSymmetry() {
  // 1. sigma=0 zero-copy passthrough preserving metadata & exact bytes.
  {
    lmflow::Packet in = MakeHwc(2, 3, 3, {1, 2, 3, 4, 5, 6, 7, 8, 9,
                                          10, 11, 12, 13, 14, 15, 16, 17, 18});
    CHECK(in.SetMetadata("frame_id", static_cast<int64_t>(77)) == LMFLOW_OK);
    lmflow::KernelRunner runner("GaussianBlur", 1, 1);
    CHECK(runner.set_options_json(R"({"sigma":0})").ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());
    CHECK(runner.add_input(0, std::move(in)).ok());
    CHECK(runner.process(77).ok());
    auto out = runner.try_next(0);
    CHECK(out.has_value());
    int64_t frame_id = 0;
    CHECK(out->Metadata("frame_id", &frame_id) && frame_id == 77);
    LMFlowBuffer buf{};
    CHECK(out->AsBuffer(&buf));
    CheckShape(buf, {2, 3, 3});
    CHECK(Pixel(buf, 1, 2)[2] == 18);
    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());
  }

  // 2. F32 2D impulse blur: symmetry + exact energy conservation (sum == 1.0).
  {
    constexpr int64_t N = 11;
    std::vector<float> impulse(static_cast<size_t>(N * N), 0.0f);
    impulse[5 * N + 5] = 1.0f;
    lmflow::KernelRunner runner("GaussianBlur", 1, 1);
    CHECK(runner.set_options_json(R"({"sigma":1.2})").ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());
    CHECK(runner.add_input(0, MakeF32Plane(N, N, 2, impulse)).ok());
    CHECK(runner.process(0).ok());
    auto out = runner.try_next(0);
    CHECK(out.has_value());
    LMFlowBuffer buf{};
    CHECK(out->AsBuffer(&buf));
    CheckShape(buf, {N, N});
    CHECK(buf.dtype == LMFLOW_DTYPE_F32);
    double sum = 0.0;
    for (int64_t y = 0; y < N; ++y) {
      for (int64_t x = 0; x < N; ++x) {
        const float v = *TensorElement(buf, y * N + x);
        sum += static_cast<double>(v);
        CheckNear(v, *TensorElement(buf, x * N + y));
        CheckNear(v, *TensorElement(buf, (N - 1 - y) * N + (N - 1 - x)));
      }
    }
    CHECK(std::fabs(sum - 1.0) < 1e-5);
    CHECK(*TensorElement(buf, 5 * N + 5) > *TensorElement(buf, 5 * N + 6));
    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());
  }

  // 3. Strided U8 3D constant image stays exactly constant after GaussianBlur.
  {
    std::vector<uint8_t> solid(4 * 5 * 3, 123);
    lmflow::KernelRunner runner("GaussianBlur", 1, 1);
    CHECK(runner.set_options_json(R"({"sigma":1.5,"kernel_radius":3})").ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());
    CHECK(runner.add_input(0, MakeStridedHwc(4, 5, 3, 40, 6, 2, solid)).ok());
    CHECK(runner.process(0).ok());
    auto out = runner.try_next(0);
    CHECK(out.has_value());
    LMFlowBuffer buf{};
    CHECK(out->AsBuffer(&buf));
    CheckShape(buf, {4, 5, 3});
    for (int64_t y = 0; y < 4; ++y) {
      for (int64_t x = 0; x < 5; ++x) {
        for (int64_t c = 0; c < 3; ++c) {
          CHECK(Pixel(buf, y, x)[c] == 123);
        }
      }
    }
    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());
  }
}

void TestAlphaComposeModes() {
  // 1. 1-input black silhouette RGBA mode + custom fill_color + invert + threshold + premultiply.
  {
    lmflow::KernelRunner runner("AlphaCompose", 1, 1);
    CHECK(runner.set_options_json(R"({"fill_color":[10,20,30]})").ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());
    CHECK(runner.add_input(0, MakeU8Plane(1, 3, 2, {0, 128, 255})).ok());
    CHECK(runner.process(1).ok());
    auto out = runner.try_next(0);
    CHECK(out.has_value());
    LMFlowBuffer buf{};
    CHECK(out->AsBuffer(&buf));
    CheckShape(buf, {1, 3, 4});
    CHECK(Pixel(buf, 0, 0)[0] == 10 && Pixel(buf, 0, 0)[1] == 20 &&
          Pixel(buf, 0, 0)[2] == 30 && Pixel(buf, 0, 0)[3] == 0);
    CHECK(Pixel(buf, 0, 1)[3] == 128);
    CHECK(Pixel(buf, 0, 2)[3] == 255);
    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());
  }

  // 2. 1-input invert + threshold + premultiply.
  {
    lmflow::KernelRunner runner("AlphaCompose", 1, 1);
    CHECK(runner.set_options_json(
              R"({"fill_color":[100,200,50],"invert":true,"threshold":0.5,"premultiply":true})").ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());
    CHECK(runner.add_input(0, MakeF32Plane(1, 2, 2, {0.2f, 0.8f})).ok());
    CHECK(runner.process(2).ok());
    auto out = runner.try_next(0);
    CHECK(out.has_value());
    LMFlowBuffer buf{};
    CHECK(out->AsBuffer(&buf));
    CheckShape(buf, {1, 2, 4});
    // 0.2 -> invert 0.8 >= 0.5 -> alpha 1.0 -> premul RGB=(100,200,50), A=255
    CHECK(Pixel(buf, 0, 0)[0] == 100 && Pixel(buf, 0, 0)[1] == 200 &&
          Pixel(buf, 0, 0)[2] == 50 && Pixel(buf, 0, 0)[3] == 255);
    // 0.8 -> invert 0.2 < 0.5 -> alpha 0.0 -> premul RGB=(0,0,0), A=0
    CHECK(Pixel(buf, 0, 1)[0] == 0 && Pixel(buf, 0, 1)[1] == 0 &&
          Pixel(buf, 0, 1)[2] == 0 && Pixel(buf, 0, 1)[3] == 0);
    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());
  }

  // 3. 2-input RGBA image cutout with preserve_input_alpha=true.
  {
    lmflow::KernelRunner runner("AlphaCompose", 2, 1);
    CHECK(runner.set_options_json(R"({"preserve_input_alpha":true})").ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());
    // Two RGBA pixels: first has src alpha 0, second has src alpha 128.
    CHECK(runner.add_input(0, MakeHwc(1, 2, 4, {200, 100, 50, 0,  200, 100, 50, 128})).ok());
    CHECK(runner.add_input(1, MakeU8Plane(1, 2, 2, {255, 255})).ok());
    CHECK(runner.process(3).ok());
    auto out = runner.try_next(0);
    CHECK(out.has_value());
    LMFlowBuffer buf{};
    CHECK(out->AsBuffer(&buf));
    CheckShape(buf, {1, 2, 4});
    CHECK(Pixel(buf, 0, 0)[3] == 0);
    CHECK(Pixel(buf, 0, 1)[0] == 200 && Pixel(buf, 0, 1)[1] == 100 &&
          Pixel(buf, 0, 1)[2] == 50 && Pixel(buf, 0, 1)[3] == 128);
    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());
  }

  // 4. 2-input RGB solid background replacement (emits 3-channel RGB).
  {
    lmflow::KernelRunner runner("AlphaCompose", 2, 1);
    CHECK(runner.set_options_json(R"({"background_color":[0,255,0]})").ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());
    CHECK(runner.add_input(0, MakeHwc(1, 2, 3, {200, 0, 100,  200, 0, 100})).ok());
    CHECK(runner.add_input(1, MakeF32Plane(1, 2, 2, {0.5f, 0.0f})).ok());
    CHECK(runner.process(4).ok());
    auto out = runner.try_next(0);
    CHECK(out.has_value());
    LMFlowBuffer buf{};
    CHECK(out->AsBuffer(&buf));
    CheckShape(buf, {1, 2, 3});
    CHECK(Pixel(buf, 0, 0)[0] == 100 && Pixel(buf, 0, 0)[1] == 128 && Pixel(buf, 0, 0)[2] == 50);
    CHECK(Pixel(buf, 0, 1)[0] == 0 && Pixel(buf, 0, 1)[1] == 255 && Pixel(buf, 0, 1)[2] == 0);
    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());
  }
}

void TestMattingOptionAndPayloadValidation() {
  // GuidedFilter invalid options.
  ExpectInitializeFailureN("GuidedFilter", 2, R"({"radius":-1})");
  ExpectInitializeFailureN("GuidedFilter", 2, R"({"eps":0})");
  ExpectInitializeFailureN("GuidedFilter", 2, R"({"eps":-0.001})");
  ExpectInitializeFailureN("GuidedFilter", 2, R"({"eps":"0.001"})");
  ExpectInitializeFailureN("GuidedFilter", 2, R"({"eps":[0.001]})");
  ExpectInitializeFailureN("GuidedFilter", 2, R"({"subsample":0})");
  ExpectInitializeFailureN("GuidedFilter", 2, R"({"output_dtype":"i16"})");

  // GaussianBlur invalid options.
  ExpectInitializeFailureN("GaussianBlur", 1, R"({"sigma":-0.1})");
  ExpectInitializeFailureN("GaussianBlur", 1, R"({"sigma":"1.0"})");
  ExpectInitializeFailureN("GaussianBlur", 1, R"({"kernel_radius":-1})");

  // AlphaCompose invalid options.
  ExpectInitializeFailureN("AlphaCompose", 1, R"({"fill_color":[0,0]})");
  ExpectInitializeFailureN("AlphaCompose", 1, R"({"fill_color":[256,0,0]})");
  ExpectInitializeFailureN("AlphaCompose", 1, R"({"fill_color":[0.5,0,0]})");
  ExpectInitializeFailureN("AlphaCompose", 1, R"({"fill_color":["0",0,0]})");
  ExpectInitializeFailureN("AlphaCompose", 1, R"({"background_color":[-1,0,0]})");
  ExpectInitializeFailureN("AlphaCompose", 1, R"({"threshold":-0.1})");
  ExpectInitializeFailureN("AlphaCompose", 1, R"({"threshold":1.1})");
  ExpectInitializeFailureN("AlphaCompose", 1, R"({"invert":"yes"})");

  // Non-finite F32 mask rejected by all three matting kernels.
  const float nan_val = std::numeric_limits<float>::quiet_NaN();
  const float inf_val = std::numeric_limits<float>::infinity();
  ExpectProcessFailure2("GuidedFilter", "{}", MakeHwc(2, 2, 3, std::vector<uint8_t>(12, 100)),
                        MakeF32Plane(2, 2, 2, {0.5f, nan_val, 0.5f, 0.5f}));
  ExpectProcessFailure("GaussianBlur", R"({"sigma":0})",
                       MakeF32Plane(2, 2, 2, {0.5f, inf_val, 0.5f, 0.5f}));
  ExpectProcessFailure("GaussianBlur", R"({"sigma":1.0})",
                       MakeF32Plane(2, 2, 2, {0.5f, nan_val, 0.5f, 0.5f}));
  ExpectProcessFailure("AlphaCompose", "{}",
                       MakeF32Plane(2, 2, 2, {0.5f, nan_val, 0.5f, 0.5f}));

  // Mismatched shapes with auto_resize_mask=false and unsupported 2-channel guide.
  ExpectProcessFailure2("GuidedFilter", R"({"auto_resize_mask":false})",
                        MakeHwc(4, 4, 3, std::vector<uint8_t>(48, 0)),
                        MakeU8Plane(2, 2, 2, {0, 0, 0, 0}));
  ExpectProcessFailure2("GuidedFilter", "{}",
                        MakeHwc(2, 2, 2, std::vector<uint8_t>(8, 0)),
                        MakeU8Plane(2, 2, 2, {0, 0, 0, 0}));
  ExpectProcessFailure2("AlphaCompose", R"({"auto_resize_mask":false})",
                        MakeHwc(4, 4, 3, std::vector<uint8_t>(48, 0)),
                        MakeU8Plane(2, 2, 2, {0, 0, 0, 0}));
}

void TestGraphSilhouettePipelineCountersAndReset() {
  const char* yaml = R"(
stats: full
input_ports: [guide, coarse_mask]
output_ports: [silhouette]
nodes:
  - name: refine
    kernel: GuidedFilter
    input_ports: [guide, coarse_mask]
    output_ports: [refined]
    options:
      radius: 2
      eps: 0.0001
      output_dtype: u8
  - name: feather
    kernel: GaussianBlur
    input_ports: [refined]
    output_ports: [feathered]
    options:
      sigma: 1.0
  - name: compose
    kernel: AlphaCompose
    input_ports: [feathered]
    output_ports: [silhouette]
    options:
      fill_color: [0, 0, 0]
)";

  GraphPtr graph(lmflow_graph_new(), &lmflow_graph_free);
  CHECK(graph != nullptr);
  CHECK(lmflow_graph_init_from_yaml(graph.get(), yaml) == LMFLOW_OK);
  LMFlowPoller* poller = lmflow_graph_add_poller(graph.get(), "silhouette");
  CHECK(poller != nullptr);

  constexpr int64_t H = 8;
  constexpr int64_t W = 8;
  std::vector<uint8_t> guide_pixels(static_cast<size_t>(H * W * 3), 0);
  std::vector<uint8_t> mask_pixels(static_cast<size_t>(H * W), 0);
  for (int64_t y = 0; y < H; ++y) {
    for (int64_t x = 4; x < W; ++x) {
      guide_pixels[static_cast<size_t>((y * W + x) * 3 + 0)] = 220;
      guide_pixels[static_cast<size_t>((y * W + x) * 3 + 1)] = 200;
      guide_pixels[static_cast<size_t>((y * W + x) * 3 + 2)] = 180;
      mask_pixels[static_cast<size_t>(y * W + x)] = 255;
    }
  }

  const int counts_per_run[2] = {2, 1};
  for (int run = 0; run < 2; ++run) {
    if (run > 0) CHECK(lmflow_graph_reset(graph.get()) == LMFLOW_OK);
    CHECK(lmflow_graph_start(graph.get()) == LMFLOW_OK);
    LMFlowInput* guide_in = lmflow_graph_input(graph.get(), "guide");
    LMFlowInput* mask_in = lmflow_graph_input(graph.get(), "coarse_mask");
    CHECK(guide_in != nullptr && mask_in != nullptr);
    for (int i = 0; i < counts_per_run[run]; ++i) {
      lmflow::Packet gp = MakeHwc(H, W, 3, guide_pixels).At(i);
      lmflow::Packet mp = MakeU8Plane(H, W, 2, mask_pixels).At(i);
      CHECK(mp.SetMetadata("model", "synthetic") == LMFLOW_OK);
      CHECK(lmflow_input_send(guide_in, gp.release()) == LMFLOW_OK);
      CHECK(lmflow_input_send(mask_in, mp.release()) == LMFLOW_OK);
    }
    lmflow_input_free(guide_in);
    lmflow_input_free(mask_in);
    lmflow_graph_close_all_inputs(graph.get());

    int received = 0;
    while (true) {
      LMFlowPacket out_raw{};
      const LMFlowStatus st = lmflow_poller_next_status(poller, &out_raw);
      if (st == LMFLOW_ERR_CLOSED) break;
      CHECK(st == LMFLOW_OK);
      lmflow::Packet out = lmflow::Packet::Adopt(out_raw);
      LMFlowBuffer buf{};
      CHECK(out.AsBuffer(&buf));
      CheckShape(buf, {H, W, 4});
      // Solid black RGB, low alpha on left, high alpha on right.
      CHECK(Pixel(buf, 4, 0)[0] == 0 && Pixel(buf, 4, 0)[1] == 0 && Pixel(buf, 4, 0)[2] == 0);
      CHECK(Pixel(buf, 4, 0)[3] < 20);
      CHECK(Pixel(buf, 4, 7)[3] > 235);
      const char* model = nullptr;
      CHECK(out.Metadata("model", &model) && std::string(model) == "synthetic");
      ++received;
    }
    CHECK(lmflow_graph_wait_done(graph.get()) == LMFLOW_OK);
    CHECK(received == counts_per_run[run]);
    CHECK(lmflow_graph_counter_value(graph.get(), "guided_filter.images_processed") ==
          counts_per_run[run]);
    CHECK(lmflow_graph_counter_value(graph.get(), "gaussian_blur.images_processed") ==
          counts_per_run[run]);
    CHECK(lmflow_graph_counter_value(graph.get(), "alpha_compose.images_processed") ==
          counts_per_run[run]);
  }
  lmflow_poller_free(poller);
}

void ExpectProcessFailure3(const char* kernel, const char* options, lmflow::Packet in0,
                           lmflow::Packet in1, lmflow::Packet in2) {
  lmflow::KernelRunner runner(kernel, 3, 1);
  CHECK(runner.set_options_json(options).ok());
  CHECK(runner.initialize().ok());
  CHECK(runner.begin_run().ok());
  CHECK(runner.add_input(0, std::move(in0)).ok());
  CHECK(runner.add_input(1, std::move(in1)).ok());
  CHECK(runner.add_input(2, std::move(in2)).ok());
  CHECK(!runner.process(0).ok());
  CHECK(runner.end_run(LMFLOW_TERMINATION_ERROR, "invalid 3-input payload").ok());
  CHECK(runner.shutdown().ok());
}

lmflow::Packet MakeI32Tensor(std::initializer_list<int64_t> dims,
                             const std::vector<int32_t>& values) {
  int64_t shape[4] = {0, 0, 0, 0};
  int32_t ndim = 0;
  size_t total = 1;
  for (int64_t d : dims) {
    shape[ndim++] = d;
    total *= static_cast<size_t>(d);
  }
  CHECK(values.size() == total);
  LMFlowBuffer buf{};
  lmflow::Packet pkt =
      lmflow::Packet::NewBufferUninitialized(ndim, shape, LMFLOW_DTYPE_I32, &buf);
  CHECK(!pkt.IsEmpty() && buf.data != nullptr);
  std::memcpy(buf.data, values.data(), values.size() * sizeof(int32_t));
  return pkt;
}

lmflow::Packet MakeF32Tensor(std::initializer_list<int64_t> dims,
                             const std::vector<float>& values) {
  int64_t shape[4] = {0, 0, 0, 0};
  int32_t ndim = 0;
  size_t total = 1;
  for (int64_t d : dims) {
    shape[ndim++] = d;
    total *= static_cast<size_t>(d);
  }
  CHECK(values.size() == total);
  LMFlowBuffer buf{};
  lmflow::Packet pkt =
      lmflow::Packet::NewBufferUninitialized(ndim, shape, LMFLOW_DTYPE_F32, &buf);
  CHECK(!pkt.IsEmpty() && buf.data != nullptr);
  std::memcpy(buf.data, values.data(), values.size() * sizeof(float));
  return pkt;
}

lmflow::Packet MakeU8Tensor(std::initializer_list<int64_t> dims,
                            const std::vector<uint8_t>& values) {
  int64_t shape[4] = {0, 0, 0, 0};
  int32_t ndim = 0;
  size_t total = 1;
  for (int64_t d : dims) {
    shape[ndim++] = d;
    total *= static_cast<size_t>(d);
  }
  CHECK(values.size() == total);
  LMFlowBuffer buf{};
  lmflow::Packet pkt =
      lmflow::Packet::NewBufferUninitialized(ndim, shape, LMFLOW_DTYPE_U8, &buf);
  CHECK(!pkt.IsEmpty() && buf.data != nullptr);
  std::memcpy(buf.data, values.data(), values.size());
  return pkt;
}

void TestAlphaComposeThreeInputBackgroundReplacementAndBlur() {
  // 1. Exact-size 3-input RGB foreground + F32 alpha + RGB background + metadata precedence.
  {
    lmflow::KernelRunner runner("AlphaCompose", 3, 1);
    CHECK(runner.set_options_json("{}").ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());

    lmflow::Packet fg = MakeHwc(1, 3, 3, {200, 100, 0,  200, 100, 0,  200, 100, 0});
    lmflow::Packet alpha = MakeF32Plane(1, 3, 2, {1.0f, 0.5f, 0.0f});
    lmflow::Packet bg = MakeHwc(1, 3, 3, {20, 40, 60,  20, 40, 60,  20, 40, 60});
    CHECK(bg.SetMetadata("bg_only", "wallpaper") == LMFLOW_OK);
    CHECK(bg.SetMetadata("shared", "from_bg") == LMFLOW_OK);
    CHECK(fg.SetMetadata("shared", "from_fg") == LMFLOW_OK);
    CHECK(fg.SetMetadata("fg_only", "cam0") == LMFLOW_OK);
    CHECK(alpha.SetMetadata("shared", "from_alpha") == LMFLOW_OK);

    CHECK(runner.add_input(0, std::move(fg)).ok());
    CHECK(runner.add_input(1, std::move(alpha)).ok());
    CHECK(runner.add_input(2, std::move(bg)).ok());
    CHECK(runner.process(10).ok());

    auto out = runner.try_next(0);
    CHECK(out.has_value());
    LMFlowBuffer buf{};
    CHECK(out->AsBuffer(&buf));
    CheckShape(buf, {1, 3, 3});
    // a=1.0 -> fg=(200,100,0); a=0.5 -> (110,70,30); a=0.0 -> bg=(20,40,60).
    CHECK(Pixel(buf, 0, 0)[0] == 200 && Pixel(buf, 0, 0)[1] == 100 && Pixel(buf, 0, 0)[2] == 0);
    CHECK(Pixel(buf, 0, 1)[0] == 110 && Pixel(buf, 0, 1)[1] == 70 && Pixel(buf, 0, 1)[2] == 30);
    CHECK(Pixel(buf, 0, 2)[0] == 20 && Pixel(buf, 0, 2)[1] == 40 && Pixel(buf, 0, 2)[2] == 60);

    const char* s = nullptr;
    CHECK(out->Metadata("bg_only", &s) && std::string(s) == "wallpaper");
    CHECK(out->Metadata("fg_only", &s) && std::string(s) == "cam0");
    CHECK(out->Metadata("shared", &s) && std::string(s) == "from_alpha");
    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());
  }

  // 2. background_fit="cover" (default): 2x4 landscape bg onto 2x2 fg center-crops columns [1, 2].
  {
    lmflow::KernelRunner runner("AlphaCompose", 3, 1);
    CHECK(runner.set_options_json(R"({"background_fit":"cover"})").ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());

    // 4-column bg where col0=10, col1=80, col2=160, col3=240.
    std::vector<uint8_t> bg_px;
    const uint8_t col_vals[4] = {10, 80, 160, 240};
    for (int y = 0; y < 2; ++y) {
      for (int x = 0; x < 4; ++x) {
        bg_px.push_back(col_vals[x]);
        bg_px.push_back(col_vals[x]);
        bg_px.push_back(col_vals[x]);
      }
    }
    CHECK(runner.add_input(0, MakeHwc(2, 2, 3, std::vector<uint8_t>(12, 255))).ok());
    CHECK(runner.add_input(1, MakeU8Plane(2, 2, 2, {0, 0, 0, 0})).ok());
    CHECK(runner.add_input(2, MakeHwc(2, 4, 3, bg_px)).ok());
    CHECK(runner.process(11).ok());

    auto out = runner.try_next(0);
    CHECK(out.has_value());
    LMFlowBuffer buf{};
    CHECK(out->AsBuffer(&buf));
    CheckShape(buf, {2, 2, 3});
    for (int y = 0; y < 2; ++y) {
      CHECK(Pixel(buf, y, 0)[0] == 80);
      CHECK(Pixel(buf, y, 1)[0] == 160);
    }
    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());
  }

  // 3. background_fit="stretch": 1x2 bg stretched to 1x4.
  {
    lmflow::KernelRunner runner("AlphaCompose", 3, 1);
    CHECK(runner.set_options_json(R"({"background_fit":"stretch"})").ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());
    CHECK(runner.add_input(0, MakeHwc(1, 4, 3, std::vector<uint8_t>(12, 0))).ok());
    CHECK(runner.add_input(1, MakeU8Plane(1, 4, 2, {0, 0, 0, 0})).ok());
    CHECK(runner.add_input(2, MakeHwc(1, 2, 3, {0, 0, 0,  200, 200, 200})).ok());
    CHECK(runner.process(12).ok());
    auto out = runner.try_next(0);
    CHECK(out.has_value());
    LMFlowBuffer buf{};
    CHECK(out->AsBuffer(&buf));
    CheckShape(buf, {1, 4, 3});
    // Bilinear axis 2->4 samples at 0, 0.25, 0.75, 1.0 -> 0, 50, 150, 200.
    CHECK(Pixel(buf, 0, 0)[0] == 0);
    CHECK(Pixel(buf, 0, 1)[0] == 50);
    CHECK(Pixel(buf, 0, 2)[0] == 150);
    CHECK(Pixel(buf, 0, 3)[0] == 200);
    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());
  }

  // 4. background_fit="contain": 2x4 bg letterboxed into 4x4 canvas with background_color borders.
  {
    lmflow::KernelRunner runner("AlphaCompose", 3, 1);
    CHECK(runner.set_options_json(R"({"background_fit":"contain","background_color":[10,20,30]})")
              .ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());
    CHECK(runner.add_input(0, MakeHwc(4, 4, 3, std::vector<uint8_t>(48, 250))).ok());
    CHECK(runner.add_input(1, MakeU8Plane(4, 4, 2, std::vector<uint8_t>(16, 0))).ok());
    CHECK(runner.add_input(2, MakeHwc(2, 4, 3, std::vector<uint8_t>(24, 180))).ok());
    CHECK(runner.process(13).ok());
    auto out = runner.try_next(0);
    CHECK(out.has_value());
    LMFlowBuffer buf{};
    CHECK(out->AsBuffer(&buf));
    CheckShape(buf, {4, 4, 3});
    // Row 0 and Row 3 are letterbox pad -> [10, 20, 30]; rows 1..2 are bg -> [180, 180, 180].
    for (int x = 0; x < 4; ++x) {
      CHECK(Pixel(buf, 0, x)[0] == 10 && Pixel(buf, 0, x)[1] == 20 && Pixel(buf, 0, x)[2] == 30);
      CHECK(Pixel(buf, 3, x)[0] == 10 && Pixel(buf, 3, x)[1] == 20 && Pixel(buf, 3, x)[2] == 30);
      CHECK(Pixel(buf, 1, x)[0] == 180 && Pixel(buf, 2, x)[0] == 180);
    }
    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());
  }

  // 5. Grayscale 2D background + fill_color override (colored silhouette over background).
  {
    lmflow::KernelRunner runner("AlphaCompose", 3, 1);
    CHECK(runner.set_options_json(R"({"fill_color":[200,0,100],"background_fit":"none"})").ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());
    CHECK(runner.add_input(0, MakeHwc(1, 2, 3, {10, 10, 10,  10, 10, 10})).ok());
    CHECK(runner.add_input(1, MakeF32Plane(1, 2, 2, {1.0f, 0.5f})).ok());
    CHECK(runner.add_input(2, MakeU8Plane(1, 2, 2, {40, 40})).ok());
    CHECK(runner.process(14).ok());
    auto out = runner.try_next(0);
    CHECK(out.has_value());
    LMFlowBuffer buf{};
    CHECK(out->AsBuffer(&buf));
    CheckShape(buf, {1, 2, 3});
    CHECK(Pixel(buf, 0, 0)[0] == 200 && Pixel(buf, 0, 0)[1] == 0 && Pixel(buf, 0, 0)[2] == 100);
    CHECK(Pixel(buf, 0, 1)[0] == 120 && Pixel(buf, 0, 1)[1] == 20 && Pixel(buf, 0, 1)[2] == 70);
    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());
  }

  // 6. 4-channel RGBA background Porter-Duff source-over (straight & premultiplied & flattened).
  {
    // Straight RGBA output when bg is RGBA and preserve_input_alpha=true.
    lmflow::KernelRunner runner("AlphaCompose", 3, 1);
    CHECK(runner.set_options_json("{}").ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());
    CHECK(runner.add_input(0, MakeHwc(1, 2, 3, {200, 0, 0,  200, 0, 0})).ok());
    CHECK(runner.add_input(1, MakeF32Plane(1, 2, 2, {0.5f, 0.0f})).ok());
    // Pixel 0: bg=(0,200,0,128); Pixel 1: bg=(0,200,0,0) fully transparent.
    CHECK(runner.add_input(2, MakeHwc(1, 2, 4, {0, 200, 0, 128,  0, 200, 0, 0})).ok());
    CHECK(runner.process(15).ok());
    auto out = runner.try_next(0);
    CHECK(out.has_value());
    LMFlowBuffer buf{};
    CHECK(out->AsBuffer(&buf));
    CheckShape(buf, {1, 2, 4});
    // Pixel 0: bg_a = 128/255 = 0.50196, out_a = 0.5 + 0.50196*0.5 = 0.75098 -> A=192
    // premul_r=100, premul_g=50.196 -> straight r=round(100/0.75098)=133, g=round(50.196/0.75098)=67
    CHECK(Pixel(buf, 0, 0)[0] == 133 && Pixel(buf, 0, 0)[1] == 67 &&
          Pixel(buf, 0, 0)[2] == 0 && Pixel(buf, 0, 0)[3] == 192);
    // Pixel 1: both fg and bg transparent -> (0, 0, 0, 0) without NaN.
    CHECK(Pixel(buf, 0, 1)[0] == 0 && Pixel(buf, 0, 1)[1] == 0 &&
          Pixel(buf, 0, 1)[2] == 0 && Pixel(buf, 0, 1)[3] == 0);
    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());

    // Premultiplied RGBA output.
    lmflow::KernelRunner premul_runner("AlphaCompose", 3, 1);
    CHECK(premul_runner.set_options_json(R"({"premultiply":true})").ok());
    CHECK(premul_runner.initialize().ok());
    CHECK(premul_runner.begin_run().ok());
    CHECK(premul_runner.add_input(0, MakeHwc(1, 1, 3, {200, 0, 0})).ok());
    CHECK(premul_runner.add_input(1, MakeF32Plane(1, 1, 2, {0.5f})).ok());
    CHECK(premul_runner.add_input(2, MakeHwc(1, 1, 4, {0, 200, 0, 128})).ok());
    CHECK(premul_runner.process(16).ok());
    auto pout = premul_runner.try_next(0);
    CHECK(pout.has_value());
    LMFlowBuffer pbuf{};
    CHECK(pout->AsBuffer(&pbuf));
    CheckShape(pbuf, {1, 1, 4});
    CHECK(Pixel(pbuf, 0, 0)[0] == 100 && Pixel(pbuf, 0, 0)[1] == 50 &&
          Pixel(pbuf, 0, 0)[2] == 0 && Pixel(pbuf, 0, 0)[3] == 192);
    CHECK(premul_runner.end_run().ok());
    CHECK(premul_runner.shutdown().ok());

    // Flattening RGBA background with background_color emits 3-channel RGB.
    lmflow::KernelRunner flat_runner("AlphaCompose", 3, 1);
    CHECK(flat_runner.set_options_json(R"({"background_color":[0,0,200]})").ok());
    CHECK(flat_runner.initialize().ok());
    CHECK(flat_runner.begin_run().ok());
    CHECK(flat_runner.add_input(0, MakeHwc(1, 1, 3, {200, 0, 0})).ok());
    CHECK(flat_runner.add_input(1, MakeF32Plane(1, 1, 2, {0.0f})).ok());
    CHECK(flat_runner.add_input(2, MakeHwc(1, 1, 4, {0, 200, 0, 0})).ok());
    CHECK(flat_runner.process(17).ok());
    auto fout = flat_runner.try_next(0);
    CHECK(fout.has_value());
    LMFlowBuffer fbuf{};
    CHECK(fout->AsBuffer(&fbuf));
    CheckShape(fbuf, {1, 1, 3});
    CHECK(Pixel(fbuf, 0, 0)[0] == 0 && Pixel(fbuf, 0, 0)[1] == 0 && Pixel(fbuf, 0, 0)[2] == 200);
    CHECK(flat_runner.end_run().ok());
    CHECK(flat_runner.shutdown().ok());
  }

  // 7. Strided non-contiguous 3-channel background + validation checks.
  {
    lmflow::KernelRunner runner("AlphaCompose", 3, 1);
    CHECK(runner.set_options_json("{}").ok());
    CHECK(runner.initialize().ok());
    CHECK(runner.begin_run().ok());
    CHECK(runner.add_input(0, MakeHwc(2, 2, 3, std::vector<uint8_t>(12, 100))).ok());
    CHECK(runner.add_input(1, MakeU8Plane(2, 2, 2, {0, 0, 0, 0})).ok());
    CHECK(runner.add_input(2, MakeStridedHwc(2, 2, 3, 24, 6, 2,
                                             {11, 22, 33, 44, 55, 66,
                                              77, 88, 99, 10, 20, 30}))
              .ok());
    CHECK(runner.process(18).ok());
    auto out = runner.try_next(0);
    CHECK(out.has_value());
    LMFlowBuffer buf{};
    CHECK(out->AsBuffer(&buf));
    CHECK(Pixel(buf, 0, 0)[0] == 11 && Pixel(buf, 0, 1)[1] == 55 && Pixel(buf, 1, 1)[2] == 30);
    CHECK(runner.end_run().ok());
    CHECK(runner.shutdown().ok());
  }

  // Validation failures for 3-input AlphaCompose.
  {
    bool threw = false;
    try {
      lmflow::KernelRunner zero_in("AlphaCompose", 0, 1);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);
  }
  ExpectInitializeFailureN("AlphaCompose", 4, "{}");
  ExpectInitializeFailureN("AlphaCompose", 3, R"({"background_fit":"invalid"})");
  ExpectInitializeFailureN("AlphaCompose", 3, R"({"background_fit":123})");
  ExpectProcessFailure3("AlphaCompose", R"({"background_fit":"none"})",
                        MakeHwc(4, 4, 3, std::vector<uint8_t>(48, 0)),
                        MakeU8Plane(4, 4, 2, std::vector<uint8_t>(16, 0)),
                        MakeHwc(2, 2, 3, std::vector<uint8_t>(12, 0)));
  ExpectProcessFailure3("AlphaCompose", "{}",
                        MakeHwc(2, 2, 3, std::vector<uint8_t>(12, 0)),
                        MakeU8Plane(2, 2, 2, {0, 0, 0, 0}),
                        MakeHwc(2, 2, 2, std::vector<uint8_t>(8, 0)));
  ExpectProcessFailure3("AlphaCompose", "{}",
                        MakeHwc(2, 2, 3, std::vector<uint8_t>(12, 0)),
                        MakeU8Plane(2, 2, 2, {0, 0, 0, 0}),
                        MakeF32Plane(2, 2, 2, {0.0f, 0.0f, 0.0f, 0.0f}));

  // 8. End-to-end Graph test: portrait background blur (bokeh) via GaussianBlur + 3-input AlphaCompose.
  {
    const char* yaml = R"(
stats: full
input_ports: [raw, mask]
output_ports: [bokeh]
nodes:
  - name: blur_bg
    kernel: GaussianBlur
    input_ports: [raw]
    output_ports: [blurred_bg]
    options:
      sigma: 2.0
  - name: compose
    kernel: AlphaCompose
    input_ports: [raw, mask, blurred_bg]
    output_ports: [bokeh]
)";
    GraphPtr graph(lmflow_graph_new(), &lmflow_graph_free);
    CHECK(graph != nullptr);
    CHECK(lmflow_graph_init_from_yaml(graph.get(), yaml) == LMFLOW_OK);
    LMFlowPoller* poller = lmflow_graph_add_poller(graph.get(), "bokeh");
    CHECK(poller != nullptr);

    // 8x8 image with a sharp bright checkerboard on left (background, mask=0) and sharp impulse on
    // right (foreground, mask=255). After bokeh compose, foreground keeps exact impulse while
    // background is blurred toward average.
    constexpr int64_t H = 8;
    constexpr int64_t W = 8;
    std::vector<uint8_t> img(static_cast<size_t>(H * W * 3), 0);
    std::vector<uint8_t> mask(static_cast<size_t>(H * W), 0);
    for (int64_t y = 0; y < H; ++y) {
      for (int64_t x = 0; x < W; ++x) {
        const size_t off = static_cast<size_t>((y * W + x) * 3);
        if (x < 4) {
          const uint8_t v = ((x + y) % 2 == 0) ? 240 : 0;
          img[off] = img[off + 1] = img[off + 2] = v;
          mask[static_cast<size_t>(y * W + x)] = 0;
        } else {
          img[off] = 250;
          img[off + 1] = 10;
          img[off + 2] = 200;
          mask[static_cast<size_t>(y * W + x)] = 255;
        }
      }
    }

    for (int run = 0; run < 2; ++run) {
      if (run > 0) CHECK(lmflow_graph_reset(graph.get()) == LMFLOW_OK);
      CHECK(lmflow_graph_start(graph.get()) == LMFLOW_OK);
      LMFlowInput* raw_in = lmflow_graph_input(graph.get(), "raw");
      LMFlowInput* mask_in = lmflow_graph_input(graph.get(), "mask");
      CHECK(raw_in != nullptr && mask_in != nullptr);
      CHECK(lmflow_input_send(raw_in, MakeHwc(H, W, 3, img).At(run).release()) == LMFLOW_OK);
      CHECK(lmflow_input_send(mask_in, MakeU8Plane(H, W, 2, mask).At(run).release()) == LMFLOW_OK);
      lmflow_input_free(raw_in);
      lmflow_input_free(mask_in);
      lmflow_graph_close_all_inputs(graph.get());

      LMFlowPacket out_raw{};
      CHECK(lmflow_poller_next_status(poller, &out_raw) == LMFLOW_OK);
      lmflow::Packet out = lmflow::Packet::Adopt(out_raw);
      LMFlowBuffer buf{};
      CHECK(out.AsBuffer(&buf));
      CheckShape(buf, {H, W, 3});
      // Foreground pixel stays bit-exact sharp.
      CHECK(Pixel(buf, 4, 6)[0] == 250 && Pixel(buf, 4, 6)[1] == 10 && Pixel(buf, 4, 6)[2] == 200);
      // Background checkerboard pixel (0,0) was 240; Gaussian blur smooths it strongly down.
      CHECK(Pixel(buf, 0, 0)[0] < 180 && Pixel(buf, 0, 0)[0] > 60);

      LMFlowPacket eof{};
      CHECK(lmflow_poller_next_status(poller, &eof) == LMFLOW_ERR_CLOSED);
      CHECK(lmflow_graph_wait_done(graph.get()) == LMFLOW_OK);
      CHECK(lmflow_graph_counter_value(graph.get(), "gaussian_blur.images_processed") == 1);
      CHECK(lmflow_graph_counter_value(graph.get(), "alpha_compose.images_processed") == 1);
    }
    lmflow_poller_free(poller);
  }
}

void TestUnletterboxModesLayoutsAndGraphRoundtrip() {
  // 1. 1-input exact roundtrip with scale=1.0 asymmetric odd padding (2x3 -> 3x5 -> 2x3).
  {
    const std::vector<uint8_t> orig_px = {
        11, 22, 33,  44, 55, 66,  77, 88, 99,
        10, 20, 30,  40, 50, 60,  70, 80, 90,
    };
    lmflow::Packet in_pkt = MakeHwc(2, 3, 3, orig_px);
    CHECK(in_pkt.SetMetadata("camera", "rear") == LMFLOW_OK);

    lmflow::KernelRunner lb("LetterboxResize", 1, 1);
    CHECK(lb.set_options_json(R"({"width":3,"height":5,"pad_value":114})").ok());
    CHECK(lb.initialize().ok());
    CHECK(lb.begin_run().ok());
    CHECK(lb.add_input(0, std::move(in_pkt)).ok());
    CHECK(lb.process(1).ok());
    auto lb_out = lb.try_next(0);
    CHECK(lb_out.has_value());
    CHECK(lb.end_run().ok());
    CHECK(lb.shutdown().ok());

    lmflow::KernelRunner unlb("Unletterbox", 1, 1);
    CHECK(unlb.set_options_json("{}").ok());
    CHECK(unlb.initialize().ok());
    CHECK(unlb.begin_run().ok());
    CHECK(unlb.add_input(0, std::move(*lb_out)).ok());
    CHECK(unlb.process(1).ok());
    auto out = unlb.try_next(0);
    CHECK(out.has_value());
    LMFlowBuffer buf{};
    CHECK(out->AsBuffer(&buf));
    CheckShape(buf, {2, 3, 3});
    for (int64_t y = 0; y < 2; ++y) {
      for (int64_t x = 0; x < 3; ++x) {
        for (int64_t c = 0; c < 3; ++c) {
          CHECK(Pixel(buf, y, x)[c] == orig_px[static_cast<size_t>((y * 3 + x) * 3 + c)]);
        }
      }
    }
    // Letterbox metadata stripped by default, non-letterbox metadata preserved.
    CHECK(!out->HasMetadata("pad_left"));
    CHECK(!out->HasMetadata("orig_width"));
    CHECK(!out->HasMetadata("scale"));
    const char* camera = nullptr;
    CHECK(out->Metadata("camera", &camera) && std::string(camera) == "rear");
    CHECK(unlb.end_run().ok());
    CHECK(unlb.shutdown().ok());
  }

  // 2. Odd non-unit scale roundtrip (13x19 -> 8x8 -> 13x19) with zero pad bleed + strip_metadata=false.
  {
    std::vector<uint8_t> solid(static_cast<size_t>(13 * 19 * 3), 200);
    lmflow::KernelRunner lb("LetterboxResize", 1, 1);
    CHECK(lb.set_options_json(R"({"width":8,"height":8,"pad_value":0})").ok());
    CHECK(lb.initialize().ok());
    CHECK(lb.begin_run().ok());
    CHECK(lb.add_input(0, MakeHwc(13, 19, 3, solid)).ok());
    CHECK(lb.process(2).ok());
    auto lb_out = lb.try_next(0);
    CHECK(lb_out.has_value());
    CHECK(lb.end_run().ok());
    CHECK(lb.shutdown().ok());

    lmflow::KernelRunner unlb("Unletterbox", 1, 1);
    CHECK(unlb.set_options_json(R"({"strip_metadata":false})").ok());
    CHECK(unlb.initialize().ok());
    CHECK(unlb.begin_run().ok());
    CHECK(unlb.add_input(0, std::move(*lb_out)).ok());
    CHECK(unlb.process(2).ok());
    auto out = unlb.try_next(0);
    CHECK(out.has_value());
    LMFlowBuffer buf{};
    CHECK(out->AsBuffer(&buf));
    CheckShape(buf, {13, 19, 3});
    for (int64_t y = 0; y < 13; ++y) {
      for (int64_t x = 0; x < 19; ++x) {
        CHECK(Pixel(buf, y, x)[0] == 200 && Pixel(buf, y, x)[1] == 200 &&
              Pixel(buf, y, x)[2] == 200);
      }
    }
    CHECK(out->HasMetadata("orig_width"));
    CHECK(out->HasMetadata("pad_top"));
    CHECK(unlb.end_run().ok());
    CHECK(unlb.shutdown().ok());
  }

  // 3. 1-input legacy metadata (without orig_width/orig_height) + 1-input static options without metadata.
  {
    // 4x4 canvas with pad_top=1, pad_bottom=1, scaled=4x2, scale=0.5 -> orig=8x4.
    std::vector<uint8_t> canvas(4 * 4 * 3, 114);
    for (int y = 1; y <= 2; ++y) {
      for (int x = 0; x < 4; ++x) {
        canvas[static_cast<size_t>((y * 4 + x) * 3 + 0)] = 90;
        canvas[static_cast<size_t>((y * 4 + x) * 3 + 1)] = 150;
        canvas[static_cast<size_t>((y * 4 + x) * 3 + 2)] = 210;
      }
    }
    lmflow::Packet legacy_pkt = MakeHwc(4, 4, 3, canvas);
    CHECK(legacy_pkt.SetMetadata("scale", 0.5) == LMFLOW_OK);
    CHECK(legacy_pkt.SetMetadata("scaled_width", static_cast<int64_t>(4)) == LMFLOW_OK);
    CHECK(legacy_pkt.SetMetadata("scaled_height", static_cast<int64_t>(2)) == LMFLOW_OK);
    CHECK(legacy_pkt.SetMetadata("pad_left", static_cast<int64_t>(0)) == LMFLOW_OK);
    CHECK(legacy_pkt.SetMetadata("pad_top", static_cast<int64_t>(1)) == LMFLOW_OK);
    CHECK(legacy_pkt.SetMetadata("pad_right", static_cast<int64_t>(0)) == LMFLOW_OK);
    CHECK(legacy_pkt.SetMetadata("pad_bottom", static_cast<int64_t>(1)) == LMFLOW_OK);

    lmflow::KernelRunner r1("Unletterbox", 1, 1);
    CHECK(r1.set_options_json("{}").ok());
    CHECK(r1.initialize().ok());
    CHECK(r1.begin_run().ok());
    CHECK(r1.add_input(0, std::move(legacy_pkt)).ok());
    CHECK(r1.process(3).ok());
    auto o1 = r1.try_next(0);
    CHECK(o1.has_value());
    LMFlowBuffer b1{};
    CHECK(o1->AsBuffer(&b1));
    CheckShape(b1, {4, 8, 3});
    CHECK(Pixel(b1, 0, 0)[0] == 90 && Pixel(b1, 3, 7)[2] == 210);
    CHECK(r1.end_run().ok());
    CHECK(r1.shutdown().ok());

    // Static options with zero metadata.
    lmflow::KernelRunner r2("Unletterbox", 1, 1);
    CHECK(r2.set_options_json(
              R"({"width":8,"height":4,"pad_left":0,"pad_right":0,"pad_top":1,"pad_bottom":1})")
              .ok());
    CHECK(r2.initialize().ok());
    CHECK(r2.begin_run().ok());
    CHECK(r2.add_input(0, MakeHwc(4, 4, 3, canvas)).ok());
    CHECK(r2.process(4).ok());
    auto o2 = r2.try_next(0);
    CHECK(o2.has_value());
    LMFlowBuffer b2{};
    CHECK(o2->AsBuffer(&b2));
    CheckShape(b2, {4, 8, 3});
    CHECK(Pixel(b2, 0, 0)[0] == 90 && Pixel(b2, 3, 7)[1] == 150);
    CHECK(r2.end_run().ok());
    CHECK(r2.shutdown().ok());
  }

  // 4. 2-input reference mode: (a) metadata-free raw reference image, (b) letterbox metadata carrier.
  {
    // Original 2x4 image letterboxed to 4x4 (pad_top=1, pad_bottom=1, interior=222, border=0).
    std::vector<uint8_t> lb_canvas(4 * 4 * 3, 0);
    for (int y = 1; y <= 2; ++y) {
      for (int x = 0; x < 4; ++x) {
        lb_canvas[static_cast<size_t>((y * 4 + x) * 3 + 0)] = 222;
        lb_canvas[static_cast<size_t>((y * 4 + x) * 3 + 1)] = 111;
        lb_canvas[static_cast<size_t>((y * 4 + x) * 3 + 2)] = 55;
      }
    }
    lmflow::KernelRunner r_ref("Unletterbox", 2, 1);
    CHECK(r_ref.set_options_json("{}").ok());
    CHECK(r_ref.initialize().ok());
    CHECK(r_ref.begin_run().ok());
    CHECK(r_ref.add_input(0, MakeHwc(4, 4, 3, lb_canvas)).ok());
    CHECK(r_ref.add_input(1, MakeHwc(2, 4, 3, std::vector<uint8_t>(24, 9))).ok());
    CHECK(r_ref.process(5).ok());
    auto o_ref = r_ref.try_next(0);
    CHECK(o_ref.has_value());
    LMFlowBuffer b_ref{};
    CHECK(o_ref->AsBuffer(&b_ref));
    CheckShape(b_ref, {2, 4, 3});
    CHECK(Pixel(b_ref, 0, 0)[0] == 222 && Pixel(b_ref, 1, 3)[1] == 111 &&
          Pixel(b_ref, 1, 3)[2] == 55);
    CHECK(r_ref.end_run().ok());
    CHECK(r_ref.shutdown().ok());

    // Reference is a metadata carrier (e.g. output of LetterboxResize) while input 0 lost metadata.
    lmflow::Packet meta_carrier = MakeHwc(4, 4, 3, std::vector<uint8_t>(48, 0));
    CHECK(meta_carrier.SetMetadata("orig_width", static_cast<int64_t>(8)) == LMFLOW_OK);
    CHECK(meta_carrier.SetMetadata("orig_height", static_cast<int64_t>(4)) == LMFLOW_OK);
    CHECK(meta_carrier.SetMetadata("scaled_width", static_cast<int64_t>(4)) == LMFLOW_OK);
    CHECK(meta_carrier.SetMetadata("scaled_height", static_cast<int64_t>(2)) == LMFLOW_OK);
    CHECK(meta_carrier.SetMetadata("pad_left", static_cast<int64_t>(0)) == LMFLOW_OK);
    CHECK(meta_carrier.SetMetadata("pad_top", static_cast<int64_t>(1)) == LMFLOW_OK);
    CHECK(meta_carrier.SetMetadata("pad_right", static_cast<int64_t>(0)) == LMFLOW_OK);
    CHECK(meta_carrier.SetMetadata("pad_bottom", static_cast<int64_t>(1)) == LMFLOW_OK);

    lmflow::KernelRunner r_car("Unletterbox", 2, 1);
    CHECK(r_car.set_options_json("{}").ok());
    CHECK(r_car.initialize().ok());
    CHECK(r_car.begin_run().ok());
    CHECK(r_car.add_input(0, MakeHwc(4, 4, 3, lb_canvas)).ok());
    CHECK(r_car.add_input(1, std::move(meta_carrier)).ok());
    CHECK(r_car.process(6).ok());
    auto o_car = r_car.try_next(0);
    CHECK(o_car.has_value());
    LMFlowBuffer b_car{};
    CHECK(o_car->AsBuffer(&b_car));
    CheckShape(b_car, {4, 8, 3});
    CHECK(Pixel(b_car, 0, 0)[0] == 222 && Pixel(b_car, 3, 7)[2] == 55);
    CHECK(r_car.end_run().ok());
    CHECK(r_car.shutdown().ok());
  }

  // 5. Downsampled/strided model output (16x16 letterbox metadata, 8x8 F32 mask output).
  {
    // Padded rows [0,1,6,7] have 999.0; active rows [2..5] have 0.5.
    std::vector<float> mask8(64, 999.0f);
    for (int y = 2; y <= 5; ++y) {
      for (int x = 0; x < 8; ++x) mask8[static_cast<size_t>(y * 8 + x)] = 0.5f;
    }
    lmflow::Packet p = MakeF32Plane(8, 8, 2, mask8);
    CHECK(p.SetMetadata("orig_width", static_cast<int64_t>(16)) == LMFLOW_OK);
    CHECK(p.SetMetadata("orig_height", static_cast<int64_t>(8)) == LMFLOW_OK);
    CHECK(p.SetMetadata("scaled_width", static_cast<int64_t>(16)) == LMFLOW_OK);
    CHECK(p.SetMetadata("scaled_height", static_cast<int64_t>(8)) == LMFLOW_OK);
    CHECK(p.SetMetadata("pad_left", static_cast<int64_t>(0)) == LMFLOW_OK);
    CHECK(p.SetMetadata("pad_top", static_cast<int64_t>(4)) == LMFLOW_OK);
    CHECK(p.SetMetadata("pad_right", static_cast<int64_t>(0)) == LMFLOW_OK);
    CHECK(p.SetMetadata("pad_bottom", static_cast<int64_t>(4)) == LMFLOW_OK);

    lmflow::KernelRunner r("Unletterbox", 1, 1);
    CHECK(r.set_options_json("{}").ok());
    CHECK(r.initialize().ok());
    CHECK(r.begin_run().ok());
    CHECK(r.add_input(0, std::move(p)).ok());
    CHECK(r.process(7).ok());
    auto out = r.try_next(0);
    CHECK(out.has_value());
    LMFlowBuffer buf{};
    CHECK(out->AsBuffer(&buf));
    CheckShape(buf, {8, 16});
    for (int i = 0; i < 8 * 16; ++i) {
      CheckNear(*TensorElement(buf, i), 0.5);
    }
    CHECK(r.end_run().ok());
    CHECK(r.shutdown().ok());
  }

  // 6. Multi-rank / multi-layout / multi-dtype: 3D CHW F32, 4D NCHW F32 (N=2), 4D NHWC U8, I32 nearest.
  {
    // 4D NCHW [2, 2, 4, 4] F32 with pad_top=1, pad_bottom=1 -> [2, 2, 2, 4].
    std::vector<float> nchw(2 * 2 * 4 * 4, -99.0f);
    for (int n = 0; n < 2; ++n) {
      for (int c = 0; c < 2; ++c) {
        const float val = static_cast<float>((n + 1) * 10 + c);
        for (int y = 1; y <= 2; ++y) {
          for (int x = 0; x < 4; ++x) {
            nchw[static_cast<size_t>(((n * 2 + c) * 4 + y) * 4 + x)] = val;
          }
        }
      }
    }
    lmflow::KernelRunner r_nchw("Unletterbox", 1, 1);
    CHECK(r_nchw.set_options_json(
              R"({"width":4,"height":2,"pad_top":1,"pad_bottom":1,"layout":"nchw"})")
              .ok());
    CHECK(r_nchw.initialize().ok());
    CHECK(r_nchw.begin_run().ok());
    CHECK(r_nchw.add_input(0, MakeF32Tensor({2, 2, 4, 4}, nchw)).ok());
    CHECK(r_nchw.process(8).ok());
    auto o_nchw = r_nchw.try_next(0);
    CHECK(o_nchw.has_value());
    LMFlowBuffer b_nchw{};
    CHECK(o_nchw->AsBuffer(&b_nchw));
    CheckShape(b_nchw, {2, 2, 2, 4});
    for (int n = 0; n < 2; ++n) {
      for (int c = 0; c < 2; ++c) {
        const double expected = static_cast<double>((n + 1) * 10 + c);
        for (int i = 0; i < 8; ++i) {
          CheckNear(*TensorElement(b_nchw, (n * 2 + c) * 8 + i), expected);
        }
      }
    }
    CHECK(r_nchw.end_run().ok());
    CHECK(r_nchw.shutdown().ok());

    // 4D NHWC [2, 4, 4, 3] U8.
    std::vector<uint8_t> nhwc(2 * 4 * 4 * 3, 0);
    for (int n = 0; n < 2; ++n) {
      for (int y = 1; y <= 2; ++y) {
        for (int x = 0; x < 4; ++x) {
          const size_t off = static_cast<size_t>(((n * 4 + y) * 4 + x) * 3);
          nhwc[off + 0] = static_cast<uint8_t>(50 + n * 100);
          nhwc[off + 1] = static_cast<uint8_t>(60 + n * 100);
          nhwc[off + 2] = static_cast<uint8_t>(70 + n * 100);
        }
      }
    }
    lmflow::KernelRunner r_nhwc("Unletterbox", 1, 1);
    CHECK(r_nhwc.set_options_json(
              R"({"width":4,"height":2,"pad_top":1,"pad_bottom":1,"layout":"nhwc"})")
              .ok());
    CHECK(r_nhwc.initialize().ok());
    CHECK(r_nhwc.begin_run().ok());
    CHECK(r_nhwc.add_input(0, MakeU8Tensor({2, 4, 4, 3}, nhwc)).ok());
    CHECK(r_nhwc.process(9).ok());
    auto o_nhwc = r_nhwc.try_next(0);
    CHECK(o_nhwc.has_value());
    LMFlowBuffer b_nhwc{};
    CHECK(o_nhwc->AsBuffer(&b_nhwc));
    CheckShape(b_nhwc, {2, 2, 4, 3});
    const auto* u8_data = static_cast<const uint8_t*>(b_nhwc.data);
    CHECK(u8_data[0] == 50 && u8_data[1] == 60 && u8_data[2] == 70);
    CHECK(u8_data[2 * 4 * 3 + 0] == 150 && u8_data[2 * 4 * 3 + 2] == 170);
    CHECK(r_nhwc.end_run().ok());
    CHECK(r_nhwc.shutdown().ok());

    // 2D I32 class-ID segmentation map: auto selects nearest and preserves discrete labels {1, 7}.
    std::vector<int32_t> cls(16, 99);
    cls[4] = 1; cls[5] = 1; cls[6] = 7; cls[7] = 7;
    cls[8] = 1; cls[9] = 1; cls[10] = 7; cls[11] = 7;
    lmflow::KernelRunner r_i32("Unletterbox", 1, 1);
    CHECK(r_i32.set_options_json(R"({"width":8,"height":4,"pad_top":1,"pad_bottom":1})").ok());
    CHECK(r_i32.initialize().ok());
    CHECK(r_i32.begin_run().ok());
    CHECK(r_i32.add_input(0, MakeI32Tensor({4, 4}, cls)).ok());
    CHECK(r_i32.process(10).ok());
    auto o_i32 = r_i32.try_next(0);
    CHECK(o_i32.has_value());
    LMFlowBuffer b_i32{};
    CHECK(o_i32->AsBuffer(&b_i32));
    CheckShape(b_i32, {4, 8});
    CHECK(b_i32.dtype == LMFLOW_DTYPE_I32);
    const auto* i32_data = static_cast<const int32_t*>(b_i32.data);
    for (int y = 0; y < 4; ++y) {
      for (int x = 0; x < 4; ++x) CHECK(i32_data[y * 8 + x] == 1);
      for (int x = 4; x < 8; ++x) CHECK(i32_data[y * 8 + x] == 7);
    }
    CHECK(r_i32.end_run().ok());
    CHECK(r_i32.shutdown().ok());
  }

  // 7. Non-contiguous strided input + validation failures.
  {
    std::vector<uint8_t> canvas(4 * 4 * 3, 0);
    for (int y = 1; y <= 2; ++y) {
      for (int x = 0; x < 4; ++x) {
        canvas[static_cast<size_t>((y * 4 + x) * 3 + 0)] = static_cast<uint8_t>(10 + x);
        canvas[static_cast<size_t>((y * 4 + x) * 3 + 1)] = static_cast<uint8_t>(20 + y);
        canvas[static_cast<size_t>((y * 4 + x) * 3 + 2)] = 99;
      }
    }
    lmflow::KernelRunner r("Unletterbox", 1, 1);
    CHECK(r.set_options_json(
              R"({"width":4,"height":2,"pad_top":1,"pad_bottom":1,"interpolation":"nearest"})")
              .ok());
    CHECK(r.initialize().ok());
    CHECK(r.begin_run().ok());
    CHECK(r.add_input(0, MakeStridedHwc(4, 4, 3, 40, 8, 2, canvas)).ok());
    CHECK(r.process(11).ok());
    auto out = r.try_next(0);
    CHECK(out.has_value());
    LMFlowBuffer buf{};
    CHECK(out->AsBuffer(&buf));
    CheckShape(buf, {2, 4, 3});
    CHECK(Pixel(buf, 0, 3)[0] == 13 && Pixel(buf, 1, 0)[1] == 22 && Pixel(buf, 1, 2)[2] == 99);
    CHECK(r.end_run().ok());
    CHECK(r.shutdown().ok());
  }

  // Strict option & payload validation.
  {
    bool threw = false;
    try {
      lmflow::KernelRunner zero_in("Unletterbox", 0, 1);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);
  }
  ExpectInitializeFailureN("Unletterbox", 3, "{}");
  ExpectInitializeFailureN("Unletterbox", 1, R"({"width":4})");
  ExpectInitializeFailureN("Unletterbox", 1, R"({"height":4})");
  ExpectInitializeFailureN("Unletterbox", 1, R"({"width":0,"height":4})");
  ExpectInitializeFailureN("Unletterbox", 1, R"({"pad_left":-1})");
  ExpectInitializeFailureN("Unletterbox", 1, R"({"layout":"bad"})");
  ExpectInitializeFailureN("Unletterbox", 1, R"({"interpolation":"cubic"})");
  ExpectInitializeFailureN("Unletterbox", 1, R"({"strip_metadata":"yes"})");
  // Missing metadata and no reference/target size.
  ExpectProcessFailure("Unletterbox", "{}", MakeHwc(4, 4, 3, std::vector<uint8_t>(48, 0)));
  // Bilinear rejected on I32.
  ExpectProcessFailure("Unletterbox",
                       R"({"width":4,"height":2,"pad_top":1,"pad_bottom":1,"interpolation":"bilinear"})",
                       MakeI32Tensor({4, 4}, std::vector<int32_t>(16, 1)));
  // Explicit pad leaves no active pixels.
  ExpectProcessFailure("Unletterbox", R"({"width":4,"height":2,"pad_top":2,"pad_bottom":2})",
                       MakeHwc(4, 4, 3, std::vector<uint8_t>(48, 0)));
  // Non-finite F32 inside active ROI rejected.
  const float nan_val = std::numeric_limits<float>::quiet_NaN();
  ExpectProcessFailure("Unletterbox", R"({"width":2,"height":2,"pad_top":0,"pad_bottom":0})",
                       MakeF32Plane(2, 2, 2, {1.0f, nan_val, 0.5f, 0.5f}));

  // 8. End-to-end Graph test: LetterboxResize -> ImageToTensor (NCHW) -> Unletterbox + Graph::reset().
  {
    const char* yaml = R"(
stats: full
input_ports: [raw]
output_ports: [restored_tensor]
nodes:
  - name: lb
    kernel: LetterboxResize
    input_ports: [raw]
    output_ports: [resized]
    options:
      width: 4
      height: 4
      pad_value: 0
  - name: to_tensor
    kernel: ImageToTensor
    input_ports: [resized]
    output_ports: [tensor]
    options:
      layout: NCHW
      mean: 0
      std: 255
  - name: unlb
    kernel: Unletterbox
    input_ports: [tensor]
    output_ports: [restored_tensor]
)";
    GraphPtr graph(lmflow_graph_new(), &lmflow_graph_free);
    CHECK(graph != nullptr);
    CHECK(lmflow_graph_init_from_yaml(graph.get(), yaml) == LMFLOW_OK);
    LMFlowPoller* poller = lmflow_graph_add_poller(graph.get(), "restored_tensor");
    CHECK(poller != nullptr);

    std::vector<uint8_t> frame(2 * 4 * 3, 255);
    const int counts[2] = {2, 1};
    for (int run = 0; run < 2; ++run) {
      if (run > 0) CHECK(lmflow_graph_reset(graph.get()) == LMFLOW_OK);
      CHECK(lmflow_graph_start(graph.get()) == LMFLOW_OK);
      LMFlowInput* raw_in = lmflow_graph_input(graph.get(), "raw");
      CHECK(raw_in != nullptr);
      for (int i = 0; i < counts[run]; ++i) {
        lmflow::Packet p = MakeHwc(2, 4, 3, frame).At(i);
        CHECK(p.SetMetadata("stream", "rgb0") == LMFLOW_OK);
        CHECK(lmflow_input_send(raw_in, p.release()) == LMFLOW_OK);
      }
      lmflow_input_free(raw_in);
      lmflow_graph_close_all_inputs(graph.get());

      int received = 0;
      while (true) {
        LMFlowPacket out_raw{};
        const LMFlowStatus st = lmflow_poller_next_status(poller, &out_raw);
        if (st == LMFLOW_ERR_CLOSED) break;
        CHECK(st == LMFLOW_OK);
        lmflow::Packet out = lmflow::Packet::Adopt(out_raw);
        LMFlowBuffer buf{};
        CHECK(out.AsBuffer(&buf));
        // Auto layout detects 3D CHW [3, 4, 4] via metadata canvas (4x4) -> restored [3, 2, 4].
        CheckShape(buf, {3, 2, 4});
        CHECK(buf.dtype == LMFLOW_DTYPE_F32);
        for (int k = 0; k < 3 * 2 * 4; ++k) {
          CheckNear(*TensorElement(buf, k), 1.0);
        }
        CHECK(!out.HasMetadata("pad_top"));
        const char* stream = nullptr;
        CHECK(out.Metadata("stream", &stream) && std::string(stream) == "rgb0");
        ++received;
      }
      CHECK(lmflow_graph_wait_done(graph.get()) == LMFLOW_OK);
      CHECK(received == counts[run]);
      CHECK(lmflow_graph_counter_value(graph.get(), "letterbox.images_processed") == counts[run]);
      CHECK(lmflow_graph_counter_value(graph.get(), "image_to_tensor.images_processed") ==
            counts[run]);
      CHECK(lmflow_graph_counter_value(graph.get(), "unletterbox.images_processed") == counts[run]);
    }
    lmflow_poller_free(poller);
  }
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
  TestGuidedFilterFull3x3ColorCovarianceOnCorrelatedRamp();
  TestGuidedFilterGrayscaleOracleAutoResizeRgbaGuideAndStrides();
  TestGaussianBlurU8F32ZeroCopyAndSymmetry();
  TestAlphaComposeModes();
  TestAlphaComposeThreeInputBackgroundReplacementAndBlur();
  TestUnletterboxModesLayoutsAndGraphRoundtrip();
  TestMattingOptionAndPayloadValidation();
  TestGraphSilhouettePipelineCountersAndReset();
  std::cout << "image_kernel_test: all assertions passed\n";
  return 0;
}
