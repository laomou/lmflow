#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <lmflow/flow.hpp>

namespace lmflow_image {

inline lmflow::Status ValidateHwcInput(lmflow::Context& context, const LMFlowBuffer& buffer) {
  LMFLOW_RET_CHECK_MSG(context, buffer.data != nullptr, "image buffer data is null");
  LMFLOW_RET_CHECK_MSG(context, buffer.ndim == 3, "image buffer must have ndim=3 (HWC)");
  LMFLOW_RET_CHECK_MSG(context, buffer.dtype == LMFLOW_DTYPE_U8,
                       "image buffer dtype must be U8");
  LMFLOW_RET_CHECK_MSG(context, buffer.device == LMFLOW_DEVICE_CPU,
                       "image buffer device must be CPU");
  for (int i = 0; i < 3; ++i) {
    LMFLOW_RET_CHECK_MSG(context, buffer.shape[i] > 0,
                         "image buffer dimensions must be positive");
    LMFLOW_RET_CHECK_MSG(context, buffer.strides[i] >= 0,
                         "image buffer strides must be non-negative byte strides");
  }
  return lmflow::Status::Ok();
}

inline uint8_t HwcValue(const LMFlowBuffer& buffer, int64_t y, int64_t x,
                            int64_t channel) {
  return *(static_cast<const uint8_t*>(buffer.data) + y * buffer.strides[0] +
           x * buffer.strides[1] + channel * buffer.strides[2]);
}

inline bool CheckedShapeElements(const int64_t* shape, int32_t ndim, size_t element_size,
                                 size_t* elements) {
  size_t count = 1;
  for (int32_t i = 0; i < ndim; ++i) {
    if (shape[i] <= 0) return false;
    const auto dim = static_cast<uint64_t>(shape[i]);
    if (dim > std::numeric_limits<size_t>::max() / count) return false;
    count *= static_cast<size_t>(dim);
  }
  if (count > std::numeric_limits<size_t>::max() / element_size) return false;
  *elements = count;
  return true;
}

inline uint8_t SampleBilinear(const LMFlowBuffer& input, int64_t resized_width,
                              int64_t resized_height, int64_t x, int64_t y,
                              int64_t channel) {
  const double src_x = (static_cast<double>(x) + 0.5) *
                           static_cast<double>(input.shape[1]) /
                           static_cast<double>(resized_width) -
                       0.5;
  const double src_y = (static_cast<double>(y) + 0.5) *
                           static_cast<double>(input.shape[0]) /
                           static_cast<double>(resized_height) -
                       0.5;
  const double clamped_x = std::clamp(src_x, 0.0, static_cast<double>(input.shape[1] - 1));
  const double clamped_y = std::clamp(src_y, 0.0, static_cast<double>(input.shape[0] - 1));
  const int64_t x0 = static_cast<int64_t>(std::floor(clamped_x));
  const int64_t y0 = static_cast<int64_t>(std::floor(clamped_y));
  const int64_t x1 = std::min(x0 + 1, input.shape[1] - 1);
  const int64_t y1 = std::min(y0 + 1, input.shape[0] - 1);
  const double wx = clamped_x - static_cast<double>(x0);
  const double wy = clamped_y - static_cast<double>(y0);

  const double top = (1.0 - wx) * HwcValue(input, y0, x0, channel) +
                     wx * HwcValue(input, y0, x1, channel);
  const double bottom = (1.0 - wx) * HwcValue(input, y1, x0, channel) +
                        wx * HwcValue(input, y1, x1, channel);
  const double value = std::round((1.0 - wy) * top + wy * bottom);
  return static_cast<uint8_t>(std::clamp(value, 0.0, 255.0));
}

struct NormalizationValues {
  bool per_channel = false;
  double scalar = 0.0;
  std::vector<double> channel;

  double At(size_t index) const {
    if (!per_channel) return scalar;
    return channel.size() == 1 ? channel[0] : channel[index];
  }
};

inline lmflow::Status ParseNormalization(lmflow::Context& context, const char* name,
                                         double default_value, bool require_nonzero,
                                         NormalizationValues* output) {
  output->per_channel = false;
  output->scalar = default_value;
  output->channel.clear();
  if (!context.HasOption(name)) return lmflow::Status::Ok();

  const size_t count = context.OptionCount(name);
  if (count == 0) {
    LMFLOW_RET_CHECK_MSG(context, context.RequireOption(name, &output->scalar) == LMFLOW_OK,
                         "normalization option must be numeric or a numeric array");
  } else {
    output->per_channel = true;
    output->channel.resize(count);
    const size_t actual = context.OptionArray(name, output->channel.data(), count);
    LMFLOW_RET_CHECK_MSG(context, actual == count,
                         "normalization option array could not be read");
    for (double value : output->channel) {
      LMFLOW_RET_CHECK_MSG(context, std::isfinite(value),
                           "normalization option values must be finite");
      LMFLOW_RET_CHECK_MSG(context, !require_nonzero || value != 0.0,
                           "normalization standard deviation must be non-zero");
    }
    return lmflow::Status::Ok();
  }

  LMFLOW_RET_CHECK_MSG(context, std::isfinite(output->scalar),
                       "normalization option value must be finite");
  LMFLOW_RET_CHECK_MSG(context, !require_nonzero || output->scalar != 0.0,
                       "normalization standard deviation must be non-zero");
  return lmflow::Status::Ok();
}

class LetterboxResizeKernel final : public lmflow::Kernel {
 public:
  lmflow::Status Initialize(lmflow::Context& context) override {
    pad_value_ = 0;
    emit_metadata_ = true;
    int64_t width = 0;
    int64_t height = 0;
    LMFLOW_RET_CHECK_MSG(context, context.RequireOption("width", &width) == LMFLOW_OK,
                         "width is required and must be an integer");
    LMFLOW_RET_CHECK_MSG(context, context.RequireOption("height", &height) == LMFLOW_OK,
                         "height is required and must be an integer");
    LMFLOW_RET_CHECK_MSG(context, width > 0 && height > 0,
                         "width and height must be positive");
    target_width_ = width;
    target_height_ = height;

    if (context.HasOption("pad_value")) {
      int64_t value = 0;
      LMFLOW_RET_CHECK_MSG(context, context.RequireOption("pad_value", &value) == LMFLOW_OK,
                           "pad_value must be an integer");
      LMFLOW_RET_CHECK_MSG(context, value >= 0 && value <= 255,
                           "pad_value must be in [0, 255]");
      pad_value_ = static_cast<uint8_t>(value);
    }
    if (context.HasOption("emit_metadata")) {
      LMFLOW_RET_CHECK_MSG(
          context, context.RequireOption("emit_metadata", &emit_metadata_) == LMFLOW_OK,
          "emit_metadata must be a boolean");
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status BeginRun(lmflow::Context& context) override {
    context.CounterAdd("images_processed", -static_cast<int64_t>(images_processed_));
    images_processed_ = 0;
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& context) override {
    lmflow::Packet input = context.TakeInput(0);
    LMFlowBuffer source{};
    LMFLOW_RET_CHECK_MSG(context, input.AsBuffer(&source),
                         "LetterboxResize input must be a Buffer packet");
    lmflow::Status validation = ValidateHwcInput(context, source);
    if (!validation.ok()) return validation;

    const int64_t input_width = source.shape[1];
    const int64_t input_height = source.shape[0];
    const int64_t channels = source.shape[2];
    const double scale = std::min(static_cast<double>(target_width_) / input_width,
                                  static_cast<double>(target_height_) / input_height);
    const long double scaled_width = static_cast<long double>(input_width) * scale;
    const long double scaled_height = static_cast<long double>(input_height) * scale;
    const int64_t resized_width = scaled_width >= target_width_
                                      ? target_width_
                                      : std::max<int64_t>(
                                            1, static_cast<int64_t>(scaled_width + 0.5L));
    const int64_t resized_height = scaled_height >= target_height_
                                       ? target_height_
                                       : std::max<int64_t>(
                                            1, static_cast<int64_t>(scaled_height + 0.5L));
    const int64_t pad_left = (target_width_ - resized_width) / 2;
    const int64_t pad_top = (target_height_ - resized_height) / 2;
    const int64_t pad_right = target_width_ - resized_width - pad_left;
    const int64_t pad_bottom = target_height_ - resized_height - pad_top;

    const int64_t output_shape[3] = {target_height_, target_width_, channels};
    size_t output_elements = 0;
    LMFLOW_RET_CHECK_MSG(
        context, CheckedShapeElements(output_shape, 3, sizeof(uint8_t), &output_elements),
        "LetterboxResize output shape is too large");
    LMFlowBuffer output{};
    lmflow::Packet packet =
        lmflow::Packet::NewBufferUninitialized(3, output_shape, LMFLOW_DTYPE_U8, &output);
    LMFLOW_RET_CHECK_MSG(context, !packet.IsEmpty() && output.data != nullptr,
                         "failed to allocate LetterboxResize output buffer");

    auto* output_data = static_cast<uint8_t*>(output.data);
    std::fill(output_data, output_data + output_elements, pad_value_);
    for (int64_t y = 0; y < resized_height; ++y) {
      for (int64_t x = 0; x < resized_width; ++x) {
        uint8_t* destination =
            output_data + ((pad_top + y) * target_width_ + pad_left + x) * channels;
        for (int64_t channel = 0; channel < channels; ++channel) {
          destination[channel] =
              SampleBilinear(source, resized_width, resized_height, x, y, channel);
        }
      }
    }

    if (emit_metadata_) {
      LMFLOW_RET_CHECK_MSG(context, packet.SetMetadata("scale", scale) == LMFLOW_OK,
                           "failed to attach letterbox scale metadata");
      LMFLOW_RET_CHECK_MSG(
          context, packet.SetMetadata("scaled_width", resized_width) == LMFLOW_OK,
          "failed to attach letterbox scaled_width metadata");
      LMFLOW_RET_CHECK_MSG(
          context, packet.SetMetadata("scaled_height", resized_height) == LMFLOW_OK,
          "failed to attach letterbox scaled_height metadata");
      LMFLOW_RET_CHECK_MSG(context, packet.SetMetadata("pad_left", pad_left) == LMFLOW_OK,
                           "failed to attach letterbox pad_left metadata");
      LMFLOW_RET_CHECK_MSG(context, packet.SetMetadata("pad_top", pad_top) == LMFLOW_OK,
                           "failed to attach letterbox pad_top metadata");
      LMFLOW_RET_CHECK_MSG(context, packet.SetMetadata("pad_right", pad_right) == LMFLOW_OK,
                           "failed to attach letterbox pad_right metadata");
      LMFLOW_RET_CHECK_MSG(context, packet.SetMetadata("pad_bottom", pad_bottom) == LMFLOW_OK,
                           "failed to attach letterbox pad_bottom metadata");
    }

    ++images_processed_;
    context.CounterAdd("images_processed", 1);
    context.Emit(0, std::move(packet));
    return lmflow::Status::Ok();
  }

  lmflow::Status EndRun(lmflow::Context&) override { return lmflow::Status::Ok(); }
  lmflow::Status Shutdown(lmflow::Context&) override { return lmflow::Status::Ok(); }

  static void GetContract(lmflow::Contract& contract) {
    contract.InputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
    contract.OutputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
  }

 private:
  int64_t target_width_ = 0;
  int64_t target_height_ = 0;
  uint8_t pad_value_ = 0;
  bool emit_metadata_ = true;
  uint64_t images_processed_ = 0;
};

class ImageToTensorKernel final : public lmflow::Kernel {
 public:
  lmflow::Status Initialize(lmflow::Context& context) override {
    bgr_to_rgb_ = false;
    std::string layout = "NCHW";
    if (context.HasOption("layout")) {
      const char* value = nullptr;
      LMFLOW_RET_CHECK_MSG(context, context.RequireOption("layout", &value) == LMFLOW_OK,
                           "layout must be a string");
      layout = value;
      for (char& character : layout) {
        character = static_cast<char>(std::toupper(static_cast<unsigned char>(character)));
      }
    }
    LMFLOW_RET_CHECK_MSG(context, layout == "NCHW" || layout == "NHWC",
                         "layout must be NCHW or NHWC");
    nchw_ = layout == "NCHW";

    lmflow::Status mean_status = ParseNormalization(context, "mean", 0.0, false, &mean_);
    if (!mean_status.ok()) return mean_status;
    lmflow::Status std_status = ParseNormalization(context, "std", 1.0, true, &std_);
    if (!std_status.ok()) return std_status;
    if (context.HasOption("bgr_to_rgb")) {
      LMFLOW_RET_CHECK_MSG(
          context, context.RequireOption("bgr_to_rgb", &bgr_to_rgb_) == LMFLOW_OK,
          "bgr_to_rgb must be a boolean");
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status BeginRun(lmflow::Context& context) override {
    context.CounterAdd("images_processed", -static_cast<int64_t>(images_processed_));
    images_processed_ = 0;
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& context) override {
    lmflow::Packet input = context.TakeInput(0);
    LMFlowBuffer source{};
    LMFLOW_RET_CHECK_MSG(context, input.AsBuffer(&source),
                         "ImageToTensor input must be a Buffer packet");
    lmflow::Status validation = ValidateHwcInput(context, source);
    if (!validation.ok()) return validation;

    const int64_t height = source.shape[0];
    const int64_t width = source.shape[1];
    const int64_t channels = source.shape[2];
    LMFLOW_RET_CHECK_MSG(
        context,
        !mean_.per_channel || mean_.channel.size() == 1 ||
            mean_.channel.size() == static_cast<size_t>(channels),
        "mean array length must be 1 or match the image channel count");
    LMFLOW_RET_CHECK_MSG(
        context,
        !std_.per_channel || std_.channel.size() == 1 ||
            std_.channel.size() == static_cast<size_t>(channels),
        "std array length must be 1 or match the image channel count");
    LMFLOW_RET_CHECK_MSG(context, !bgr_to_rgb_ || channels >= 3,
                         "bgr_to_rgb requires at least three channels");

    const int64_t output_shape[3] = {nchw_ ? channels : height,
                                     nchw_ ? height : width,
                                     nchw_ ? width : channels};
    size_t output_elements = 0;
    LMFLOW_RET_CHECK_MSG(
        context, CheckedShapeElements(output_shape, 3, sizeof(float), &output_elements),
        "ImageToTensor output shape is too large");
    LMFlowBuffer output{};
    lmflow::Packet packet =
        lmflow::Packet::NewBufferUninitialized(3, output_shape, LMFLOW_DTYPE_F32, &output);
    LMFLOW_RET_CHECK_MSG(context, !packet.IsEmpty() && output.data != nullptr,
                         "failed to allocate ImageToTensor output buffer");

    auto* output_data = static_cast<float*>(output.data);
    for (int64_t y = 0; y < height; ++y) {
      for (int64_t x = 0; x < width; ++x) {
        for (int64_t channel = 0; channel < channels; ++channel) {
          int64_t source_channel = channel;
          if (bgr_to_rgb_ && channel < 3) {
            source_channel = channel == 0 ? 2 : (channel == 2 ? 0 : channel);
          }
          const double value = (static_cast<double>(
                                   HwcValue(source, y, x, source_channel)) -
                               mean_.At(static_cast<size_t>(channel))) /
                               std_.At(static_cast<size_t>(channel));
          LMFLOW_RET_CHECK_MSG(context, std::isfinite(value),
                               "normalization produced a non-finite tensor value");
          const int64_t offset = nchw_ ? (channel * height + y) * width + x
                                       : (y * width + x) * channels + channel;
          const float tensor_value = static_cast<float>(value);
          LMFLOW_RET_CHECK_MSG(context, std::isfinite(tensor_value),
                               "normalization produced a non-finite tensor value");
          output_data[offset] = tensor_value;
        }
      }
    }

    ++images_processed_;
    context.CounterAdd("images_processed", 1);
    context.Emit(0, std::move(packet));
    return lmflow::Status::Ok();
  }

  lmflow::Status EndRun(lmflow::Context&) override { return lmflow::Status::Ok(); }
  lmflow::Status Shutdown(lmflow::Context&) override { return lmflow::Status::Ok(); }

  static void GetContract(lmflow::Contract& contract) {
    contract.InputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
    contract.OutputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
  }

 private:
  bool nchw_ = true;
  bool bgr_to_rgb_ = false;
  NormalizationValues mean_;
  NormalizationValues std_;
  uint64_t images_processed_ = 0;
};

}  // namespace lmflow_image
