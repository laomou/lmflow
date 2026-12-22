#include <lmflow/plugin.hpp>

#include "image_kernel.hpp"

namespace lmflow_image {
LMFLOW_REGISTER_KERNEL_AS(LetterboxResizeKernel, "LetterboxResize");
LMFLOW_REGISTER_KERNEL_AS(ImageToTensorKernel, "ImageToTensor");
}  // namespace lmflow_image

LMFLOW_DEFINE_KERNEL_PLUGIN()
