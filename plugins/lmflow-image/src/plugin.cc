#include <lmflow/plugin.hpp>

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

LMFLOW_DEFINE_KERNEL_PLUGIN()
