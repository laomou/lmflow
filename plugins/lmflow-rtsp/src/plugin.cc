#include <lmflow/plugin.hpp>

#include "rtsp_kernel.hpp"

namespace lmflow_rtsp {
LMFLOW_REGISTER_KERNEL_AS(RtspSourceKernel, "RtspSource");
}  // namespace lmflow_rtsp

LMFLOW_DEFINE_KERNEL_PLUGIN()
