#include <lmflow/plugin.hpp>

#include "jsonl_kernel.hpp"

namespace lmflow_jsonl {
LMFLOW_REGISTER_KERNEL_AS(JsonlSourceKernel, "JsonlSource");
LMFLOW_REGISTER_KERNEL_AS(JsonlSinkKernel, "JsonlSink");
}  // namespace lmflow_jsonl

LMFLOW_DEFINE_KERNEL_PLUGIN()
