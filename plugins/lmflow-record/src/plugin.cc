#include <lmflow/plugin.hpp>

#include "record_kernel.hpp"

namespace lmflow_record {
LMFLOW_REGISTER_KERNEL_AS(PacketRecorderKernel, "PacketRecorder");
LMFLOW_REGISTER_KERNEL_AS(PacketReplayerKernel, "PacketReplayer");
}  // namespace lmflow_record

LMFLOW_DEFINE_KERNEL_PLUGIN()
