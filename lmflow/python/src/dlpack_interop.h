#ifndef LMFLOW_PYTHON_DLPACK_INTEROP_H_
#define LMFLOW_PYTHON_DLPACK_INTEROP_H_

#include <pybind11/pybind11.h>

#include <cstdint>

#include "lmflow/flow.h"

namespace lmflow_python {

/// Register the canonical "lmflow.gpu.Buffer" custom type descriptor once.
void ensure_gpu_buffer_type_registered();

/// True when raw holds a validated LMFlowGpuBuffer custom packet.
bool is_gpu_buffer_packet(const LMFlowPacket& raw);

/// Return a Python dict describing an LMFlowGpuBuffer packet, or None if not a GPU buffer.
pybind11::object gpu_buffer_info_dict(const LMFlowPacket& raw);

/// Return the DLPack (device_type, device_id) tuple for a buffer or GPU buffer packet.
pybind11::tuple packet_dlpack_device(const LMFlowPacket& raw);

/// Export a buffer or host-mappable LMFlowGpuBuffer packet as a DLPack PyCapsule.
pybind11::capsule packet_to_dlpack(const LMFlowPacket& raw,
                                   const pybind11::object& stream,
                                   const pybind11::object& max_version,
                                   const pybind11::object& dl_device,
                                   const pybind11::object& copy);

/// Import a DLPack producer (or DLPack PyCapsule) into an owned LMFlowPacket (LMFLOW_TYPE_BUFFER).
/// Zero-copy when CPU/host-accessible and naturally aligned; otherwise safely copies into aligned storage.
LMFlowPacket packet_from_dlpack(const pybind11::object& obj, int64_t ts);

/// Import a contiguous CPU/host-pinned DLPack producer zero-copy as an LMFlowGpuBuffer custom packet.
LMFlowPacket gpu_buffer_packet_from_dlpack(const pybind11::object& obj, int64_t ts);

}  // namespace lmflow_python

#endif  // LMFLOW_PYTHON_DLPACK_INTEROP_H_
