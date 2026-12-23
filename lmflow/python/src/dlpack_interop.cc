#include "dlpack_interop.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "dlpack.h"
#include "lmflow/gpu_buffer.h"
#include "python_callback.h"

namespace py = pybind11;

namespace lmflow_python {
namespace {

constexpr const char* kDlTensorName = "dltensor";
constexpr const char* kUsedDlTensorName = "used_dltensor";
constexpr const char* kDlTensorVersionedName = "dltensor_versioned";
constexpr const char* kUsedDlTensorVersionedName = "used_dltensor_versioned";

[[noreturn]] void throw_buffer_error(const std::string& msg) {
  PyErr_SetString(PyExc_BufferError, msg.c_str());
  throw py::error_already_set();
}

DLDataType dltype_from_lmflow(int32_t dt) {
  switch (dt) {
    case LMFLOW_DTYPE_U8:  return DLDataType{kDLUInt, 8, 1};
    case LMFLOW_DTYPE_I8:  return DLDataType{kDLInt, 8, 1};
    case LMFLOW_DTYPE_U16: return DLDataType{kDLUInt, 16, 1};
    case LMFLOW_DTYPE_I16: return DLDataType{kDLInt, 16, 1};
    case LMFLOW_DTYPE_I32: return DLDataType{kDLInt, 32, 1};
    case LMFLOW_DTYPE_I64: return DLDataType{kDLInt, 64, 1};
    case LMFLOW_DTYPE_F16: return DLDataType{kDLFloat, 16, 1};
    case LMFLOW_DTYPE_F32: return DLDataType{kDLFloat, 32, 1};
    case LMFLOW_DTYPE_F64: return DLDataType{kDLFloat, 64, 1};
    default:
      throw py::value_error("unsupported LMFlowDType for DLPack export: " + std::to_string(dt));
  }
}

int32_t lmflow_dtype_from_dltype(DLDataType dt) {
  if (dt.lanes != 1) {
    throw py::value_error("DLPack vectorized lanes != 1 is not supported");
  }
  if (dt.code == kDLUInt && dt.bits == 8) return LMFLOW_DTYPE_U8;
  if (dt.code == kDLInt && dt.bits == 8) return LMFLOW_DTYPE_I8;
  if (dt.code == kDLUInt && dt.bits == 16) return LMFLOW_DTYPE_U16;
  if (dt.code == kDLInt && dt.bits == 16) return LMFLOW_DTYPE_I16;
  if (dt.code == kDLInt && dt.bits == 32) return LMFLOW_DTYPE_I32;
  if (dt.code == kDLInt && dt.bits == 64) return LMFLOW_DTYPE_I64;
  if (dt.code == kDLFloat && dt.bits == 16) return LMFLOW_DTYPE_F16;
  if (dt.code == kDLFloat && dt.bits == 32) return LMFLOW_DTYPE_F32;
  if (dt.code == kDLFloat && dt.bits == 64) return LMFLOW_DTYPE_F64;
  throw py::value_error(
      "unsupported DLPack dtype (code=" + std::to_string(dt.code) +
      ", bits=" + std::to_string(dt.bits) +
      "); supported: uint8/int8/uint16/int16/int32/int64/float16/float32/float64");
}

const char* gpu_handle_kind_name(uint32_t kind) {
  switch (kind) {
    case LMFLOW_GPU_HANDLE_VK_BUFFER:       return "vk_buffer";
    case LMFLOW_GPU_HANDLE_VK_IMAGE:        return "vk_image";
    case LMFLOW_GPU_HANDLE_AHARDWAREBUFFER: return "ahardwarebuffer";
    case LMFLOW_GPU_HANDLE_DMABUF:          return "dmabuf";
    case LMFLOW_GPU_HANDLE_IOSURFACE:       return "iosurface";
    case LMFLOW_GPU_HANDLE_OPENCL_MEM:      return "opencl_mem";
    case LMFLOW_GPU_HANDLE_HOST_BUFFER:     return "host_buffer";
    default:                                return "none";
  }
}

const char* gpu_memory_space_name(uint32_t space) {
  switch (space) {
    case LMFLOW_GPU_MEMORY_DEVICE_LOCAL: return "device_local";
    case LMFLOW_GPU_MEMORY_UNIFIED:      return "unified";
    case LMFLOW_GPU_MEMORY_HOST_PINNED:  return "host_pinned";
    default:                             return "unknown";
  }
}

const char* gpu_format_name(uint32_t fmt) {
  switch (fmt) {
    case LMFLOW_GPU_FORMAT_TENSOR:  return "tensor";
    case LMFLOW_GPU_FORMAT_R8:      return "r8";
    case LMFLOW_GPU_FORMAT_RGB8:    return "rgb8";
    case LMFLOW_GPU_FORMAT_RGBA8:   return "rgba8";
    case LMFLOW_GPU_FORMAT_BGR8:    return "bgr8";
    case LMFLOW_GPU_FORMAT_BGRA8:   return "bgra8";
    case LMFLOW_GPU_FORMAT_NV12:    return "nv12";
    case LMFLOW_GPU_FORMAT_NV21:    return "nv21";
    case LMFLOW_GPU_FORMAT_I420:    return "i420";
    case LMFLOW_GPU_FORMAT_RGB_F32: return "rgb_f32";
    case LMFLOW_GPU_FORMAT_RGB_F16: return "rgb_f16";
    default:                        return "unknown";
  }
}

const char* gpu_layout_name(uint32_t layout) {
  switch (layout) {
    case LMFLOW_GPU_LAYOUT_LINEAR:  return "linear";
    case LMFLOW_GPU_LAYOUT_NHWC:    return "nhwc";
    case LMFLOW_GPU_LAYOUT_NCHW:    return "nchw";
    case LMFLOW_GPU_LAYOUT_OPTIMAL: return "optimal";
    default:                        return "unknown";
  }
}

const char* gpu_sync_kind_name(uint32_t kind) {
  switch (kind) {
    case LMFLOW_GPU_SYNC_NONE:         return "none";
    case LMFLOW_GPU_SYNC_VK_TIMELINE:  return "vk_timeline";
    case LMFLOW_GPU_SYNC_FD:           return "sync_fd";
    case LMFLOW_GPU_SYNC_OPENCL_EVENT: return "opencl_event";
    case LMFLOW_GPU_SYNC_CALLBACK:     return "callback";
    default:                           return "unknown";
  }
}

bool gpu_buffer_has_host_access(const LMFlowGpuBuffer& gpu) {
  if (gpu.host_ptr != nullptr) return true;
  if (gpu.handle_kind == LMFLOW_GPU_HANDLE_HOST_BUFFER &&
      gpu.handle.host_buffer.ptr != nullptr) {
    return true;
  }
  return gpu.host_map != nullptr;
}

const LMFlowGpuBuffer* extract_gpu_buffer(const LMFlowPacket& raw) {
  if (!raw.payload || raw.type_id != lmflow_gpu_buffer_type_id()) {
    return nullptr;
  }
  const auto* gpu = static_cast<const LMFlowGpuBuffer*>(raw.payload);
  if (lmflow_gpu_buffer_validate(gpu) != LMFLOW_OK) {
    return nullptr;
  }
  return gpu;
}

bool extract_gpu_tensor_layout(const LMFlowGpuBuffer& gpu,
                               int32_t& out_dtype,
                               std::vector<int64_t>& out_shape,
                               std::vector<int64_t>& out_byte_strides,
                               std::string& err) {
  out_shape.clear();
  out_byte_strides.clear();

  if (gpu.format == LMFLOW_GPU_FORMAT_NV12 ||
      gpu.format == LMFLOW_GPU_FORMAT_NV21 ||
      gpu.format == LMFLOW_GPU_FORMAT_I420) {
    err = "multi-planar YUV LMFlowGpuBuffer format (" +
          std::string(gpu_format_name(gpu.format)) +
          ") cannot be exported as a single strided DLPack tensor";
    return false;
  }

  if (gpu.format == LMFLOW_GPU_FORMAT_TENSOR) {
    if (gpu.ndim == 0 || gpu.ndim > LMFLOW_GPU_MAX_NDIM) {
      err = "LMFlowGpuBuffer tensor has invalid ndim=" + std::to_string(gpu.ndim);
      return false;
    }
    out_dtype = gpu.dtype;
    const size_t itemsize = lmflow_dtype_size(out_dtype);
    if (itemsize == 0) {
      err = "LMFlowGpuBuffer tensor has unsupported dtype=" + std::to_string(out_dtype);
      return false;
    }
    out_shape.resize(gpu.ndim);
    out_byte_strides.resize(gpu.ndim);
    int64_t stride = static_cast<int64_t>(itemsize);
    for (int i = static_cast<int>(gpu.ndim) - 1; i >= 0; --i) {
      if (gpu.tensor_shape[i] < 0) {
        err = "LMFlowGpuBuffer tensor has negative dimension";
        return false;
      }
      out_shape[static_cast<size_t>(i)] = gpu.tensor_shape[i];
      out_byte_strides[static_cast<size_t>(i)] = stride;
      if (gpu.tensor_shape[i] > 0) {
        if (stride > std::numeric_limits<int64_t>::max() / gpu.tensor_shape[i]) {
          err = "LMFlowGpuBuffer tensor byte stride overflow";
          return false;
        }
        stride *= gpu.tensor_shape[i];
      }
    }
    return true;
  }

  uint32_t channels = 0;
  int32_t dtype = LMFLOW_DTYPE_U8;
  switch (gpu.format) {
    case LMFLOW_GPU_FORMAT_R8:
      channels = 1;
      dtype = LMFLOW_DTYPE_U8;
      break;
    case LMFLOW_GPU_FORMAT_RGB8:
    case LMFLOW_GPU_FORMAT_BGR8:
      channels = 3;
      dtype = LMFLOW_DTYPE_U8;
      break;
    case LMFLOW_GPU_FORMAT_RGBA8:
    case LMFLOW_GPU_FORMAT_BGRA8:
      channels = 4;
      dtype = LMFLOW_DTYPE_U8;
      break;
    case LMFLOW_GPU_FORMAT_RGB_F32:
      channels = 3;
      dtype = LMFLOW_DTYPE_F32;
      break;
    case LMFLOW_GPU_FORMAT_RGB_F16:
      channels = 3;
      dtype = LMFLOW_DTYPE_F16;
      break;
    default:
      err = "unsupported LMFlowGpuBuffer format for DLPack export: " +
            std::string(gpu_format_name(gpu.format));
      return false;
  }

  if (gpu.width == 0 || gpu.height == 0) {
    err = "LMFlowGpuBuffer image has zero width or height";
    return false;
  }
  out_dtype = dtype;
  const int64_t elem_bytes = static_cast<int64_t>(lmflow_dtype_size(dtype));
  const int64_t min_row_bytes =
      static_cast<int64_t>(gpu.width) * static_cast<int64_t>(channels) * elem_bytes;
  int64_t row_bytes = min_row_bytes;
  if (gpu.plane_count >= 1 && gpu.planes[0].stride > 0) {
    row_bytes = static_cast<int64_t>(gpu.planes[0].stride);
    if (row_bytes < min_row_bytes) {
      err = "LMFlowGpuBuffer plane stride is smaller than packed row width";
      return false;
    }
  }
  if (channels == 1) {
    out_shape = {static_cast<int64_t>(gpu.height), static_cast<int64_t>(gpu.width)};
    out_byte_strides = {row_bytes, elem_bytes};
  } else {
    out_shape = {
        static_cast<int64_t>(gpu.height),
        static_cast<int64_t>(gpu.width),
        static_cast<int64_t>(channels),
    };
    out_byte_strides = {row_bytes, static_cast<int64_t>(channels) * elem_bytes, elem_bytes};
  }
  return true;
}

// Compute tight C-contiguous byte size for a shape + dtype.
bool checked_total_elements(const std::vector<int64_t>& shape, size_t& out_elems) {
  size_t total = 1;
  for (int64_t dim : shape) {
    if (dim < 0) return false;
    if (dim == 0) {
      out_elems = 0;
      return true;
    }
    const size_t udim = static_cast<size_t>(dim);
    if (total > std::numeric_limits<size_t>::max() / udim) return false;
    total *= udim;
  }
  out_elems = total;
  return true;
}

// Copy an arbitrarily strided buffer into tight C-contiguous storage.
void copy_strided_to_contiguous(const uint8_t* src,
                                uint8_t* dst,
                                const std::vector<int64_t>& shape,
                                const std::vector<int64_t>& byte_strides,
                                size_t itemsize,
                                size_t dim,
                                size_t& dst_offset) {
  if (dim == shape.size()) {
    std::memcpy(dst + dst_offset, src, itemsize);
    dst_offset += itemsize;
    return;
  }
  const int64_t count = shape[dim];
  const int64_t stride = byte_strides[dim];
  for (int64_t i = 0; i < count; ++i) {
    copy_strided_to_contiguous(src + i * stride, dst, shape, byte_strides, itemsize, dim + 1,
                               dst_offset);
  }
}

struct ExportedDlpackContext {
  LMFlowPacket retained_packet{nullptr, 0, LMFLOW_TS_UNSET, nullptr, nullptr};
  bool has_packet = false;

  // Optional shared keep-alive for locally adopted DLPack GPU packets that
  // have not yet entered a graph (owner == nullptr).
  std::shared_ptr<void> retained_adopted_gpu_owner;

  // Optional GPU host_unmap callback if exported via LMFlowGpuBuffer::host_map.
  LMFlowGpuHostUnmapFn gpu_unmap = nullptr;
  void* gpu_owner_ctx = nullptr;
  void* gpu_mapped_ptr = nullptr;

  // Owned contiguous copy when copy=True.
  std::vector<uint8_t> copied_bytes;

  std::vector<int64_t> shape;
  std::vector<int64_t> elem_strides;

  ~ExportedDlpackContext() {
    if (gpu_unmap && gpu_mapped_ptr) {
      gpu_unmap(gpu_owner_ctx, gpu_mapped_ptr);
    }
    if (has_packet) {
      lmflow_packet_drop(&retained_packet);
    }
    retained_adopted_gpu_owner.reset();
  }
};

void legacy_dlpack_deleter(DLManagedTensor* self) {
  if (!self) return;
  auto* ctx = static_cast<ExportedDlpackContext*>(self->manager_ctx);
  delete ctx;
  delete self;
}

void versioned_dlpack_deleter(DLManagedTensorVersioned* self) {
  if (!self) return;
  auto* ctx = static_cast<ExportedDlpackContext*>(self->manager_ctx);
  delete ctx;
  delete self;
}

void legacy_capsule_destructor(PyObject* cap) {
  if (PyCapsule_IsValid(cap, kDlTensorName)) {
    auto* managed = static_cast<DLManagedTensor*>(PyCapsule_GetPointer(cap, kDlTensorName));
    if (managed && managed->deleter) {
      managed->deleter(managed);
    }
  }
}

void versioned_capsule_destructor(PyObject* cap) {
  if (PyCapsule_IsValid(cap, kDlTensorVersionedName)) {
    auto* managed = static_cast<DLManagedTensorVersioned*>(
        PyCapsule_GetPointer(cap, kDlTensorVersionedName));
    if (managed && managed->deleter) {
      managed->deleter(managed);
    }
  }
}

bool parse_use_versioned(const py::object& max_version) {
  if (max_version.is_none()) return false;
  if (!py::isinstance<py::tuple>(max_version)) {
    throw py::type_error("max_version must be a (major, minor) tuple or None");
  }
  auto tup = max_version.cast<py::tuple>();
  if (tup.size() != 2) {
    throw py::value_error("max_version must be a 2-tuple of (major, minor)");
  }
  int major = tup[0].cast<int>();
  (void)tup[1].cast<int>();
  return major >= 1;
}

void validate_dl_device_request(const py::object& dl_device, DLDevice expected) {
  if (dl_device.is_none()) return;
  if (!py::isinstance<py::tuple>(dl_device)) {
    throw py::type_error("dl_device must be a (device_type, device_id) tuple or None");
  }
  auto tup = dl_device.cast<py::tuple>();
  if (tup.size() != 2) {
    throw py::value_error("dl_device must be a 2-tuple of (device_type, device_id)");
  }
  int req_type = tup[0].cast<int>();
  int req_id = tup[1].cast<int>();
  if (req_type != static_cast<int>(expected.device_type) || req_id != expected.device_id) {
    throw_buffer_error("cross-device DLPack export is not supported: requested (" +
                       std::to_string(req_type) + ", " + std::to_string(req_id) +
                       "), buffer resides on (" +
                       std::to_string(static_cast<int>(expected.device_type)) + ", " +
                       std::to_string(expected.device_id) + ")");
  }
}

struct ImportedDlpackOwner {
  DLManagedTensor* legacy = nullptr;
  DLManagedTensorVersioned* versioned = nullptr;

  void release_now() noexcept {
    if (legacy) {
      auto* m = legacy;
      legacy = nullptr;
      if (m->deleter) m->deleter(m);
    }
    if (versioned) {
      auto* m = versioned;
      versioned = nullptr;
      if (m->deleter) m->deleter(m);
    }
  }

  ~ImportedDlpackOwner() { release_now(); }
};

void release_imported_dlpack_callback(void* user_data) noexcept {
  auto* raw_owner = static_cast<ImportedDlpackOwner*>(user_data);
  if (!raw_owner) return;
  // Run producer's DLPack deleter under GIL safety guard because Python-backed
  // DLPack producers (e.g. NumPy, custom ctypes capsules) may Py_DECREF inside
  // their deleter when invoked from a C++/Rust worker thread.
  lmflow_python::callback::run_void_manual(
      "dlpack.release", "lmflow: DLPack buffer release callback raised an exception",
      [&] {
        std::unique_ptr<ImportedDlpackOwner> owner(raw_owner);
        owner->release_now();
      });
}

struct AcquiredDlpackTensor {
  std::unique_ptr<ImportedDlpackOwner> owner;
  const DLTensor* tensor = nullptr;
};

AcquiredDlpackTensor acquire_dlpack_tensor(const py::object& obj) {
  py::object cap_obj;
  if (PyCapsule_CheckExact(obj.ptr())) {
    cap_obj = obj;
  } else {
    if (!py::hasattr(obj, "__dlpack__")) {
      throw py::type_error("object does not implement the DLPack protocol (__dlpack__)");
    }
    py::object dlpack_fn = obj.attr("__dlpack__");
    try {
      cap_obj = dlpack_fn(py::arg("max_version") = py::make_tuple(1, 0));
    } catch (py::error_already_set& err) {
      if (err.matches(PyExc_TypeError)) {
        // Legacy DLPack producers (Python 3.8 / NumPy 1.22-1.26 / older frameworks)
        // only accept __dlpack__(stream=None).
        cap_obj = dlpack_fn();
      } else {
        throw;
      }
    }
  }

  if (!PyCapsule_CheckExact(cap_obj.ptr())) {
    throw py::type_error("__dlpack__() did not return a PyCapsule");
  }

  auto owner = std::make_unique<ImportedDlpackOwner>();
  const DLTensor* tensor = nullptr;

  if (PyCapsule_IsValid(cap_obj.ptr(), kDlTensorVersionedName)) {
    auto* managed = static_cast<DLManagedTensorVersioned*>(
        PyCapsule_GetPointer(cap_obj.ptr(), kDlTensorVersionedName));
    if (!managed) {
      throw py::value_error("empty DLPack versioned capsule");
    }
    if (PyCapsule_SetName(cap_obj.ptr(), kUsedDlTensorVersionedName) != 0) {
      throw py::error_already_set();
    }
    owner->versioned = managed;
    if (managed->version.major != DLPACK_MAJOR_VERSION) {
      throw_buffer_error("unsupported DLPack major version: " +
                         std::to_string(managed->version.major));
    }
    tensor = &managed->dl_tensor;
  } else if (PyCapsule_IsValid(cap_obj.ptr(), kDlTensorName)) {
    auto* managed = static_cast<DLManagedTensor*>(
        PyCapsule_GetPointer(cap_obj.ptr(), kDlTensorName));
    if (!managed) {
      throw py::value_error("empty DLPack capsule");
    }
    if (PyCapsule_SetName(cap_obj.ptr(), kUsedDlTensorName) != 0) {
      throw py::error_already_set();
    }
    owner->legacy = managed;
    tensor = &managed->dl_tensor;
  } else if (PyCapsule_IsValid(cap_obj.ptr(), kUsedDlTensorName) ||
             PyCapsule_IsValid(cap_obj.ptr(), kUsedDlTensorVersionedName)) {
    throw py::value_error("DLPack capsule has already been consumed");
  } else {
    throw py::value_error(
        "expected a DLPack PyCapsule named 'dltensor' or 'dltensor_versioned'");
  }

  return AcquiredDlpackTensor{std::move(owner), tensor};
}

bool is_host_accessible_device(DLDeviceType dev) {
  return dev == kDLCPU || dev == kDLCUDAHost || dev == kDLROCMHost;
}

struct AdoptedGpuBufferPayload {
  LMFlowGpuBuffer gpu;
  std::shared_ptr<ImportedDlpackOwner> dlpack_owner;
};
static_assert(offsetof(AdoptedGpuBufferPayload, gpu) == 0,
              "LMFlowGpuBuffer must be at offset 0 of AdoptedGpuBufferPayload");

void release_adopted_gpu_buffer(void* payload) noexcept {
  delete static_cast<AdoptedGpuBufferPayload*>(payload);
}

}  // namespace

void ensure_gpu_buffer_type_registered() {
  static const int status = lmflow_gpu_buffer_register_type();
  (void)status;
}

bool is_gpu_buffer_packet(const LMFlowPacket& raw) {
  return extract_gpu_buffer(raw) != nullptr;
}

py::object gpu_buffer_info_dict(const LMFlowPacket& raw) {
  const LMFlowGpuBuffer* gpu = extract_gpu_buffer(raw);
  if (!gpu) return py::none();

  py::dict d;
  d["handle_kind"] = std::string(gpu_handle_kind_name(gpu->handle_kind));
  d["memory_space"] = std::string(gpu_memory_space_name(gpu->memory_space));
  d["format"] = std::string(gpu_format_name(gpu->format));
  d["layout"] = std::string(gpu_layout_name(gpu->layout));
  d["sync_kind"] = std::string(gpu_sync_kind_name(gpu->sync.kind));
  d["dtype"] = static_cast<int>(gpu->dtype);
  d["width"] = gpu->width;
  d["height"] = gpu->height;
  d["channels"] = gpu->channels;
  d["ndim"] = gpu->ndim;
  py::tuple shape(gpu->ndim);
  for (uint32_t i = 0; i < gpu->ndim; ++i) {
    shape[i] = py::int_(gpu->tensor_shape[i]);
  }
  d["shape"] = shape;
  d["byte_size"] = gpu->byte_size;
  d["flags"] = gpu->flags;
  d["has_host_access"] = gpu_buffer_has_host_access(*gpu);
  return d;
}

py::tuple packet_dlpack_device(const LMFlowPacket& raw) {
  LMFlowBuffer buf{};
  if (lmflow_packet_as_buffer(&raw, &buf)) {
    return py::make_tuple(static_cast<int>(kDLCPU), 0);
  }
  if (const LMFlowGpuBuffer* gpu = extract_gpu_buffer(raw)) {
    if (gpu_buffer_has_host_access(*gpu)) {
      return py::make_tuple(static_cast<int>(kDLCPU), 0);
    }
    if (gpu->handle_kind == LMFLOW_GPU_HANDLE_VK_BUFFER ||
        gpu->handle_kind == LMFLOW_GPU_HANDLE_VK_IMAGE) {
      return py::make_tuple(static_cast<int>(kDLVulkan), 0);
    }
    if (gpu->handle_kind == LMFLOW_GPU_HANDLE_OPENCL_MEM) {
      return py::make_tuple(static_cast<int>(kDLOpenCL), 0);
    }
    throw_buffer_error("LMFlowGpuBuffer handle_kind=" +
                       std::string(gpu_handle_kind_name(gpu->handle_kind)) +
                       " is not supported for DLPack");
  }
  throw_buffer_error(
      "this packet does not hold an LMFlowBuffer or LMFlowGpuBuffer payload");
}

py::capsule packet_to_dlpack(const LMFlowPacket& raw,
                             const py::object& stream,
                             const py::object& max_version,
                             const py::object& dl_device,
                             const py::object& copy) {
  (void)stream;  // CPU / host-mapped sync uses lmflow_gpu_buffer_wait below.
  const bool use_versioned = parse_use_versioned(max_version);
  const bool request_copy = !copy.is_none() && copy.cast<bool>();
  const DLDevice cpu_device{kDLCPU, 0};

  auto ctx = std::make_unique<ExportedDlpackContext>();
  void* data_ptr = nullptr;
  int32_t lm_dtype = 0;
  std::vector<int64_t> byte_strides;

  LMFlowBuffer buf{};
  if (lmflow_packet_as_buffer(&raw, &buf)) {
    validate_dl_device_request(dl_device, cpu_device);
    lm_dtype = buf.dtype;
    const size_t itemsize = lmflow_dtype_size(lm_dtype);
    if (itemsize == 0) {
      throw py::value_error("unsupported LMFlowBuffer dtype for DLPack export");
    }
    ctx->shape.assign(buf.shape, buf.shape + buf.ndim);
    byte_strides.assign(buf.strides, buf.strides + buf.ndim);

    if (request_copy) {
      size_t total_elems = 0;
      if (!checked_total_elements(ctx->shape, total_elems) ||
          total_elems > std::numeric_limits<size_t>::max() / itemsize) {
        throw std::overflow_error("DLPack copy buffer size overflow");
      }
      ctx->copied_bytes.resize(total_elems * itemsize);
      if (total_elems > 0) {
        size_t dst_offset = 0;
        copy_strided_to_contiguous(static_cast<const uint8_t*>(buf.data),
                                   ctx->copied_bytes.data(), ctx->shape, byte_strides, itemsize,
                                   0, dst_offset);
      }
      data_ptr = ctx->copied_bytes.empty() ? nullptr : ctx->copied_bytes.data();
      // Contiguous element strides.
      ctx->elem_strides.resize(ctx->shape.size());
      int64_t st = 1;
      for (int i = static_cast<int>(ctx->shape.size()) - 1; i >= 0; --i) {
        ctx->elem_strides[static_cast<size_t>(i)] = st;
        st *= std::max<int64_t>(ctx->shape[static_cast<size_t>(i)], 1);
      }
    } else {
      ctx->elem_strides.resize(ctx->shape.size());
      for (size_t i = 0; i < ctx->shape.size(); ++i) {
        if (ctx->shape[i] <= 1) {
          ctx->elem_strides[i] =
              (byte_strides[i] % static_cast<int64_t>(itemsize) == 0)
                  ? (byte_strides[i] / static_cast<int64_t>(itemsize))
                  : 0;
        } else {
          if (byte_strides[i] % static_cast<int64_t>(itemsize) != 0) {
            throw_buffer_error("cannot zero-copy export LMFlowBuffer with non-element-multiple "
                               "byte stride via DLPack (pass copy=True)");
          }
          ctx->elem_strides[i] = byte_strides[i] / static_cast<int64_t>(itemsize);
        }
      }
      ctx->retained_packet = lmflow_packet_clone(&raw);
      if (!ctx->retained_packet.owner) {
        throw std::runtime_error(std::string("DLPack packet retain failed: ") +
                                 lmflow_last_error());
      }
      ctx->has_packet = true;
      data_ptr = buf.data;
    }
  } else if (const LMFlowGpuBuffer* gpu = extract_gpu_buffer(raw)) {
    if (!gpu_buffer_has_host_access(*gpu)) {
      throw_buffer_error("LMFlowGpuBuffer handle_kind=" +
                         std::string(gpu_handle_kind_name(gpu->handle_kind)) +
                         " has no host_ptr or host_map callback for DLPack export");
    }
    validate_dl_device_request(dl_device, cpu_device);

    std::string layout_err;
    if (!extract_gpu_tensor_layout(*gpu, lm_dtype, ctx->shape, byte_strides, layout_err)) {
      throw_buffer_error(layout_err);
    }
    const size_t itemsize = lmflow_dtype_size(lm_dtype);

    // Wait for GPU producer completion without holding the GIL.
    int wait_st = LMFLOW_OK;
    {
      py::gil_scoped_release release;
      wait_st = lmflow_gpu_buffer_wait(gpu, std::numeric_limits<uint64_t>::max());
    }
    if (wait_st != LMFLOW_OK) {
      throw_buffer_error("lmflow_gpu_buffer_wait failed (status=" + std::to_string(wait_st) + ")");
    }

    // Retain the backing payload FIRST so owner_ctx / data stays alive while mapped or exported.
    if (raw.owner != nullptr) {
      ctx->retained_packet = lmflow_packet_clone(&raw);
      if (!ctx->retained_packet.owner) {
        throw std::runtime_error(std::string("DLPack GPU packet retain failed: ") +
                                 lmflow_last_error());
      }
      ctx->has_packet = true;
    } else if (raw.drop_fn == &release_adopted_gpu_buffer) {
      const auto* box = static_cast<const AdoptedGpuBufferPayload*>(raw.payload);
      ctx->retained_adopted_gpu_owner = box->dlpack_owner;
    } else {
      throw_buffer_error(
          "cannot zero-copy export an unowned foreign LMFlowGpuBuffer packet via DLPack");
    }

    void* src_ptr = nullptr;
    if (gpu->host_ptr != nullptr) {
      src_ptr = gpu->host_ptr;
    } else if (gpu->handle_kind == LMFLOW_GPU_HANDLE_HOST_BUFFER &&
               gpu->handle.host_buffer.ptr != nullptr) {
      src_ptr = gpu->handle.host_buffer.ptr;
    } else {
      void* mapped = nullptr;
      size_t mapped_bytes = 0;
      const int map_st = gpu->host_map(gpu->owner_ctx, &mapped, &mapped_bytes);
      if (map_st != LMFLOW_OK || !mapped) {
        throw_buffer_error("LMFlowGpuBuffer host_map failed (status=" +
                           std::to_string(map_st) + ")");
      }
      ctx->gpu_unmap = gpu->host_unmap;
      ctx->gpu_owner_ctx = gpu->owner_ctx;
      ctx->gpu_mapped_ptr = mapped;
      src_ptr = mapped;
    }

    if (request_copy) {
      size_t total_elems = 0;
      if (!checked_total_elements(ctx->shape, total_elems) ||
          total_elems > std::numeric_limits<size_t>::max() / itemsize) {
        throw std::overflow_error("DLPack GPU copy size overflow");
      }
      ctx->copied_bytes.resize(total_elems * itemsize);
      if (total_elems > 0) {
        size_t dst_offset = 0;
        copy_strided_to_contiguous(static_cast<const uint8_t*>(src_ptr),
                                   ctx->copied_bytes.data(), ctx->shape, byte_strides, itemsize,
                                   0, dst_offset);
      }
      // Unmap and release retained packet early since we copied bytes.
      if (ctx->gpu_unmap && ctx->gpu_mapped_ptr) {
        ctx->gpu_unmap(ctx->gpu_owner_ctx, ctx->gpu_mapped_ptr);
        ctx->gpu_unmap = nullptr;
        ctx->gpu_mapped_ptr = nullptr;
      }
      if (ctx->has_packet) {
        lmflow_packet_drop(&ctx->retained_packet);
        ctx->has_packet = false;
      }
      ctx->retained_adopted_gpu_owner.reset();

      data_ptr = ctx->copied_bytes.empty() ? nullptr : ctx->copied_bytes.data();
      ctx->elem_strides.resize(ctx->shape.size());
      int64_t st = 1;
      for (int i = static_cast<int>(ctx->shape.size()) - 1; i >= 0; --i) {
        ctx->elem_strides[static_cast<size_t>(i)] = st;
        st *= std::max<int64_t>(ctx->shape[static_cast<size_t>(i)], 1);
      }
    } else {
      ctx->elem_strides.resize(ctx->shape.size());
      for (size_t i = 0; i < ctx->shape.size(); ++i) {
        if (ctx->shape[i] <= 1) {
          ctx->elem_strides[i] =
              (byte_strides[i] % static_cast<int64_t>(itemsize) == 0)
                  ? (byte_strides[i] / static_cast<int64_t>(itemsize))
                  : 0;
        } else {
          if (byte_strides[i] % static_cast<int64_t>(itemsize) != 0) {
            throw_buffer_error(
                "cannot zero-copy export LMFlowGpuBuffer with non-element-multiple row stride "
                "(pass copy=True)");
          }
          ctx->elem_strides[i] = byte_strides[i] / static_cast<int64_t>(itemsize);
        }
      }
      data_ptr = src_ptr;
    }
  } else {
    throw_buffer_error(
        "this packet does not hold an LMFlowBuffer or LMFlowGpuBuffer payload");
  }

  DLTensor dl{};
  dl.data = data_ptr;
  dl.device = cpu_device;
  dl.ndim = static_cast<int32_t>(ctx->shape.size());
  dl.dtype = dltype_from_lmflow(lm_dtype);
  dl.shape = ctx->shape.empty() ? nullptr : ctx->shape.data();
  dl.strides = ctx->elem_strides.empty() ? nullptr : ctx->elem_strides.data();
  dl.byte_offset = 0;

  if (use_versioned) {
    auto managed = std::make_unique<DLManagedTensorVersioned>();
    managed->version = DLPackVersion{DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION};
    managed->manager_ctx = ctx.get();
    managed->deleter = &versioned_dlpack_deleter;
    managed->flags =
        DLPACK_FLAG_BITMASK_READ_ONLY | (request_copy ? DLPACK_FLAG_BITMASK_IS_COPIED : 0ULL);
    managed->dl_tensor = dl;
    PyObject* cap = PyCapsule_New(managed.get(), kDlTensorVersionedName,
                                  &versioned_capsule_destructor);
    if (!cap) throw py::error_already_set();
    ctx.release();
    managed.release();
    return py::reinterpret_steal<py::capsule>(cap);
  }

  auto managed = std::make_unique<DLManagedTensor>();
  managed->dl_tensor = dl;
  managed->manager_ctx = ctx.get();
  managed->deleter = &legacy_dlpack_deleter;
  PyObject* cap = PyCapsule_New(managed.get(), kDlTensorName, &legacy_capsule_destructor);
  if (!cap) throw py::error_already_set();
  ctx.release();
  managed.release();
  return py::reinterpret_steal<py::capsule>(cap);
}

LMFlowPacket packet_from_dlpack(const py::object& obj, int64_t ts) {
  AcquiredDlpackTensor acquired = acquire_dlpack_tensor(obj);
  const DLTensor& t = *acquired.tensor;

  if (!is_host_accessible_device(t.device.device_type)) {
    throw_buffer_error(
        "Packet.from_dlpack only accepts host-accessible devices (kDLCPU / kDLCUDAHost / "
        "kDLROCMHost); got device_type=" +
        std::to_string(static_cast<int>(t.device.device_type)) +
        ", device_id=" + std::to_string(t.device.device_id));
  }
  if (t.ndim < 1 || t.ndim > LMFLOW_MAX_DIMS) {
    throw py::value_error("DLPack ndim must be in 1..=" + std::to_string(LMFLOW_MAX_DIMS) +
                          ", got " + std::to_string(t.ndim));
  }
  if (!t.shape) {
    throw py::value_error("DLPack tensor has null shape pointer");
  }

  const int32_t lm_dtype = lmflow_dtype_from_dltype(t.dtype);
  const size_t itemsize = lmflow_dtype_size(lm_dtype);
  const size_t alignment = lmflow_dtype_align(lm_dtype);
  if (itemsize == 0 || alignment == 0) {
    throw py::value_error("unsupported DLPack dtype size/alignment");
  }

  LMFlowBuffer buf{};
  buf.ndim = t.ndim;
  buf.dtype = lm_dtype;
  buf.flags = LMFLOW_BUF_FLAG_READONLY;

  bool has_zero_dim = false;
  for (int32_t i = 0; i < t.ndim; ++i) {
    if (t.shape[i] < 0) {
      throw py::value_error("DLPack tensor has negative dimension");
    }
    buf.shape[i] = t.shape[i];
    if (t.shape[i] == 0) has_zero_dim = true;
  }

  if (t.strides != nullptr) {
    for (int32_t i = 0; i < t.ndim; ++i) {
      if (t.strides[i] < 0) {
        throw py::value_error(
            "negative DLPack strides are not supported; make the tensor contiguous first");
      }
      if (t.strides[i] >
          std::numeric_limits<int64_t>::max() / static_cast<int64_t>(itemsize)) {
        throw py::value_error("DLPack byte stride overflow");
      }
      buf.strides[i] = t.strides[i] * static_cast<int64_t>(itemsize);
    }
  } else {
    int64_t stride = static_cast<int64_t>(itemsize);
    for (int32_t i = t.ndim - 1; i >= 0; --i) {
      buf.strides[i] = stride;
      if (buf.shape[i] > 0) {
        if (stride > std::numeric_limits<int64_t>::max() / buf.shape[i]) {
          throw py::value_error("DLPack contiguous stride overflow");
        }
        stride *= buf.shape[i];
      }
    }
  }

  if (!has_zero_dim && !t.data) {
    throw py::value_error("non-empty DLPack tensor has null data pointer");
  }
  if (t.data) {
    buf.data = static_cast<uint8_t*>(t.data) + t.byte_offset;
  } else {
    buf.data = nullptr;
  }

  bool aligned = true;
  if (!has_zero_dim) {
    aligned = (reinterpret_cast<std::uintptr_t>(buf.data) % alignment) == 0;
    for (int32_t i = 0; aligned && i < t.ndim; ++i) {
      if (buf.shape[i] > 1 && buf.strides[i] % static_cast<int64_t>(alignment) != 0) {
        aligned = false;
      }
    }
  }

  if (!has_zero_dim && !aligned) {
    LMFlowPacket copied = lmflow_packet_from_buffer(&buf, ts);
    if (!copied.payload) {
      throw std::runtime_error("from_dlpack failed: " + std::string(lmflow_last_error()));
    }
    return copied;
  }

  ImportedDlpackOwner* raw_owner = acquired.owner.release();
  LMFlowPacket raw =
      lmflow_packet_adopt_buffer(&buf, ts, &release_imported_dlpack_callback, raw_owner);
  if (!raw.payload) {
    const std::string err = lmflow_last_error();
    release_imported_dlpack_callback(raw_owner);
    throw std::runtime_error("from_dlpack failed: " + err);
  }
  return raw;
}

LMFlowPacket gpu_buffer_packet_from_dlpack(const py::object& obj, int64_t ts) {
  ensure_gpu_buffer_type_registered();
  AcquiredDlpackTensor acquired = acquire_dlpack_tensor(obj);
  const DLTensor& t = *acquired.tensor;

  if (!is_host_accessible_device(t.device.device_type)) {
    throw_buffer_error(
        "Packet.from_dlpack_gpu currently accepts host-accessible/pinned DLPack tensors "
        "(kDLCPU / kDLCUDAHost / kDLROCMHost); got device_type=" +
        std::to_string(static_cast<int>(t.device.device_type)));
  }
  if (t.ndim < 1 || t.ndim > static_cast<int32_t>(LMFLOW_GPU_MAX_NDIM)) {
    throw py::value_error("LMFlowGpuBuffer requires ndim in 1..=" +
                          std::to_string(LMFLOW_GPU_MAX_NDIM) + ", got " +
                          std::to_string(t.ndim));
  }
  if (!t.shape) {
    throw py::value_error("DLPack tensor has null shape pointer");
  }

  const int32_t lm_dtype = lmflow_dtype_from_dltype(t.dtype);
  const size_t itemsize = lmflow_dtype_size(lm_dtype);

  std::vector<int64_t> shape(t.shape, t.shape + t.ndim);
  size_t total_elems = 0;
  if (!checked_total_elements(shape, total_elems) ||
      total_elems > std::numeric_limits<size_t>::max() / itemsize) {
    throw py::value_error("DLPack tensor size overflow");
  }
  if (total_elems == 0 || !t.data) {
    throw py::value_error("LMFlowGpuBuffer requires a non-empty tensor with valid data pointer");
  }

  // Require C-contiguous layout for LMFlowGpuBuffer::FORMAT_TENSOR.
  if (t.strides != nullptr) {
    int64_t expected_stride = 1;
    for (int32_t i = t.ndim - 1; i >= 0; --i) {
      if (shape[static_cast<size_t>(i)] > 1 && t.strides[i] != expected_stride) {
        throw_buffer_error(
            "Packet.from_dlpack_gpu requires a C-contiguous tensor (got non-contiguous strides)");
      }
      expected_stride *= std::max<int64_t>(shape[static_cast<size_t>(i)], 1);
    }
  }

  void* data_ptr = static_cast<uint8_t*>(t.data) + t.byte_offset;
  const uint64_t byte_size = static_cast<uint64_t>(total_elems) * static_cast<uint64_t>(itemsize);

  auto box = std::make_unique<AdoptedGpuBufferPayload>();
  lmflow_gpu_buffer_init(&box->gpu);
  box->gpu.handle_kind = LMFLOW_GPU_HANDLE_HOST_BUFFER;
  box->gpu.memory_space = (t.device.device_type == kDLCPU) ? LMFLOW_GPU_MEMORY_HOST_PINNED
                                                           : LMFLOW_GPU_MEMORY_UNIFIED;
  box->gpu.format = LMFLOW_GPU_FORMAT_TENSOR;
  box->gpu.layout = LMFLOW_GPU_LAYOUT_LINEAR;
  box->gpu.flags = LMFLOW_GPU_FLAG_HOST_VISIBLE | LMFLOW_GPU_FLAG_HOST_COHERENT |
                   LMFLOW_GPU_FLAG_READONLY;
  box->gpu.dtype = lm_dtype;
  box->gpu.ndim = static_cast<uint32_t>(t.ndim);
  for (int32_t i = 0; i < t.ndim; ++i) {
    box->gpu.tensor_shape[i] = shape[static_cast<size_t>(i)];
  }
  box->gpu.byte_size = byte_size;
  box->gpu.host_ptr = data_ptr;
  box->gpu.handle.host_buffer.ptr = data_ptr;
  box->gpu.handle.host_buffer.size = byte_size;
  if (lmflow_gpu_buffer_validate(&box->gpu) != LMFLOW_OK) {
    throw std::runtime_error("from_dlpack_gpu failed: invalid LMFlowGpuBuffer descriptor");
  }
  box->dlpack_owner = std::shared_ptr<ImportedDlpackOwner>(
      acquired.owner.release(),
      [](ImportedDlpackOwner* p) noexcept { release_imported_dlpack_callback(p); });

  AdoptedGpuBufferPayload* raw_box = box.release();
  LMFlowPacket pkt{};
  pkt.payload = &raw_box->gpu;
  pkt.type_id = lmflow_gpu_buffer_type_id();
  pkt.timestamp = ts;
  pkt.owner = nullptr;
  pkt.drop_fn = &release_adopted_gpu_buffer;
  return pkt;
}

}  // namespace lmflow_python
