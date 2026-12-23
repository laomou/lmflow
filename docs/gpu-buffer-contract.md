# Cross-Plugin Zero-Copy `LMFlowGpuBuffer` Contract

`LMFlowGpuBuffer` is LMFlow's standard, zero-dependency C11/C++17 device-buffer
packet contract for passing GPU images, hardware-decoded video frames, and device
tensors across independently compiled plugins without CPU round-trips.

It is strictly **additive on Core ABI v6 and Plugin ABI v3**:

- Registered under the canonical custom packet type name `"lmflow.gpu.Buffer"`
  (hashed via `lmflow_type_id("lmflow.gpu.Buffer")`, `sizeof(LMFlowGpuBuffer)`,
  `alignof(LMFlowGpuBuffer)`).
- Core's type registry (`lmflow_register_type_descriptor`) is idempotent when
  independent plugins register the exact same `(type_id, name, size, align)`,
  and rejects layout mismatches at plugin-load time.
- Headers `<lmflow/gpu_buffer.h>` (C11) and `<lmflow/gpu_buffer.hpp>` (C++17)
  have **zero third-party GPU SDK dependencies** (no Vulkan, OpenCL, Android NDK,
  or Apple SDK headers required).

## Descriptor Layout (ABI v1)

Defined in [`lmflow/include/lmflow/gpu_buffer.h`](../lmflow/include/lmflow/gpu_buffer.h):

- **Versioning:** `struct_size` (offset 0) and `version = LMFLOW_GPU_BUFFER_ABI_VERSION`
  (`1`, offset 4). Producers initialize with `lmflow_gpu_buffer_init(&desc)`;
  consumers validate with `lmflow_gpu_buffer_validate(&desc)`.
- **Identity & Shape:** `memory_space`, `handle_kind`, `pixel_format`, `dtype`,
  `width`, `height`, `ndim`, `shape[4]`, `byte_size`, `allocation_size`,
  `device_uuid[16]`, `external_handle_types`, and multi-planar `planes[4]`.
- **Handle Kinds (`LMFlowGpuHandleKind`):**
  - `LMFLOW_GPU_HANDLE_VK_BUFFER` — Vulkan `VkBuffer` + `VkDeviceMemory` + `VkDevice` + `VkPhysicalDevice`
  - `LMFLOW_GPU_HANDLE_VK_IMAGE` — Vulkan `VkImage` + `VkImageView` + layout + format
  - `LMFLOW_GPU_HANDLE_AHARDWAREBUFFER` — Android `AHardwareBuffer*` (zero-copy CameraX / Vulkan / NCNN)
  - `LMFLOW_GPU_HANDLE_DMABUF` — Linux DRM/PRIME `dma-buf` fd(s) + `drm_fourcc` + plane modifiers
  - `LMFLOW_GPU_HANDLE_IOSURFACE` — Apple `IOSurfaceRef`
  - `LMFLOW_GPU_HANDLE_OPENCL_MEM` — OpenCL `cl_mem` + `cl_context` + `cl_command_queue`
  - `LMFLOW_GPU_HANDLE_HOST_BUFFER` — CPU-resident fallback carrying `void* ptr` + `nbytes`

## Ownership & Synchronization Semantics

- **Immutability:** Packets are fan-out safe and immutable once emitted. Ownership
  of underlying GPU allocations, `AHardwareBuffer`, `AVFrame`, or `dma-buf` fds
  lives inside the packet's custom `drop_fn` (`lmflow::gpu::MakePacket`).
- **Synchronization (`LMFlowGpuSync`):**
  - `LMFLOW_GPU_SYNC_NONE` — already complete on device and host.
  - `LMFLOW_GPU_SYNC_VK_TIMELINE` — Vulkan 1.2 timeline semaphore + monotonic signal value.
  - `LMFLOW_GPU_SYNC_SYNC_FD` — POSIX sync_file / dma_fence fd.
  - `LMFLOW_GPU_SYNC_OPENCL_EVENT` — OpenCL `cl_event`.
  - `LMFLOW_GPU_SYNC_CALLBACK` — generic producer-supplied `wait_fn(sync_ctx, timeout_ns)`.
  - Every producer that requires synchronization should also populate `sync.wait_fn`
    so backend-agnostic consumers (e.g. `GpuBufferToHost` or fallback paths) can wait
    without linking the producer's GPU API.
- **Cross-Device External Memory Export (`export_memory_fd`):**
  - When two plugins use separate `VkDevice` instances (for example, LMFlow's Vulkan
    adapter and an inference engine's internal `VkDevice` such as NCNN), the producer
    sets `device_uuid[16]`, `external_handle_types` (`OPAQUE_FD` / `DMA_BUF`), and
    `export_memory_fd(owner_ctx, handle_type, &out_fd)`.
  - A consumer on the same physical GPU (`device_uuid` match) requests a fresh
    caller-owned POSIX fd and imports it via `VK_KHR_external_memory_fd` /
    `VK_EXT_external_memory_dma_buf` with zero host copies.
- **Host Mapping Fallback (`host_map` / `host_unmap`):**
  - Producers populate `host_map` (mapping unified memory directly or performing a
    lazy staging readback for device-local VRAM) so heterogeneous CPU/ONNX/Vulkan
    graphs degrade gracefully instead of failing.

## Built-In & Adapter Kernels

| Kernel | Location | Input -> Output | Purpose |
|---|---|---|---|
| `GpuBufferFromHost` | `lmflow::kernels` / `lmflow_cpp_plugin` | `LMFlowBuffer` -> `LMFlowGpuBuffer` | Wrap CPU buffer as `HOST_BUFFER` (zero-copy `Packet` ref) |
| `GpuBufferToHost` | `lmflow::kernels` / `lmflow_cpp_plugin` | `LMFlowGpuBuffer` -> `LMFlowBuffer` | Wait sync + `host_map` download to CPU tensor |
| `VkToTensor` | `lmflow::vulkan_kernels` / `lmflow_vulkan_plugin` | `vk::Image` -> `vk::Image` (F32 NCHW/NHWC) | Fused GPU resize + RGBA->RGB + swap_rb + mean/std normalization |
| `VkExportGpuBuffer` | `lmflow::vulkan_kernels` / `lmflow_vulkan_plugin` | `vk::Image` -> `LMFlowGpuBuffer` | Export `VK_BUFFER` + timeline sync + optional `export_memory_fd` |
| `VkImportGpuBuffer` | `lmflow::vulkan_kernels` / `lmflow_vulkan_plugin` | `LMFlowGpuBuffer` -> `vk::Image` | Zero-copy import from same-device `VK_BUFFER`, cross-device `OPAQUE_FD`/`DMABUF`, or host upload |
| `OclExportGpuBuffer` | `lmflow::opencl_kernels` / `lmflow_opencl_plugin` | `ocl::Image` -> `LMFlowGpuBuffer` | Export `OPENCL_MEM` + `cl_event` sync + host map |
| `OclImportGpuBuffer` | `lmflow::opencl_kernels` / `lmflow_opencl_plugin` | `LMFlowGpuBuffer` -> `ocl::Image` | Zero-copy same-context `clEnqueueCopyBuffer` or host upload |
| `VideoDecodeHw` | `lmflow_video_plugin` | source -> `LMFlowGpuBuffer` | Hardware video decode (VAAPI/DRM-PRIME `DMABUF`, VideoToolbox, D3D11VA) with software fallback |

## Authoring a Zero-Copy Consumer Plugin

```cpp
#include <lmflow/plugin.hpp>
#include <lmflow/gpu_buffer.hpp>

class MyGpuInfer : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    // Accepts either CPU LMFlowBuffer or cross-plugin LMFlowGpuBuffer.
    c.InputSetAny(0);
    c.OutputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    const auto& pkt = cc.Input(0);
    if (const LMFlowGpuBuffer* gpu = lmflow::gpu::TryGet(pkt)) {
      // 1. Same VkDevice / AHardwareBuffer / DMABUF zero-copy fast path
      // 2. Cross-VkDevice external memory FD import (device_uuid match)
      // 3. Fallback: lmflow::gpu::HostMapGuard guard(gpu)
    }
    return lmflow::Status::Ok();
  }
};
LMFLOW_REGISTER_GPU_BUFFER_TYPE()
```

## Benchmarks & Real-Silicon Verification

See [`docs/benchmarks/gpu-zero-copy.md`](benchmarks/gpu-zero-copy.md) for steady-state
`LMFlowGpuBuffer` zero-copy vs CPU `LMFlowBuffer` bounce latency/bandwidth
measurements on Qualcomm Adreno 840, ARM Mali-G610 / Mali-G625, and Linux Vulkan,
plus reproduction instructions.

## Python DLPack Interop (`__dlpack__` / `from_dlpack`)

The Python binding implements the standard DLPack v0.8 / v1.0 protocol with zero
external framework dependencies:

- `Packet.__dlpack__()` & `Packet.__dlpack_device__()` export both CPU `LMFlowBuffer`
  packets and host-accessible `LMFlowGpuBuffer` packets (calling
  `lmflow_gpu_buffer_wait` without the GIL and `host_map`/`host_unmap` automatically).
- `lmflow.from_dlpack(tensor, ts=...)` and `Packet.from_dlpack(tensor, ts=...)` adopt
  any CPU/host-pinned DLPack producer (NumPy, PyTorch, JAX, CuPy host) zero-copy while
  retaining the producer's DLPack deleter until the final packet reference drops.
- `Packet.from_dlpack_gpu(tensor, ts=...)` adopts a contiguous host-accessible DLPack
  tensor zero-copy as an `LMFlowGpuBuffer` custom packet, inspectable via
  `pkt.is_gpu_buffer` and `pkt.gpu_buffer_info()`.
- `Graph.send()` / `Input.send()` / `Context.emit()` also accept any object
  implementing `__dlpack__()` directly.

See [`lmflow/examples/python/dlpack_zero_copy.py`](../lmflow/examples/python/dlpack_zero_copy.py) for a complete runnable example.
