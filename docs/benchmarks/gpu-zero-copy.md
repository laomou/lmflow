# Cross-Plugin GPU Zero-Copy Benchmarks (`LMFlowGpuBuffer`)

This document records end-to-end streaming benchmarks comparing LMFlow's
`LMFlowGpuBuffer` zero-copy handoff against traditional CPU `LMFlowBuffer`
download/upload bounce paths across real mobile GPUs and Linux Vulkan drivers.

All measurements were produced by the reproducible in-tree harness
[`lmflow/adapters/vulkan/benchmarks/gpu_buffer_bench.cc`](../../lmflow/adapters/vulkan/benchmarks/gpu_buffer_bench.cc)
(`lmflow_vulkan_gpu_buffer_bench`) and
[`lmflow/adapters/vulkan/benchmarks/chain_bench.cc`](../../lmflow/adapters/vulkan/benchmarks/chain_bench.cc)
(`lmflow_vulkan_chain_bench`).

## 1. Benchmark Methodology

### Steady-State Zero-Copy vs CPU Bounce (`gpu_buffer_bench`)

Each workload ingests a `1920x1080x3` U8 RGB8 frame (`6.22 MiB`), runs a fused
GPU `VkToTensor` pass (bilinear resize + `1/255` scaling + ImageNet mean/std
normalization + NCHW `F32` layout), hands the tensor to a downstream GPU
consumer (`VkAffine`), and synchronizes via a Vulkan 1.2 timeline semaphore:

- **`gpu_zero_copy`:**
  `VkUpload -> VkToTensor -> VkExportGpuBuffer -> VkImportGpuBuffer -> VkAffine -> VkSyncSummary`
  — Same-`VkDevice` `ImportGpuBuffer` borrows the producer's `VkBuffer` handle
  zero-copy (`Image::Borrow`, zero allocation, zero `vkCmdCopyBuffer`, zero
  extra `vkQueueSubmit`) and orders the consumer via the timeline semaphore.
- **`cpu_bounce`:**
  `VkUpload -> VkToTensor -> VkDownload -> VkUpload -> VkAffine -> VkSyncSummary`
  — Models a non-zero-copy boundary where preprocessing downloads the normalized
  `F32` tensor to host RAM (`LMFlowBuffer`) and the inference plugin uploads it
  back to GPU memory.

Every workload verifies numerical equivalence between both graphs before
measurement, runs a short GPU clock warmup on hardware devices to avoid mobile
DVFS cold-start skew, and executes under two memory regimes:

1. **Native UMA (`LMFLOW_VK_FORCE_STAGING=0`):** Uses host-visible
   `DEVICE_LOCAL | HOST_VISIBLE` buffers where available (typical Android SoC
   unified memory).
2. **Discrete / Staging Model (`LMFLOW_VK_FORCE_STAGING=1`):** Forces
   `DEVICE_LOCAL`-only GPU buffers with explicit staging copies on host
   download/upload, modeling discrete VRAM / PCIe or non-host-visible
   `AHardwareBuffer` / `DMA-BUF` device buffers.

### Workloads

| Workload | Input Frame | Output Tensor (NCHW F32) | Tensor Size |
|---|---|---|---|
| `1080p_to_224_vit` | 1920x1080 U8 RGB8 (6.22 MiB) | `1x3x224x224` | 0.57 MiB |
| `1080p_to_640_yolo` | 1920x1080 U8 RGB8 (6.22 MiB) | `1x3x640x640` | 4.69 MiB |
| `1080p_to_1024_seg` | 1920x1080 U8 RGB8 (6.22 MiB) | `1x3x1024x1024` | 12.00 MiB |

## 2. Measured Results

### Qualcomm Adreno (TM) 840 — SM8850 (Android API 36, arm64-v8a)

`unified=yes`, `export_fd=0x201` (`OPAQUE_FD | DMA_BUF`), `import_fd=0x201`,
`--warmup 12 --iters 50` (UMA) / `--warmup 8 --iters 30` (staging):

| Mode | Workload | Tensor | `gpu_zero_copy` mean (p50/p95) | `cpu_bounce` mean (p50/p95) | Latency Delta | FPS (ZC vs Bounce) | Saved Copy BW |
|---|---|---:|---:|---:|---:|---:|---:|
| UMA | `1080p_to_224_vit` | 0.57 MiB | **10.60 ms** (10.40 / 11.82) | 11.14 ms (11.03 / 12.12) | **-4.9%** | 94.4 vs 89.8 | 0.11 GB/s |
| UMA | `1080p_to_640_yolo` | 4.69 MiB | **11.03 ms** (11.03 / 11.96) | 12.95 ms (12.68 / 14.42) | **-14.9%** | 90.7 vs 77.2 | 0.89 GB/s |
| UMA | `1080p_to_1024_seg` | 12.00 MiB | **11.24 ms** (11.18 / 12.41) | 15.42 ms (15.34 / 16.28) | **-27.1%** | 88.9 vs 64.9 | 2.24 GB/s |
| Staging (`FORCE_STAGING=1`) | `1080p_to_224_vit` | 0.57 MiB | **11.38 ms** (11.34 / 12.25) | 12.82 ms (12.84 / 13.61) | **-11.2%** | 87.9 vs 78.0 | 0.11 GB/s |
| Staging (`FORCE_STAGING=1`) | `1080p_to_640_yolo` | 4.69 MiB | **11.59 ms** (11.64 / 12.37) | 17.81 ms (17.80 / 18.57) | **-34.9%** | 86.3 vs 56.2 | 0.85 GB/s |
| Staging (`FORCE_STAGING=1`) | `1080p_to_1024_seg` | 12.00 MiB | **12.03 ms** (11.93 / 13.06) | 24.69 ms (24.44 / 26.63) | **-51.3%** | **83.1 vs 40.5** (2.05x) | 2.09 GB/s |

### ARM Mali-G610 MC2 — MediaTek MT6858 (Android API 37, arm64-v8a)

`unified=yes`, `export_fd=0x0`, `import_fd=0x200` (`DMA_BUF` import-only):

| Mode | Workload | Tensor | `gpu_zero_copy` mean (p50/p95) | `cpu_bounce` mean (p50/p95) | Latency Delta | FPS (ZC vs Bounce) | Saved Copy BW |
|---|---|---:|---:|---:|---:|---:|---:|
| UMA | `1080p_to_224_vit` | 0.57 MiB | **9.20 ms** (9.16 / 9.81) | 14.46 ms (14.61 / 15.11) | **-36.4%** | 108.8 vs 69.2 | 0.13 GB/s |
| UMA | `1080p_to_640_yolo` | 4.69 MiB | **12.45 ms** (12.43 / 12.84) | 17.71 ms (18.64 / 19.02) | **-29.7%** | 80.3 vs 56.5 | 0.79 GB/s |
| UMA | `1080p_to_1024_seg` | 12.00 MiB | **22.04 ms** (21.99 / 22.78) | 26.56 ms (26.57 / 27.06) | **-17.0%** | 45.4 vs 37.7 | 1.14 GB/s |
| Staging (`FORCE_STAGING=1`) | `1080p_to_224_vit` | 0.57 MiB | 7.97 ms (7.94 / 8.63) | 7.88 ms (7.84 / 8.08) | +1.1% | 125.5 vs 126.9 | 0.15 GB/s |
| Staging (`FORCE_STAGING=1`) | `1080p_to_640_yolo` | 4.69 MiB | **16.01 ms** (16.01 / 16.19) | 25.03 ms (25.00 / 25.39) | **-36.0%** | 62.5 vs 40.0 | 0.61 GB/s |
| Staging (`FORCE_STAGING=1`) | `1080p_to_1024_seg` | 12.00 MiB | **20.61 ms** (20.66 / 21.26) | 40.13 ms (40.04 / 40.81) | **-48.6%** | **48.5 vs 24.9** (1.95x) | 1.22 GB/s |

### ARM Mali-G625 MC2 — MediaTek MT6881 (Android API 37, arm64-v8a)

`unified=yes`, `export_fd=0x0`, `import_fd=0x200` (`DMA_BUF` import-only):

| Mode | Workload | Tensor | `gpu_zero_copy` mean (p50/p95) | `cpu_bounce` mean (p50/p95) | Latency Delta | FPS (ZC vs Bounce) | Saved Copy BW |
|---|---|---:|---:|---:|---:|---:|---:|
| UMA | `1080p_to_224_vit` | 0.57 MiB | **12.39 ms** (12.58 / 13.96) | 14.81 ms (14.99 / 16.27) | **-16.4%** | 80.7 vs 67.5 | 0.10 GB/s |
| UMA | `1080p_to_640_yolo` | 4.69 MiB | **24.93 ms** (25.47 / 28.26) | 25.07 ms (24.46 / 30.22) | -0.6% | 40.1 vs 39.9 | 0.39 GB/s |
| UMA | `1080p_to_1024_seg` | 12.00 MiB | **33.59 ms** (33.96 / 36.65) | 40.06 ms (39.60 / 45.48) | **-16.2%** | 29.8 vs 25.0 | 0.75 GB/s |
| Staging (`FORCE_STAGING=1`) | `1080p_to_224_vit` | 0.57 MiB | **13.74 ms** (13.59 / 16.09) | 26.26 ms (26.11 / 34.68) | **-47.7%** | 72.8 vs 38.1 | 0.09 GB/s |
| Staging (`FORCE_STAGING=1`) | `1080p_to_640_yolo` | 4.69 MiB | **23.04 ms** (23.46 / 24.93) | 42.65 ms (40.99 / 54.84) | **-46.0%** | 43.4 vs 23.4 | 0.43 GB/s |
| Staging (`FORCE_STAGING=1`) | `1080p_to_1024_seg` | 12.00 MiB | **30.38 ms** (30.30 / 34.70) | 70.48 ms (70.51 / 82.27) | **-56.9%** | **32.9 vs 14.2** (2.32x) | 0.83 GB/s |

### Linux x86_64 Reference — Mesa `llvmpipe` (LLVM 20.1.2, software Vulkan)

`unified=yes`, `export_fd=0x1` (`OPAQUE_FD`), `import_fd=0x201`, `--warmup 3 --iters 15`:

| Mode | Workload | Tensor | `gpu_zero_copy` mean | `cpu_bounce` mean | Latency Delta | FPS (ZC vs Bounce) | Saved Copy BW |
|---|---|---:|---:|---:|---:|---:|---:|
| UMA | `1080p_to_224_vit` | 0.57 MiB | **1.84 ms** | 2.23 ms | **-17.4%** | 543.6 vs 448.7 | 0.65 GB/s |
| UMA | `1080p_to_640_yolo` | 4.69 MiB | **4.02 ms** | 4.48 ms | **-10.2%** | 248.8 vs 223.3 | 2.45 GB/s |
| UMA | `1080p_to_1024_seg` | 12.00 MiB | **5.60 ms** | 8.07 ms | **-30.6%** | 178.6 vs 123.9 | 4.50 GB/s |
| Staging (`FORCE_STAGING=1`) | `1080p_to_224_vit` | 0.57 MiB | **1.50 ms** | 2.70 ms | **-44.6%** | 667.3 vs 369.9 | 0.80 GB/s |
| Staging (`FORCE_STAGING=1`) | `1080p_to_640_yolo` | 4.69 MiB | **3.11 ms** | 5.43 ms | **-42.7%** | 321.8 vs 184.3 | 3.16 GB/s |
| Staging (`FORCE_STAGING=1`) | `1080p_to_1024_seg` | 12.00 MiB | **6.93 ms** | 13.40 ms | **-48.3%** | **144.3 vs 74.6** (1.93x) | 3.63 GB/s |

### Multi-Stage GPU Residency (`lmflow_vulkan_chain_bench`)

`VkResize -> VkAffine x4` resident on GPU vs per-stage CPU download/upload
round-trip vs CPU-only affine (`1080p -> 540p`, `720p -> 360p`):

| Device | Workload | `resident` (GPU) | `roundtrip` (CPU/stage) | `cpu_affine` | Resident vs Roundtrip | Resident vs CPU |
|---|---|---:|---:|---:|---:|---:|
| Adreno 840 (SM8850) | `1080p_to_540` | **22.10 ms** | 24.29 ms | 32.74 ms | **-9.0%** | **-32.5%** |
| Adreno 840 (SM8850) | `720p_to_360` | **16.59 ms** | 17.89 ms | 27.15 ms | **-7.3%** | **-38.9%** |
| Mali-G625 MC2 (MT6881) | `1080p_to_540` | **44.69 ms** | 50.10 ms | 41.32 ms | **-10.8%** | +8.2% |
| Mali-G625 MC2 (MT6881) | `720p_to_360` | **30.55 ms** | 35.37 ms | 29.74 ms | **-13.6%** | +2.7% |
| Mali-G610 MC2 (MT6858) | `1080p_to_540` | **28.95 ms** | 30.39 ms | 28.01 ms | **-4.7%** | +3.4% |
| Mali-G610 MC2 (MT6858) | `720p_to_360` | **15.25 ms** | 16.06 ms | 15.92 ms | **-5.0%** | -4.2% |

## 3. Real-Silicon Driver Findings & Optimizations

Running the benchmark suite across Qualcomm Adreno and ARM Mali silicon
uncovered three real driver behaviors that are now handled cleanly in
[`lmflow/adapters/vulkan/include/lmflow/vulkan.hpp`](../../lmflow/adapters/vulkan/include/lmflow/vulkan.hpp):

1. **Same-`VkDevice` Zero-Copy Borrowing (`Image::Borrow`):**
   Previously, `ImportGpuBuffer` allocated a fresh `vk::Image` and executed a
   device-to-device `vkCmdCopyBuffer` + extra `vkQueueSubmit`, which regressed
   12 MiB UMA workloads on Adreno 840 due to redundant memory traffic and
   queue-submit overhead. `ImportGpuBuffer` now aliases the producer's
   `VkBuffer` handle directly via `Image::Borrow` with timeline-deferred
   keep-alive reclamation — eliminating the allocation, copy, and extra submit.
2. **External Buffer Capability Probing (`vkGetPhysicalDeviceExternalBufferProperties`):**
   - **Qualcomm Adreno 840** reports `OPAQUE_FD` as
     `DEDICATED_ONLY | EXPORTABLE | IMPORTABLE` (`compatibleHandleTypes = OPAQUE_FD` only)
     and `DMA_BUF` as `EXPORTABLE | IMPORTABLE` (`compatibleHandleTypes = DMA_BUF` only).
     Combining both bits in a single `VkExternalMemoryBufferCreateInfo` is invalid per the
     Vulkan specification, and `OPAQUE_FD` allocations require a chained
     `VkMemoryDedicatedAllocateInfo`.
   - **ARM Mali-G625 / Mali-G610** report `VK_KHR_external_memory_fd` as enabled, but
     `vkGetPhysicalDeviceExternalBufferProperties` reports `0` features for `OPAQUE_FD`
     buffers and `IMPORTABLE`-only for `DMA_BUF` buffers (returning
     `VK_ERROR_INVALID_EXTERNAL_HANDLE` if an exportable `VkBuffer` is requested).
   - `vk::Context` now probes per-handle-type external buffer properties at initialization,
     chains `VkMemoryDedicatedAllocateInfo` when `DEDICATED_ONLY` is required, and falls
     back cleanly to non-external buffers on import-only drivers while preserving full
     same-device zero-copy borrowing and external `DMA_BUF` / `AHardwareBuffer` import.

## 4. Official Plugin Ecosystem Zero-Copy Coverage

| Plugin | Kernel(s) | `LMFlowGpuBuffer` Support | Status |
|---|---|---|---|
| `lmflow` Vulkan adapter | `VkToTensor`, `VkExportGpuBuffer`, `VkImportGpuBuffer` | Same-`VkDevice` `Image::Borrow`, cross-`VkDevice` `OPAQUE_FD`/`DMA_BUF`, `host_map` fallback | In-tree (`v0.9.0+`) |
| `lmflow` OpenCL adapter | `OclExportGpuBuffer`, `OclImportGpuBuffer` | Same-`cl_context` `cl_mem` handoff + `cl_event` sync + `host_map` | In-tree (`v0.9.0+`) |
| `lmflow` FFmpeg plugin | `VideoDecodeHw` | VAAPI/DRM-PRIME `DMA_BUF`, VideoToolbox, D3D11VA hardware frames -> `LMFlowGpuBuffer` | In-tree (`v0.9.0+`) |
| `lmflow-ai/lmflow-onnx` | `OnnxDetect` / `OnnxInfer` | `LMFlowGpuBuffer` zero-copy / `HostMapGuard` ingestion | Merged (`lmflow-onnx#3`) |
| `lmflow-ai/lmflow-ncnn` | `NcnnInfer` | `LMFlowGpuBuffer` Vulkan / `DMA_BUF` / `HostMapGuard` ingestion | Merged (`lmflow-ncnn#3`) |
| `lmflow-ai/lmflow-llama` | `LlamaGenerate` (VLM / `mtmd`) | `LMFlowGpuBuffer` RGB8/BGR8/RGBA8/BGRA8/R8/RGB_F32/NV12/NV21/I420 ingestion | Merged (`lmflow-llama#1`) |

## 5. Reproducing the Benchmarks

### Linux (Desktop GPU or Mesa `llvmpipe`)

```bash
cmake -S . -B build-vulkan -DCMAKE_BUILD_TYPE=Release \
  -DLMFLOW_BUILD_SHARED_LIBS=OFF -DLMFLOW_BUILD_TESTS=ON \
  -DLMFLOW_BUILD_BENCHMARKS=ON -DLMFLOW_BUILD_VULKAN_ADAPTER=ON
cmake --build build-vulkan --parallel
ctest --test-dir build-vulkan -R "^lmflow_vulkan_" --output-on-failure

# Native memory path (UMA or discrete VRAM depending on active ICD)
./build-vulkan/lmflow/adapters/vulkan/lmflow_vulkan_gpu_buffer_bench --warmup 10 --iters 50

# Force device-local staging model on UMA hardware
LMFLOW_VK_FORCE_STAGING=1 ./build-vulkan/lmflow/adapters/vulkan/lmflow_vulkan_gpu_buffer_bench --warmup 8 --iters 30

# Machine-readable JSON output
./build-vulkan/lmflow/adapters/vulkan/lmflow_vulkan_gpu_buffer_bench --json --warmup 5 --iters 20
```

### Android (`arm64-v8a`, NDK API 31+)

```bash
cmake -S . -B build-vk-android -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=31 \
  -DLMFLOW_BUILD_SHARED_LIBS=OFF -DLMFLOW_BUILD_CLI=OFF -DLMFLOW_BUILD_PYTHON=OFF \
  -DLMFLOW_BUILD_TESTS=ON -DLMFLOW_BUILD_BENCHMARKS=ON -DLMFLOW_BUILD_VULKAN_ADAPTER=ON
cmake --build build-vk-android --parallel \
  --target lmflow_vulkan_gpu_buffer_test lmflow_vulkan_gpu_buffer_bench lmflow_vulkan_chain_bench

adb push build-vk-android/lmflow/adapters/vulkan/lmflow_vulkan_gpu_buffer_test \
         build-vk-android/lmflow/adapters/vulkan/lmflow_vulkan_gpu_buffer_bench /data/local/tmp/
adb shell "chmod +x /data/local/tmp/lmflow_vulkan_gpu_buffer_test /data/local/tmp/lmflow_vulkan_gpu_buffer_bench"
adb shell "/data/local/tmp/lmflow_vulkan_gpu_buffer_test"
adb shell "/data/local/tmp/lmflow_vulkan_gpu_buffer_bench --warmup 12 --iters 50"
adb shell "LMFLOW_VK_FORCE_STAGING=1 /data/local/tmp/lmflow_vulkan_gpu_buffer_bench --warmup 8 --iters 30"
```
