# LMFlow Physical Hardware Qualification & Fuzzing Report

Tracking issue: [lmflow-ai/lmflow#534](https://github.com/lmflow-ai/lmflow/issues/534)
Baseline commit: `52a3ef5` (post-`v0.9.0` / `v0.10.0` / `v0.11.0` feature work on `main`)
Qualification date: 2026-12-23

This report records real-silicon execution, malformed-input fuzzing, multi-platform repeatability benchmarks, and CI sanitizer gate stability data for LMFlow.

---

## 1. Test Environment Inventory

| Platform | Hardware / SoC | GPU / Driver | OS / Runtime | Qualified Components |
|---|---|---|---|---|
| **Linux x86_64 (Desktop Discrete GPU)** | AMD Ryzen Threadripper PRO 5975WX (32C / 64T) | **NVIDIA GeForce RTX 5080** (`host_unified=no`, NVIDIA OpenCL 3.0); Mesa `llvmpipe` Vulkan (software ICD) | Ubuntu Linux, GCC 13.3, libavcodec 60.31 / libavformat 60.16, ASan+UBSan | Core Rust fuzz corpus, FFmpeg Release + ASan+UBSan fuzz corpus, **OpenCL 7/7 physical discrete GPU**, Vulkan 13/13 (incl. forced staging), native throughput benchmarks |
| **Android arm64-v8a #1 (Qualcomm)** | Qualcomm **SM8850** (`2605EPN8EC`) | **Adreno 840** (`vulkan.adreno.so`, `libOpenCL_adreno.so`, UMA) | Android 16 (API 36), NDK r27c (API 31, `c++_static`) | **Vulkan 6/6** (incl. forced staging, `external_fd=yes`, `dmabuf_export=yes`, `dmabuf_import=yes`), **OpenCL 7/7**, live options, GPU & native benchmarks |
| **Android arm64-v8a #2 (MediaTek)** | MediaTek **MT6881** (Infinix X6765) | **ARM Mali-G625 MC2 r0p1** (`vulkan.mali.so`, `libOpenCL.so`, UMA) | Android 17 (API 37), NDK r27c (API 31, `c++_static`) | **Vulkan 6/6** (incl. forced staging), **OpenCL 7/7**, live options, GPU & native benchmarks |
| **Android arm64-v8a #3 (MediaTek)** | MediaTek **MT6858** | **ARM Mali-G610 MC2 r0p0** (`vulkan.mali.so`, `libOpenCL.so`, UMA) | Android 17 (API 37), NDK r27c (API 31, `c++_static`) | **Vulkan 6/6** (incl. forced staging), **OpenCL 7/7**, live options, GPU & native benchmarks |

---

## 2. Physical GPU Qualification Results (4 GPUs across 3 Vendors)

### 2.1 Correctness Test Matrix

**Total physical-hardware test executions: 49/49 PASS** (0 failures, 0 skipped on devices) across **NVIDIA (Blackwell discrete)**, **Qualcomm (Adreno 840)**, and **ARM (Mali-G625 MC2 & Mali-G610 MC2)**:

| Test Binary | Linux RTX 5080 (OpenCL) / llvmpipe (Vk) | SM8850 (Adreno 840, API 36) | MT6881 (Mali-G625 MC2, API 37) | MT6858 (Mali-G610 MC2, API 37) |
|---|---|---|---|---|
| `lmflow_vulkan_test` | PASS (llvmpipe) | **PASS** | **PASS** | **PASS** |
| `LMFLOW_VK_FORCE_STAGING=1 lmflow_vulkan_test` | PASS (llvmpipe) | **PASS** | **PASS** | **PASS** |
| `lmflow_vulkan_resize_test` | PASS (llvmpipe) | **PASS** | **PASS** | **PASS** |
| `lmflow_vulkan_chain_test` | PASS (llvmpipe) | **PASS** | **PASS** | **PASS** |
| `lmflow_vulkan_gpu_buffer_test` | PASS (llvmpipe) | **PASS** (DMA-BUF export+import) | **PASS** | **PASS** |
| `LMFLOW_VK_FORCE_STAGING=1 lmflow_vulkan_gpu_buffer_test` | PASS (llvmpipe) | **PASS** | **PASS** | **PASS** |
| `lmflow_opencl_test` | **PASS (RTX 5080)** | **PASS** | **PASS** | **PASS** |
| `lmflow_opencl_pool_test` | **PASS (RTX 5080)** | **PASS** | **PASS** | **PASS** |
| `lmflow_opencl_resize_test` | **PASS (RTX 5080)** | **PASS** | **PASS** | **PASS** |
| `lmflow_opencl_chain_test` | **PASS (RTX 5080)** | **PASS** | **PASS** | **PASS** |
| `lmflow_opencl_kernels_test` | **PASS (RTX 5080)** | **PASS** | **PASS** | **PASS** |
| `lmflow_opencl_gpu_buffer_test` | **PASS (RTX 5080)** | **PASS** | **PASS** | **PASS** |
| `lmflow_opencl_failure_test` | **PASS** (Linux wrap) | N/A (Linux-only mock) | N/A (Linux-only mock) | N/A (Linux-only mock) |
| `live_options_test` (120/120 frames, live options) | **PASS** | **PASS** | **PASS** | **PASS** |

Additional Linux Release CTest suites verified: `lmflow_vulkan_pool_test`, `lmflow_vulkan_resize_test_staging`, `lmflow_vulkan_failure_submit`, `lmflow_vulkan_failure_init`, `lmflow_vulkan_construction_failure_test`, `lmflow_vulkan_exception_test`, `lmflow_vulkan_resource_limits_test` (all **25/25 PASS**).

### 2.2 Real Defects Caught & Fixed During Qualification

1. **Vulkan forced-staging assertion on UMA GPUs** ([vulkan_test.cc](../lmflow/adapters/vulkan/tests/vulkan_test.cc)):
   `LMFLOW_VK_FORCE_STAGING=1` sets `host_visible_ = false` to exercise discrete-GPU staging transfer paths on UMA GPUs, but `vulkan_test.cc:486` unconditionally asserted `image.host_visible() == context->unified_memory()`. Fixed to expect `context->unified_memory() && !lmflow::vk::detail::ForceStagingForTest()`, registered `lmflow_vulkan_test_staging` in CTest, and updated the CI no-device skip count assertion from 10 to 11.
2. **OpenCL `LMFlowGpuBuffer` test shape mismatch & CI pipe-masking bug** ([gpu_buffer_ocl_test.cc](../lmflow/adapters/opencl/tests/gpu_buffer_ocl_test.cc), [ci.yml](../.github/workflows/ci.yml)):
   `gpu_buffer_ocl_test.cc` configured `OclToTensor` with `layout: nchw` (which outputs 4D `[1, 3, 4, 6]`), but asserted 3D `[3, 4, 6]`. Executing on physical NVIDIA RTX 5080 immediately caught the failure, and auditing CI revealed `ctest ... | tee /tmp/lmflow-opencl-pocl.log` in `integration · opencl adapter` ran without `set -o pipefail`, silently masking the failure under PoCL since PR #594. Fixed the test shape assertion to 4D `[1, 3, 4, 6]` (passing on NVIDIA RTX 5080, Adreno 840, Mali-G625 MC2, and Mali-G610 MC2) and added `set -o pipefail` to `ci.yml`.
3. **FFmpeg `AudioDecode` / `VideoDecode` stream timestamp monotonicity under multi-packet streams** ([audio_decode.cc](../lmflow/cpp/kernels/audio/audio_decode.cc), [video_decode.cc](../lmflow/cpp/kernels/video/video_decode.cc)):
   Caught by the new `ffmpeg_fuzz_corpus_test` `on_error: skip` recovery test. When a decoder received a subsequent compressed media packet at finite stream timestamp `T > 0`, it emitted container-local `frame.timestamp_us` starting at `0`, violating LMFlow's monotonic output timestamp invariant (`emitted timestamp 0 behind published bound ...`). Fixed both kernels to offset finite decoded frame timestamps by `cc.InputTimestamp()` when `0 < in_ts <= LMFLOW_TS_MAX` (clamping negative container PTS to `0` before adding, preserving `in_ts == 0` and `POST_STREAM` single-file behavior).
4. **Android 17 (API 37) vendor OpenCL loader linkage note**:
   When running standalone NDK binaries against `/vendor/lib64/libOpenCL.so` on Android 17 (MT6881 / MT6858), `LD_LIBRARY_PATH` must list `/system/lib64` before `/vendor/lib64` (`LD_LIBRARY_PATH=/system/lib64:/vendor/lib64`) so `/system/lib64/liblog.so` binds system `libc++.so` rather than vendor `libc++.so`.

---

## 3. Physical GPU Benchmarks

### 3.1 Vulkan Zero-Copy `LMFlowGpuBuffer` Preprocessing (`lmflow_vulkan_gpu_buffer_bench`)

End-to-end 1080p RGB8 upload + GPU preprocessing (`VkToTensor`) + export/import vs. CPU round-trip (`--warmup 3 --iters 15`):

| Scenario | SM8850 (Adreno 840) Zero-Copy vs Copy | MT6881 (Mali-G625 MC2) Zero-Copy vs Copy | MT6858 (Mali-G610 MC2) Zero-Copy vs Copy |
|---|---|---|---|
| `1080p_to_640_yolo` (1920x1080 -> 640x640 F32 NCHW) | **14.37 ms** vs 18.88 ms (**-23.9%**, 69.6 vs 53.0 FPS) | **18.08 ms** vs 22.90 ms (**-21.0%**, 55.3 vs 43.7 FPS) | **17.34 ms** vs 21.74 ms (**-20.3%**, 57.7 vs 46.0 FPS) |
| `1080p_to_1024_seg` (1920x1080 -> 1024x1024 F32 NCHW) | **14.17 ms** vs 22.95 ms (**-38.3%**, 70.6 vs 43.6 FPS) | **25.88 ms** vs 37.67 ms (**-31.3%**, 38.6 vs 26.5 FPS) | **22.06 ms** vs 26.65 ms (**-17.2%**, 45.3 vs 37.5 FPS) |
| `720p_to_320_det` (1280x720 -> 320x320 F32 NCHW) | **8.44 ms** vs 10.71 ms (**-21.2%**, 118.4 vs 93.4 FPS) | **9.87 ms** vs 12.99 ms (**-24.0%**, 101.3 vs 77.0 FPS) | **9.86 ms** vs 10.67 ms (**-7.6%**, 101.4 vs 93.7 FPS) |

SM8850 Adreno 840 DMA-BUF capabilities verified: `external_fd=yes`, `dmabuf_export=yes`, `dmabuf_import=yes`.

### 3.2 Vulkan Buffer Staging & Mapped Path (`lmflow_vulkan_bench`)

| Operation (24 MiB buffer) | SM8850 (Adreno 840) | MT6881 (Mali-G625 MC2) | MT6858 (Mali-G610 MC2) |
|---|---|---|---|
| `vk/upload/24mb` | 6.807 ms (3,486 MiB/s) | 8.707 ms (2,725 MiB/s) | 8.723 ms (2,720 MiB/s) |
| `vk/download_mapped/24mb` | 4.680 ms (5,070 MiB/s) | 4.863 ms (4,879 MiB/s) | 4.504 ms (5,268 MiB/s) |
| `vk/download_copy/24mb` | 64.467 ms (368 MiB/s) | 45.458 ms (522 MiB/s) | 56.607 ms (419 MiB/s) |
| **Mapped vs Copy speedup** | **13.8x** | **9.3x** | **12.6x** |

### 3.3 OpenCL Compute & Memory Transfer (`lmflow_opencl_bench`) — Discrete Desktop + 3 Mobile GPUs

| Operation | NVIDIA RTX 5080 (Discrete, `host_unified=no`) | SM8850 (Adreno 840, UMA) | MT6881 (Mali-G625 MC2, UMA) | MT6858 (Mali-G610 MC2, UMA) |
|---|---|---|---|---|
| `ocl/dispatch_gpu/1mb` | **0.004 ms (238,550 MiB/s)** | 0.044 ms (22,727 MiB/s) | 0.244 ms (4,107 MiB/s) | 0.220 ms (4,552 MiB/s) |
| `ocl/dispatch_gpu/4mb` | **0.007 ms (589,623 MiB/s)** | 0.163 ms (24,540 MiB/s) | 0.594 ms (6,734 MiB/s) | 0.542 ms (7,385 MiB/s) |
| `ocl/dispatch_gpu/24mb` | **0.021 ms (1,121,902 MiB/s)** | 0.915 ms (25,935 MiB/s) | 3.495 ms (6,791 MiB/s) | 3.106 ms (7,639 MiB/s) |
| `ocl/upload/24mb` | 2.558 ms (9,278 MiB/s, PCIe) | 6.663 ms (3,561 MiB/s) | 4.749 ms (4,996 MiB/s) | 4.718 ms (5,029 MiB/s) |
| `ocl/download/24mb` | 2.760 ms (8,599 MiB/s, PCIe) | — (UMA mapped) | — (UMA mapped) | — (UMA mapped) |
| `ocl/download_mapped/24mb` | N/A (discrete) | 4.883 ms (4,859 MiB/s) | 4.450 ms (5,332 MiB/s) | 4.480 ms (5,296 MiB/s) |
| `ocl/download_copy/24mb` | N/A (discrete) | 68.623 ms (346 MiB/s) | 48.037 ms (494 MiB/s) | 56.178 ms (422 MiB/s) |

---

## 4. Malformed Media & Graph Config Fuzz Corpus

### 4.1 Rust Core Graph YAML / Live-Options Fuzz Corpus

Added [lmflow/core/tests/config_fuzz_corpus.rs](../lmflow/core/tests/config_fuzz_corpus.rs):
- **Structured malformed corpus**: deeply nested YAML mappings/sequences, alias bombs, invalid UTF-8 / control characters, null bytes, NaN/Inf/huge-integer options, invalid executor/backpressure/block/route topologies, duplicate node/stage names, cyclic feedback without `feedback: true`.
- **Deterministic PRNG mutation loop**: 256 seeded mutations of valid multi-node / block / route / feedback configs asserting zero panics or aborts across `Graph::from_yaml`, `Graph::validate_yaml`, and `Graph::dot`.
- **Live-options fuzzing**: malformed YAML/JSON patches, unknown targets, out-of-range effective timestamps, and invalid modes submitted to `Graph::update_options` while a graph is active.

### 4.2 C++ FFmpeg Malformed Media Fuzz Corpus (Release + ASan/UBSan)

Added [lmflow/cpp/tests/ffmpeg_fuzz_corpus_test.cc](../lmflow/cpp/tests/ffmpeg_fuzz_corpus_test.cc) (registered in CTest under labels `ffmpeg;fuzz` and wired into both Linux and Windows MSVC CI):
- **Audio (`AudioDecode`)**: 50 malformed inputs (empty, 1..7-byte truncations, corrupted RIFF/WAVE headers, bogus chunk sizes, 0-channel / 0-sample-rate / 65535-channel headers, Ogg/MP3/FLAC garbage headers, valid-WAV prefix truncations, seeded bit-flips, and pure pseudo-random payloads).
- **Video (`VideoDecode`)**: 48 malformed inputs (corrupted `ftyp`/`moov`/`mdat` MP4 boxes, AVI/MKV/FLV headers, Annex-B SPS/PPS garbage, valid-MP4 prefix truncations, seeded bit-flips, and pure pseudo-random payloads).
- **Graph recovery (`AudioFileRead`, `VideoFileRead`, `AudioDecode` + `on_error: skip`)**: verifies corrupt file rejection without hangs or crashes, and verifies an `AudioDecode` node configured with `on_error: skip` discards corrupt packets and cleanly decodes subsequent valid frames.
- **Sanitizer verification**: executed full FFmpeg test suite (`ffmpeg_graph_test`, `ffmpeg_fuzz_corpus_test`, `ffmpeg_plugin_fixture`, `ffmpeg_plugin_video_fixture`, `ffmpeg_plugin_cli`) under `-fsanitize=address,undefined` (RelWithDebInfo) — **5/5 PASS**, 0 memory-safety or undefined-behavior findings (note: `ASAN_OPTIONS=detect_leaks=0` suppresses a known 1168-byte static init leak in system Ubuntu `libx265.so.199`).

---

## 5. Multi-Platform Repeatability Benchmarks & Noise-Calibrated Gating

All platforms were benchmarked using [lmflow/benchmarks/repeat_benchmark.py](../lmflow/benchmarks/repeat_benchmark.py) (median + MAD% across repeated runs):

| Benchmark Case | Linux x86_64 (5975WX, n=5) | Android SM8850 (n=3) | Android MT6881 (n=3) | Android MT6858 (n=3) |
|---|---|---|---|---|
| `pass_through/buffer_768k` | 378,576 pps (±0.25%) | 74,032 pps (±1.94%) | 347,929 pps (±0.29%) | 305,042 pps (±0.51%) |
| `pass_through/i64` | 369,477 pps (±0.32%) | 71,678 pps (±2.02%) | 316,321 pps (±0.52%) | 280,192 pps (±0.15%) |
| `invert/buffer_256b` | 345,645 pps (±0.29%) | 63,560 pps (±1.96%) | 252,709 pps (±1.18%) | 222,741 pps (±0.98%) |
| `invert/buffer_768k` | 23,412 pps (±0.90%) | 15,289 pps (±1.57%) | 9,595 pps (±0.66%) | 10,007 pps (±0.27%) |
| `alloc/buffer_4k_8m` | 26.5 pps (±0.86%) | 13.7 pps (±0.90%) | 12.1 pps (±0.07%) | 13.4 pps (±0.44%) |
| `pool_256m/buffer_4k_8m` | 127.8 pps (±8.66%) | 24.1 pps (±0.25%) | 65.4 pps (±0.02%) | 68.7 pps (±0.10%) |

### Noise-Calibrated Regression Thresholds

Observed run-to-run MAD spans **0.02%–2.02%** for steady-state cases and up to **8.66%** for OS page-fault-sensitive large-buffer pool benchmarks (`pool_256m/buffer_4k_8m` on Linux). To prevent flaky false alarms while catching real regressions, [lmflow/benchmarks/compare_reports.py](../lmflow/benchmarks/compare_reports.py) now supports noise-calibrated gating:

```bash
python3 lmflow/benchmarks/compare_reports.py baseline.json candidate.json \
  --fail-on-regression --min-regression-percent 5.0 --mad-multiplier 3.0
```

For each benchmark case, the effective regression tolerance is `max(min_regression_percent, mad_multiplier * max(baseline_mad_pct, candidate_mad_pct))`. On back-to-back Linux x86_64 `n=5` runs, `pass_through/*`, `invert/*`, and `alloc/*` retain a tight **5.0%** threshold while `pool_256m/buffer_4k_8m` automatically widens to **25.96%**, producing **0 false regressions**.

---

## 6. Sanitizer Gate Stability Review (`safety · asan/miri`)

Audited the last **50** CI workflow runs (`.github/workflows/ci.yml`) on `lmflow-ai/lmflow`:

| Metric | Value |
|---|---|
| Total runs sampled | 50 |
| Completed runs of `safety · asan/miri (advisory)` | **46** (4 cancelled on superseded pushes) |
| Passes | **46 / 46 (100.0%)** |
| Failures / false positives | **0** |
| Current branch protection status | `safety · tsan (concurrency, required)` is required; `safety · asan/miri (advisory)` is not yet in `required_status_checks` |

**Recommendation**: `safety · asan/miri` has demonstrated 100% pass stability across 46 consecutive completed CI runs with zero toolchain or Miri false positives. It is ready for promotion to a required branch-protection check on `main` once maintainers wish to enforce it (repository branch protection rules require admin configuration outside PR diffs).

---

## 7. Remaining Scope Tracked in #534

- **Apple physical devices (iOS / macOS Apple Silicon)** and **HarmonyOS physical devices**: not present in the local test lab; cross-compilation, XCFramework/SwiftPM packaging, and macOS FFmpeg runtime isolation remain covered by CI/release workflows.
- **Physical V4L2 / CoreAudio / WASAPI / AVFoundation camera & microphone soak tests**: this headless Linux host has no attached `/dev/video*` or capture devices; synthetic capture & real-device CameraX/RTSP soak remains tracked in [#534](https://github.com/lmflow-ai/lmflow/issues/534).
