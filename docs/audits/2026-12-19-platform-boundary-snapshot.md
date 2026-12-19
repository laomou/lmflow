# Platform and audit evidence snapshot — 2026-12-19

## Scope and status

This report records the current verification snapshot for the platform/audit batch. It is **not** a claim that #276, #237, or #238 is complete.

- Base reviewed: `c1090d1` (merge of #422), plus the uncommitted platform/audit branch changes at the time of writing.
- Implementation branch: `fix/platform-audit-batch`.
- Related delivered batches: #418 (v5 lifecycle), #419 (reset state), #420 (memory safety), #421 (Python lifecycle), #422 (config/schema).
- Review method: source inspection, deterministic regressions, local Rust/C++/Python builds, targeted ASan/UBSan, repeated tests, Windows cross-check, and inspection of the CI matrix.
- Discipline: static inspection is not dynamic validation; CI success is not proof of correctness; unavailable hardware is **unverified**, not passed.

## Production inventory and coverage matrix

Generated/vendor code is excluded: `third_party/**`, build outputs, `target/**`, `build*/**`, and generated Vulkan `*_spv.h` files. Test-only files are inventoried separately below.

### Rust core — 51 source files

Reviewed or directly exercised in the lifecycle, memory-safety, Python-lifecycle, and config/schema batches:

- `lmflow/core/src/block.rs`
- `lmflow/core/src/config.rs`
- `lmflow/core/src/context.rs`
- `lmflow/core/src/expand.rs`
- `lmflow/core/src/ffi/context.rs`
- `lmflow/core/src/ffi/graph/diagnostics.rs`
- `lmflow/core/src/ffi/graph/input_poller.rs`
- `lmflow/core/src/ffi/graph/lifecycle.rs`
- `lmflow/core/src/ffi/graph/mod.rs`
- `lmflow/core/src/ffi/graph/observer.rs`
- `lmflow/core/src/ffi/kernel.rs`
- `lmflow/core/src/ffi/kernel_runner.rs`
- `lmflow/core/src/ffi/packet.rs`
- `lmflow/core/src/graph.rs`
- `lmflow/core/src/graph/admission.rs`
- `lmflow/core/src/graph/backpressure.rs`
- `lmflow/core/src/graph/build.rs`
- `lmflow/core/src/graph/introspect.rs`
- `lmflow/core/src/graph/lifecycle.rs`
- `lmflow/core/src/graph/node.rs`
- `lmflow/core/src/graph/poller.rs`
- `lmflow/core/src/graph/scheduler.rs`
- `lmflow/core/src/graph/subscription.rs`
- `lmflow/core/src/kernel.rs`
- `lmflow/core/src/kernel_api.rs`
- `lmflow/core/src/kernel_runner.rs`
- `lmflow/core/src/metadata.rs`
- `lmflow/core/src/packet.rs`
- `lmflow/core/src/runtime.rs`
- `lmflow/core/src/trace.rs`

Inventoried but not independently re-reviewed in this batch:

- `lmflow/core/src/buffer_pool.rs`
- `lmflow/core/src/diagnostic.rs`
- `lmflow/core/src/dot.rs`
- `lmflow/core/src/executor.rs`
- `lmflow/core/src/executor/delegating.rs`
- `lmflow/core/src/executor/platform.rs`
- `lmflow/core/src/executor/stats.rs`
- `lmflow/core/src/executor/thread_pool.rs`
- `lmflow/core/src/ffi/mat.rs`
- `lmflow/core/src/ffi/mod.rs`
- `lmflow/core/src/graph/admission_tests.rs` (test support)
- `lmflow/core/src/graph/dot/mod.rs`
- `lmflow/core/src/graph/dot/snapshot.rs`
- `lmflow/core/src/graph/dot/theme.rs`
- `lmflow/core/src/graph/lifecycle_tests.rs` (test support)
- `lmflow/core/src/invocation.rs`
- `lmflow/core/src/lib.rs`
- `lmflow/core/src/lifecycle.rs`
- `lmflow/core/src/mat.rs`
- `lmflow/core/src/status.rs`
- `lmflow/core/src/timestamp.rs`

Reason: outside the concrete defect batches; no new independent invariant review was performed here.

### C ABI and C++ public wrappers

Reviewed:

- `lmflow/include/lmflow/flow.h`
- `lmflow/include/lmflow/flow.hpp`
- `lmflow/include/lmflow/plugin.h`
- `lmflow/include/lmflow/plugin.hpp`

Evidence: v5 ABI migration (#418), packet typing/destructor containment (#420), lifecycle and option-array C APIs (#418/#420). The native C fixture and external C++ consumer are built in CI.

Not independently re-reviewed in this batch:

- `lmflow/core/src/ffi/mat.rs` and the full external-buffer callback matrix.
- Every C++ SDK consumer configuration and ABI-layout permutation.

### C++ kernels — 39 `.cc` files and 10 internal headers

Directly changed or re-reviewed in this or the immediately preceding reset batch:

- `lmflow/cpp/kernels/affine.cc`
- `lmflow/cpp/kernels/cast.cc`
- `lmflow/cpp/kernels/clamp.cc`
- `lmflow/cpp/kernels/invert.cc`
- `lmflow/cpp/kernels/reduce.cc`
- `lmflow/cpp/kernels/sum.cc`
- `lmflow/cpp/kernels/buffer_util.hpp`
- `lmflow/cpp/kernels/audio/audio_capture.cc`
- `lmflow/cpp/kernels/audio/audio_encode.cc`
- `lmflow/cpp/kernels/audio/audio_file_read.cc`
- `lmflow/cpp/kernels/audio/audio_file_write.cc`
- `lmflow/cpp/kernels/video/video_capture.cc`
- `lmflow/cpp/kernels/video/video_encode.cc`
- `lmflow/cpp/kernels/video/video_file_read.cc`
- `lmflow/cpp/kernels/video/video_file_write.cc`
- `lmflow/cpp/kernels/video/media_mux.cc`
- `lmflow/cpp/kernels/ffmpeg/audio_ffmpeg.hpp`
- `lmflow/cpp/kernels/ffmpeg/video_ffmpeg.hpp`
- `lmflow/cpp/kernels/cv/image_sequence_read.cc`
- `lmflow/cpp/kernels/cv/image_sequence_write.cc`
- `lmflow/cpp/kernels/range_source.cc`

Inventoried but not independently re-reviewed in this batch:

- `lmflow/cpp/kernels/compute_scalar.cc`
- `lmflow/cpp/kernels/filter.cc`
- `lmflow/cpp/kernels/mux.cc`
- `lmflow/cpp/kernels/passthrough.cc`
- `lmflow/cpp/kernels/scale.cc`
- `lmflow/cpp/kernels/sink.cc`
- `lmflow/cpp/kernels/split.cc`
- `lmflow/cpp/kernels/zip.cc`
- `lmflow/cpp/kernels/cv/crop.cc`
- `lmflow/cpp/kernels/cv/flip.cc`
- `lmflow/cpp/kernels/cv/image_buffer.cc`
- `lmflow/cpp/kernels/cv/image_decode.cc`
- `lmflow/cpp/kernels/cv/image_encode.cc`
- `lmflow/cpp/kernels/cv/image_geometry.cc`
- `lmflow/cpp/kernels/cv/image_io.cc`
- `lmflow/cpp/kernels/cv/image_read.cc`
- `lmflow/cpp/kernels/cv/resize.cc`
- `lmflow/cpp/kernels/cv/image_to_ascii.cc`
- `lmflow/cpp/kernels/cv/image_write.cc`
- `lmflow/cpp/kernels/cv/image_sequence.hpp`
- `lmflow/cpp/kernels/cv/image_io.hpp`
- `lmflow/cpp/kernels/cv/image_geometry.hpp`
- `lmflow/cpp/kernels/cv/image_buffer.hpp`
- `lmflow/cpp/kernels/integer_util.hpp`
- `lmflow/cpp/kernels/kernel_api.hpp`
- `lmflow/cpp/kernels/ffmpeg/ffmpeg_common.hpp`
- `lmflow/cpp/kernels/audio/audio_decode.cc`
- `lmflow/cpp/kernels/video/video_decode.cc`

Reason: no new source-level boundary review beyond existing tests and prior batch changes.

### Python binding sources — 5 files

Reviewed:

- `lmflow/python/src/bindings.cc`
- `lmflow/python/src/python_callback.cc`
- `lmflow/python/src/python_callback.h`
- `lmflow/python/src/kernel_plugin.cc`
- `lmflow/python/src/kernel_plugin.h`

Evidence: #386/#385 callback and runner serialization (#420), #382/#387/#388/#389 lifetime fixes (#421), NumPy alias-policy regression (this branch). Python kernel plugin DLL search behavior on Windows remains outside #380/#381, whose scope is the CLI loader.

### Adapters and backends — 41 inventoried files

Reviewed or directly exercised:

- `lmflow/adapters/opencl/include/lmflow/opencl.hpp`
- `lmflow/adapters/opencl/tests/opencl_test.cc`
- `lmflow/adapters/opencl/tests/failure_test.cc`
- `lmflow/adapters/vulkan/include/lmflow/vulkan.hpp` (v5 migration and prior adapter tests)
- `lmflow/adapters/vulkan/tests/failure_test.cc`
- `lmflow/adapters/vulkan/tests/construction_failure_test.cc`
- `lmflow/adapters/vulkan/tests/exception_test.cc`
- `lmflow/adapters/opencv/include/lmflow/opencv.hpp` (inventory only; not independently re-reviewed)

Inventoried but not independently re-reviewed in this batch:

- `lmflow/adapters/opencl/kernels/affine.cc`
- `lmflow/adapters/opencl/kernels/bridge.cc`
- `lmflow/adapters/opencl/kernels/resize.cc`
- `lmflow/adapters/opencl/benchmarks/opencl_bench.cc`
- `lmflow/adapters/opencl/tests/chain_test.cc`
- `lmflow/adapters/opencl/tests/pool_test.cc`
- `lmflow/adapters/opencl/tests/resize_test.cc`
- `lmflow/adapters/opencl/tests/consumer/main.cc`
- `lmflow/adapters/vulkan/kernels/affine.cc`
- `lmflow/adapters/vulkan/kernels/bridge.cc`
- `lmflow/adapters/vulkan/kernels/resize.cc`
- `lmflow/adapters/vulkan/shaders/affine.comp`
- `lmflow/adapters/vulkan/shaders/resize.comp`
- `lmflow/adapters/vulkan/benchmarks/chain_bench.cc`
- `lmflow/adapters/vulkan/benchmarks/vulkan_bench.cc`
- `lmflow/adapters/vulkan/tests/chain_test.cc`
- `lmflow/adapters/vulkan/tests/pool_test.cc`
- `lmflow/adapters/vulkan/tests/resize_test.cc`
- `lmflow/adapters/vulkan/tests/vulkan_test.cc`
- `lmflow/adapters/vulkan/tests/consumer/main.cc`
- `lmflow/adapters/vulkan/tests/scale.comp`
- `lmflow/adapters/vulkan/tools/embed_spv.py`
- `lmflow/adapters/opencv/tests/opencv_test.cc`
- `lmflow/adapters/opencv/tests/consumer/main.cc`

Generated Vulkan SPIR-V headers and all CMake consumer files are build artifacts/configuration, not independent production modules; CMake files were inventoried but not line-by-line audited.

### Build, CI, tests, and benchmarks

Reviewed:

- `.github/workflows/ci.yml`
- Root `CMakeLists.txt` and component CMake registration as exercised by builds.
- `lmflow/benchmarks/README.md`, `repeat_benchmark.py`, `compare_reports.py`, `native_throughput.cc`, `python_throughput.py` (inventory and CI-smoke assessment only).

Not completed:

- A representative performance regression campaign with archived raw samples.
- Full review of release packaging workflows `.github/workflows/release.yml` and `docs.yml`.
- Full test-source audit for all 38 C++ tests and 62 Rust integration/doc test files.

## Public interface and ownership review outcomes

| Boundary | Outcome | Evidence / limitation |
|---|---|---|
| Rust `Kernel` / `KernelInstance` v5 lifecycle | Reviewed | #418; Initialize/BeginRun/EndRun/Shutdown split, Block and Runner regressions |
| Graph reset and Run Admission | Reviewed | #418/#420; generation leases, waiter ownership, reset wake/drain |
| C ABI v5 tables and handles | Reviewed | #418 native C fixture; #420 exact packet typing and destructor containment |
| Plugin registry / DSO lifetime | Reviewed | #418/#420; process-lifetime retention and atomic batch publication |
| Python callback and runner lifetime | Reviewed | #420/#421; callback-state ownership, runner serialization, Context expiry |
| Python Packet borrowing / NumPy adoption | Reviewed with documented precondition | #421 retained handles; #375 alias writes remain caller responsibility |
| C++ kernel reset state | Reviewed for affected built-ins | #419; two-run Graph reset regressions |
| External-buffer release callbacks | **Not completed** | Requires a dedicated ownership/fault-injection pass |
| Every public C++ adapter method | **Not completed** | Only changed/high-risk paths reviewed |
| Release/install matrix on every supported host | **Not completed** | CI evidence exists; not all environments were exercised locally |

## Concurrency and shutdown evidence

- Graph lifecycle, Run Admission, scheduler, backpressure, Poller, and reset paths were inspected in #418/#420/#422.
- Deterministic regressions cover old-run send/Poller isolation, waiter accounting, multi-output preflight, batch queue/bound snapshot consistency, Python runner serialization, and callback last-reference destruction.
- Repeated evidence from prior batches: admission/Graph-drop/Poller 50/50; lifecycle/C ABI/plugin 10/10; Python lifecycle/packet/embedded reinit 20/20; memory-safety concurrency tests 20–50 repetitions.
- This branch repeated numeric boundary, buffer utility, OpenCL failure, and NumPy adoption tests 20/20 each.
- Local C++ ASan/UBSan: `numeric_boundary_test`, `buffer_util_test`, and `lmflow_opencl_failure_test` passed 3/3 with `ASAN_OPTIONS=detect_leaks=0` and `UBSAN_OPTIONS=halt_on_error=1`.
- CI TSan is required; ASan and Miri are advisory `continue-on-error` jobs. Their success is useful evidence but not a complete proof.

## Backend qualification status

| Backend | Evidence available | Status / gap |
|---|---|---|
| FFmpeg | Local `ffmpeg_graph_test`; CI FFmpeg job; Python 3.8/3.11 FFmpeg 7 wheel tests | Happy-path, reset, invalid-format, and some failure paths covered. Malformed/truncated corpus, exhaustive flush/EAGAIN, allocation-fault matrix, and physical capture devices remain incomplete. |
| OpenCL | POCL CI; local no-device/failure tests; null-context and empty-buffer regressions | CPU ICD is not physical GPU qualification. External queue interop, in-flight teardown, mapping flags, and real GPU/driver behavior remain incomplete. |
| Vulkan | Local adapter suite and CI Vulkan job; v5 callback migration | No physical GPU qualification in this snapshot. Software Vulkan must not be reported as GPU coverage. |
| OpenCV | CI adapter/consumer/Python CV job | Local optional CV tests were skipped when the extension lacked OpenCV; no new independent adapter audit here. |
| Windows plugins | GNU cross-check, MSVC CI, new private-dependency fixture | Fixture covers DLL-load-dir selection, CWD-decoy resistance, kernel execution, private-dependency discovery, and duplicate-basename rejection once CI runs. No local Windows execution was available. |
| Android / iOS | CI cross-builds; Android Vulkan API 31 link check | Compile/link evidence only; no device execution. |
| macOS | CI native core/plugin tests | No local macOS execution in this snapshot. |

## Findings and remediation tracking

| Issue | Classification | Current evidence |
|---|---|---|
| #380 | Defect fixed in this branch | Windows loader uses explicit safe search flags; markerless DLLs are retained as private dependencies; fixture added |
| #381 | Defect mitigated by enforced policy | Windows loader rejects duplicate private DLL basenames before load; marked DLLs missing the register entrypoint still fail; fixture added |
| #368 | Defect fixed in this branch | Null OpenCL image context rejected before dereference; regression added |
| #373 | Defect fixed in this branch | Zero-element CPU buffers accept null data; Cast/Affine/Clamp/Reduce/Invert regressions added |
| #376 | Defect fixed in this branch | Sum emits only for normal termination; normal/error/cancel regression added |
| #374 | Intentional behavior, not a defect | Design explicitly specifies current floating-point rounding mode; documentation clarified |
| #375 | Documented caller precondition, not an implementation defect | Zero-copy adoption cannot revoke pre-existing aliases; regression demonstrates the contract |
| #382/#387/#388/#389 | Fixed by merged #421 | Issues still open at snapshot time; closure/reconciliation evidence is tracked separately |
| #276/#237/#238 | Open audit objectives | This snapshot is partial evidence, not completion |

## Validation actually run for this branch

- Full offline Rust core + CLI tests, `cargo fmt --check`, and `cargo clippy --all-targets -- -D warnings`: passed.
- CMake build with OpenCL enabled: passed.
- CTest: 27/27 passed, 4 physical OpenCL-device tests skipped, 0 failed.
- Full Python unittest: 175 tests passed, 4 optional-kernel tests skipped.
- Windows GNU target `cargo check`: passed.
- Windows fixture `.cc` syntax compilation: passed.
- Repeated regressions: numeric boundary, buffer utility, OpenCL failure, and NumPy adoption each 20/20.
- Post-fix Windows loader regression: full Rust core/CLI tests, fmt, Clippy, CTest 27/27 (4 OpenCL device skips), and Windows GNU `cargo check` passed.
- Targeted C++ ASan/UBSan: 3/3 passed.

## CI and portability assessment

The 15-job CI matrix covers headers, Rust, external C++ ABI/host alignment, CMake SDK/install/consumers, TSan, advisory ASan/Miri, Python 3.8/3.11 with FFmpeg 7, Windows MSVC Debug/Release/SDK/Python, Android NDK, macOS/iOS, OpenCV, FFmpeg, OpenCL POCL, and Vulkan.

Important limitations:

- ASan/Miri are advisory, not required gates.
- OpenCL uses POCL CPU ICD; no physical GPU is qualified.
- Android/iOS Vulkan evidence is compile/link only.
- No physical camera/microphone or GPU matrix was run locally.
- Windows fixture execution depends on CI; local evidence is cross-compilation and syntax checking.
- A skipped optional test is not a pass.

## Benchmark assessment

The benchmark tooling has repeat/compare scripts and unit tests, and CI runs `cargo bench --bench dispatch/throughput/packet -- --test` plus Python report-tool tests. That verifies the harness, not representative performance stability.

Not completed:

- Archived raw samples with hardware/compiler/dependency metadata.
- Repeated before/after comparison on representative graph sizes and backend workloads.
- Regression thresholds tied to observed noise.

Therefore no performance non-regression claim is made.

## Residual risk

The highest residual risks are unreviewed external-buffer ownership callbacks, incomplete backend fault-injection matrices, lack of physical GPU/capture-device qualification, advisory sanitizer coverage, and incomplete representative benchmark evidence. The concrete defects listed above are addressed or classified, but the repository-wide audit objectives #276/#237/#238 remain open until those gaps are closed with current-HEAD evidence.
