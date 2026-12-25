# LMFlow kernel plugins

The CLI can load out-of-tree C/C++ kernels at startup without rebuilding LMFlow. Plugins use the
stable C ABI in `lmflow/plugin.h` and `lmflow/plugin.hpp`; they register the same kernel vtables and
packet types as statically linked kernels.

## Using plugins

Install prebuilt plugins with `lmflow plugin install`, put a plugin in the **`kernels/` directory
next to the `lmflow` executable**, or add directories to `LMFLOW_KERNEL_PATH` (the platform
path-list separator is `:` on Unix and `;` on Windows):

```bash
lmflow plugin search
lmflow plugin install lmflow-onnx
lmflow plugin install github:lmflow-ai/lmflow-whisper@v0.7.0
lmflow plugin list
lmflow plugin verify
```

```text
lmflow-install/
  bin/
    lmflow
    kernels/
      liblmflow_example.so       # .dylib on macOS, .dll on Windows
```

```bash
lmflow kernels --json
lmflow kernels --json --contracts
lmflow check-config graph.yaml --json
lmflow run graph.yaml --json
LMFLOW_KERNEL_PATH=/opt/lmflow-plugins lmflow kernels --json --contracts
```

Pass `--contracts` to `lmflow kernels` (with or without `--json`) to statically probe each
registered kernel's declared input/output port indices or tags, payload types (concrete built-ins,
registered custom types, or `any`), dynamic/variadic port patterns, and `required_side_packets`
without instantiating any kernel.

`check-config`, `run`, and `kernels` load plugins. `--help`, `--version`, and `plugin` do not.
Discovery is non-recursive, scans `<exe-dir>/kernels/` first, then `LMFLOW_KERNEL_PATH`, then
host-compatible shared plugins installed in `$LMFLOW_PLUGIN_HOME` (default
`$XDG_DATA_HOME/lmflow/plugins` or `~/.local/share/lmflow/plugins` on Unix,
`%LOCALAPPDATA%\lmflow\plugins` on Windows). Discovery never performs network I/O, sorts paths for
deterministic order, and canonicalizes paths so the same file is not loaded twice. The current
working directory is **never** searched. A missing plugin directory is ignored; an unreadable
directory, missing entry point, ABI mismatch, or registration error fails the command with exit code
1 before graph execution. On Windows, a DLL that does not export
`lmflow_kernel_plugin_abi_version` is treated as a private dependency: it is loaded and retained but
not registered. A DLL that exports the marker must also export
`lmflow_kernel_plugin_register`; otherwise discovery fails. Other platforms require every discovered
shared library to be a plugin.

Plugin handles are owned by a process-wide PluginManager and remain loaded until the CLI exits.
There is no unload API. The CLI stages every discovered plugin's kernel and custom-type callbacks
in a private batch; only after every plugin has registered successfully does the core validate and
publish the complete batch. A discovery, ABI, callback, or batch-validation failure leaves the
core registries unchanged. Kernel names share one global registry with built-ins: duplicate names
are rejected. Exact duplicate custom type descriptors are idempotent; conflicting descriptors are
rejected.

## Kernel ABI

The engine uses the v6 C ABI (`LMFlowKernelVTable`, `lmflow_abi_version() == 6`) exclusively. Its callbacks are `create/get_contract/initialize/begin_run/process/end_run/shutdown/destroy`; Initialize is once per instance, BeginRun/EndRun occur once per run, and Shutdown is once at final teardown.

The loader requires plugin ABI 3 and core ABI 6. Every plugin must export `lmflow_kernel_plugin_core_abi_version()` returning `LMFLOW_ABI_VERSION`; the CLI and Python loaders call it after checking plugin ABI 3 and before resolving or invoking `lmflow_kernel_plugin_register()`. Plugins that omit this export or report any core ABI other than 6 are rejected before registration or any kernel callback. Plugin ABI 3 is unchanged because the registration API layout and callback contract are unchanged; core ABI 6 is an intentional binary break. The built-in Rust FileSource/FileSink kernels and the C++ helper use the same lifecycle.

A present `create` callback must return a non-NULL instance pointer. Returning NULL reports construction failure and is rejected before any lifecycle callback or `destroy`; stateless kernels must set `create` to NULL. Core ABI 6 makes this allocation contract explicit. Plugins built for core ABI 5 must be rebuilt against the v6 headers and host; they are rejected during loading rather than interpreted through a compatibility adapter. Plugins that used a present `create` returning NULL as a stateless shortcut must set `create` to NULL. The bundled C++ helper and Python adapter already treat NULL as construction failure.

### ABI Stability Commitment (0.5.x–0.10.x)

Starting with **v0.5.0** and explicitly preserved through **v0.10.0** and the **`0.10.x`** line,
**Core ABI v6** (`LMFLOW_ABI_VERSION == 6` in `lmflow/flow.h`) and **Plugin ABI v3**
(`LMFLOW_KERNEL_PLUGIN_ABI_VERSION == 3` in `lmflow/plugin.h`) remain **frozen as additive-only
binary interfaces**:

- No existing C struct layout, enum discriminant, vtable slot, exported symbol signature, or
  lifecycle/ownership contract changed across `v0.5.0`, `v0.5.1`, `v0.7.0`, `v0.8.0`, `v0.9.0`, and `v0.10.0`, and
  none will change across `0.10.x`.
- Out-of-tree plugins compiled against `v0.5.0`–`v0.9.0` headers remain
  binary-compatible with `v0.10.x` CLI, Python, C/C++, Android, and Apple hosts without recompilation.
- New capabilities across `0.5.x`–`0.10.x` (sticky inputs, deadline-bounded batching, additive
  `lmflow_ctx_request_continue` streaming continuation, zero-downtime live options control plane
  via `LMFlowKernelHooks` / `LMFlowKernelPluginApi::register_kernel_hooks`, `lmflow plugin` CLI,
  live `--ui` inspector, Prometheus stats export, OpenCL kernels, Windows FFmpeg runtime loading,
  and standalone plugins) layer on top of existing ABI v6 / Plugin ABI v3 contracts or strictly
  additive host APIs.
- `LMFlowKernelPluginApi` grew strictly additively in v0.8.x by appending `register_kernel_hooks`
  at offset 40 (base v3 size `LMFLOW_KERNEL_PLUGIN_API_V3_BASE_SIZE == 40`, current size 48).
  `lmflow/plugin.hpp` checks `api->struct_size >= LMFLOW_KERNEL_PLUGIN_API_V3_BASE_SIZE` and copies
  only `min(api->struct_size, sizeof(LMFlowKernelPluginApi))` bytes, preserving bidirectional
  compatibility with v0.5–v0.7 hosts and plugins. See [runtime-control-plane.md](runtime-control-plane.md).
- Any future breaking ABI cleanup (if ever required) is deferred to `v1.0.0`, with an explicit
  increment to `LMFLOW_ABI_VERSION` and/or `LMFLOW_KERNEL_PLUGIN_ABI_VERSION` and a migration
  note in `CHANGELOG.md`.

## Bundled C++ kernels

When `LMFLOW_BUILD_CLI=ON`, the CLI contains only the Rust `FileSource` and `FileSink` host adapters;
all 26 bundled base/image C++ kernels are always compiled into `kernels/liblmflow_cpp_plugin`
beside the executable. Moving or copying the CLI without that directory removes the C++ kernel
inventory. There is no statically linked CLI mode.

The static `lmflow_kernels.a` target is still built and installed as the explicit
`lmflow::kernels` target for C/C++ SDK consumers that want direct static registration. It is not
linked into `lmflow::lmflow`, the Python extension, or the CLI. Optional FFmpeg kernels remain
separate `liblmflow_audio_plugin` and `liblmflow_video_plugin` modules when
`LMFLOW_BUILD_FFMPEG_PLUGINS=ON`.

## Bundled Python base kernels

When `LMFLOW_BUILD_PYTHON=ON`, `_lmflow` links the shared LMFlow core and loads the same bundled
base/image kernels from `liblmflow_cpp_plugin` at import time. This base plugin is required: a
missing or incompatible plugin fails `import lmflow` with a clear diagnostic. FFmpeg media
plugins are the only optional kernel plugins.

## Optional Python FFmpeg plugins

When `LMFLOW_BUILD_PYTHON=ON`, `LMFLOW_BUILD_FFMPEG_PLUGINS=ON` builds `liblmflow_ffmpeg_audio_plugin` and
`liblmflow_ffmpeg_video_plugin` under the Python package's `kernels/` directory. The extension
links the shared LMFlow core, and the plugins use the same C ABI as CLI plugins. Unlike the CLI,
Python treats only these FFmpeg plugins as optional: each is attempted independently, and a
loader, ABI, registration, or FFmpeg failure is recorded without failing `import lmflow`. Each
plugin's registrations are staged and atomically published independently, so a failed optional
plugin cannot leave partial kernel or type entries behind.

These plugins are compiled against FFmpeg 7.x headers but have no link-time FFmpeg dependency
(named `liblmflow_ffmpeg_{audio,video}_plugin.so` on Linux, `.dylib` on macOS, and
`lmflow_ffmpeg_{audio,video}_plugin.dll` on Windows).
At registration time they resolve versioned FFmpeg 7.x shared libraries with `dlopen`/`dlsym`
on POSIX or `LoadLibraryExW`/`GetProcAddress` on Windows,
validate all required symbols and ABI major versions, and retain the handles for the process
lifetime. `lmflow.has_ffmpeg_kernels()` reports whether either plugin loaded;
`lmflow.ffmpeg_kernel_load_error()` returns diagnostics, including partial-load failures.
`LMFLOW_FFMPEG_LIBRARY_DIR` adds a nonstandard runtime search directory (`:`-separated on POSIX,
`;`-separated on Windows), while
`LMFLOW_DISABLE_FFMPEG_KERNELS=1` skips loading entirely. On glibc, the preflight
resolves an already-loaded SONAME first, then the generic `/etc/ld.so.cache`
entry, before falling back to the standard library directories. The cache is
parsed directly because `RTLD_NOLOAD` can only reuse objects that are already
loaded; it cannot discover an unloaded library registered through
`/etc/ld.so.conf.d/`. A privileged Linux integration regression registers such a
directory with `ldconfig`, clears both library-path overrides, and verifies that
the runtime loads the cache-selected `libavutil` by its canonical path.

On glibc, the loader uses `RTLD_DEEPBIND` only when no sanitizer runtime or allocator
interposition is active. The support contract for AddressSanitizer and allocators preloaded
through `LD_PRELOAD` (for example jemalloc or tcmalloc) requires ordinary symbol interposition
across the host/FFmpeg allocation boundary **and no conflicting globally visible host FFmpeg
symbols**. When interposition is active, the loader uses `RTLD_LOCAL` and preflights every
selected FFmpeg file before any real `dlopen`. The preflight parses the ELF dynamic, symbol,
hash, and symbol-version tables using bounds checked against the file's mapped `PT_LOAD`
segments; malformed or unsupported metadata fails closed. It compares every defined,
default-visibility or `STV_PROTECTED` `GLOBAL`/`WEAK` export, including internal and transitive
references such as `av_log`, with the process-wide scope using the export's exact symbol version
when one is present. Protected definitions bind references inside their defining object locally,
but a dependent DSO's relocation can still bind a same-named host definition, so they receive
the same conservative conflict check as default-visibility exports. Hidden and internal symbols
are not externally preemptible and are excluded. Hidden-version defined exports are checked
because glibc relocations can bind them to a host definition. The check also covers glibc's
unversioned fallback in both directions: a versioned candidate export conflicts with an
unversioned host definition, and an unversioned candidate export conflicts with a hidden
versioned host definition. Exports with different versions are allowed, as are definitions
already loaded from the same inode. Absolute (`SHN_ABS`) exports are accepted only when an
existing host definition has the same address.

Validation completes before relocations or constructors can call a conflicting host ABI.
If a file cannot be inspected, or a conflicting host FFmpeg definition is found, the plugin
fails to load explicitly rather than silently binding through the wrong library; remove the
conflicting host FFmpeg symbols when using an interposed allocator or sanitizer. The ELF
preflight and its GNU/SysV-hash, malformed-metadata, symbol-version, absolute-symbol,
protected-symbol binding/conflict, and constructor-time regressions are Linux/glibc-specific.

macOS does not use `RTLD_DEEPBIND`. Its dyld two-level namespace records the provider of each
undefined symbol at link time instead of doing Linux-style global-symbol preemption, and
`RTLD_LOCAL` keeps the selected FFmpeg dylibs out of the process-wide lookup scope. The same
portable isolation regression runs in macOS CI: it preloads a conflicting host ABI, verifies
that FFmpeg neither calls nor replaces those host symbols, and executes WAV/MP3/WAV graphs.

Windows PE DLLs bind imports by `(DLL name, symbol name)` rather than a flat global namespace,
so no ELF preflight is needed. At registration time the Windows runtime loader resolves
`avutil-59.dll`, `swresample-5.dll`, `swscale-8.dll`, `avcodec-61.dll`, `avformat-61.dll`,
and `avdevice-61.dll` in topological order using `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
LOAD_LIBRARY_SEARCH_DEFAULT_DIRS`:

1. `LMFLOW_FFMPEG_LIBRARY_DIR` (`;`-separated directories, highest priority).
2. Directories on `PATH` containing the versioned DLL.
3. `LOAD_LIBRARY_SEARCH_DEFAULT_DIRS` (directories added via `os.add_dll_directory()` (keeping the returned handle alive across `import lmflow`), the
   application directory, and `System32`).

On Windows source builds, point CMake to an FFmpeg 7.x shared dev tree (headers + import `.lib`
files) via `-DLMFLOW_FFMPEG_ROOT=...` or the `LMFLOW_FFMPEG_ROOT` environment variable. If
FFmpeg 7.x development files are not found during configuration, CMake warns and disables this
option, producing a base extension without the media plugins.

## Loading out-of-tree plugins in Python (`lmflow.load_plugin`)

Python hosts can load out-of-tree Plugin ABI v3 / Core ABI v6 shared libraries at runtime with
`lmflow.load_plugin(path)` before building a graph:

```python
import lmflow

lmflow.load_plugin("/path/to/libmy_plugin.so")  # .dylib on macOS, .dll on Windows
```

- **Same binary across CLI and Python (Linux/macOS):** on POSIX, `load_plugin()` promotes the
  already-mapped host `liblmflow_core` shared library to `RTLD_GLOBAL` before `dlopen(..., RTLD_LOCAL)`,
  so a single plugin binary built against CMake `lmflow::plugin` / `lmflow_add_plugin()` (unresolved
  `lmflow_*` symbols) runs unchanged in both `lmflow` CLI and Python.
- **Windows link target:** a plugin targeting `lmflow.exe` links `lmflow_cli.lib`, while a plugin
  targeting Python or a shared-core host links `lmflow::core` (`lmflow_core.dll`). `load_plugin()`
  opens the canonical plugin path with `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
  LOAD_LIBRARY_SEARCH_DEFAULT_DIRS` so adjacent private DLLs resolve without polluting `PATH`.
- **Idempotence and atomic rollback:** loading the same canonical file path (including via
  symlinks) more than once is a no-op. ABI mismatches, missing entry points, or duplicate kernel
  names raise `RuntimeError` and leave core registries unchanged. Loaded DSO handles remain
  resident for the process lifetime.

## Loading out-of-tree plugins in C, C++, and Rust

CLI, Python, and C/C++/Rust SDK hosts all share the same core loader (`lmflow::plugin_host`):

- **C ABI (`lmflow/flow.h`):**
  - `lmflow_load_plugin(const char *path)` — load a single Plugin ABI v3 / Core ABI v6 shared
    library atomically with canonical-path idempotence and process-lifetime DSO retention.
  - `lmflow_load_plugin_ex(const char *path, uint32_t flags)` — same as `lmflow_load_plugin`,
    accepting `LMFLOW_LOAD_PLUGIN_DEFAULT` (`0`) or `LMFLOW_LOAD_PLUGIN_USE_DEFAULT_SEARCH`
    (`1`, Windows standard DLL search order).
  - `lmflow_verify_plugin(const char *path, uint32_t *plugin_abi_out, uint32_t *core_abi_out)`
    — probe dynamic-link readiness and Plugin/Core ABI compatibility without calling
    `lmflow_kernel_plugin_register`.
- **C++17 (`lmflow/flow.hpp`):** `lmflow::load_plugin(path)` wraps `lmflow_load_plugin`.
- **Rust (`lmflow` crate):** `lmflow::verify_plugin`, `lmflow::load_plugin`,
  `lmflow::load_plugin_with_options`, and `lmflow::load_plugin_batch`.

## Out-of-tree plugin ecosystem & starter template

Heavy domain or ML inference backends live out of tree as Plugin ABI v3 shared libraries so
contributors never need to clone or rebuild the LMFlow monorepo:

- **[`lmflow-ai/lmflow-plugin-template`](https://github.com/lmflow-ai/lmflow-plugin-template)** *(GitHub Template)* —
  5-minute starter repository built against the prebuilt `v0.5.1+` native SDK tarball using
  `find_package(lmflow CONFIG REQUIRED)` and `lmflow_add_plugin()`. Includes a C++17 kernel
  (`ThresholdKernel`), `KernelRunner` unit tests, CLI contract-probing & pipeline smoke tests
  (`--trace` / `--diag-dot`), an options documentation convention, and cross-platform CI.
- **[`lmflow-ai/lmflow-onnx`](https://github.com/lmflow-ai/lmflow-onnx)** —
  Flagship out-of-tree ONNX Runtime general-purpose inference, vision detection, and dense
  segmentation / alpha matting plugin (`OnnxInfer`, `OnnxDetect`, `OnnxDrawBoxes`,
  `OnnxJsonSink`, `OnnxSegment`, with configurable Execution Providers and `LMFlowGpuBuffer`
  zero-copy) demonstrating Python prototyping (`@lmflow.kernel` + `lmflow.load_plugin()`) and
  zero-Python native CLI deployment on the exact same YAML graph, complete with generic multi-I/O
  tensor and cross-plugin silhouette/cutout pipelines (`plugins/lmflow-image`), a reproducible
  4-arm benchmark, and a `--trace` / `--diag-dot` tuning workflow.
- **[`lmflow-ai/lmflow-whisper`](https://github.com/lmflow-ai/lmflow-whisper)** —
  Streaming audio AI plugin combining Silero/energy Voice Activity Detection (`AudioVadGate`)
  with `whisper.cpp` transcription (`WhisperTranscribe`), demonstrating `type: route` speech
  branching, `max_in_flight` concurrency, `on_error: skip` resilience, and `--trace` RTF/RSS
  benchmarks.
- **[`lmflow-ai/lmflow-ncnn`](https://github.com/lmflow-ai/lmflow-ncnn)** —
  Lightweight edge & mobile inference plugin wrapping Tencent NCNN (`NcnnInfer`) as both a
  dynamic Plugin ABI v3 shared module (`lmflow_add_plugin()`) and a static library
  (`liblmflow_ncnn_static.a`) cross-compiled for Android `arm64-v8a`, with `Graph::reset()`
  weight reuse and same-YAML Python-vs-CLI parity.

## Authoring a C++ plugin

Use a shared-library target, not an executable or static archive. Include `lmflow/plugin.hpp`
instead of `lmflow/flow.hpp` in every translation unit that registers kernels or custom types.
This defers static registration until the host has validated the plugin ABI.

```cpp
#include <lmflow/plugin.hpp>

class DoubleKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSetBuiltin(0, LMFLOW_TYPE_I64);
    c.OutputSetBuiltin(0, LMFLOW_TYPE_I64);
  }

  lmflow::Status Initialize(lmflow::Context&) override {
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    int64_t value = 0;
    LMFLOW_RET_CHECK_MSG(cc, cc.Input(0).AsI64(&value), "input is not an integer packet");
    cc.Emit(0, lmflow::Packet::FromI64(value * 2));
    return lmflow::Status::Ok();
  }
};

namespace {
lmflow::KernelRegistration<DoubleKernel> g_double_registration("ExampleDouble");
}  // namespace
LMFLOW_DEFINE_KERNEL_PLUGIN()
```

Against an installed LMFlow SDK (`cmake --install`), use `find_package(lmflow REQUIRED)` with
`lmflow_add_plugin()` (or link `lmflow::plugin` directly). The SDK also exports `lmflow::cli`
(`LMFLOW_CLI_EXECUTABLE`) when built with `-DLMFLOW_BUILD_CLI=ON`:

```cmake
cmake_minimum_required(VERSION 3.18)
project(lmflow_example LANGUAGES CXX)

find_package(lmflow REQUIRED)

# Sets MODULE + PIC + .dylib suffix on macOS + LMFLOW_KERNEL_PLUGIN=1 + host link policy.
lmflow_add_plugin(lmflow_example example.cc)
```

Do not link `lmflow::core_static`, `lmflow::kernels`, or `lmflow::lmflow` into a CLI plugin:
kernel and packet registrations must go through the host callbacks.

`flow.hpp` hides the per-plugin registration queue and API state from dynamic symbol lookup. This keeps
independent plugins from sharing inline function-local state through ELF symbol interposition. Keep those
internals hidden when applying custom visibility flags; only the three C entry points need default visibility.

### Platform link requirements

The CLI exports the `lmflow_*` C ABI from its executable. Plugins must leave those symbols
unresolved for the host to supply:

| Platform | Plugin suffix | Link requirement |
|---|---|---|
| Linux | `.so`, `.so.*` | Shared module with unresolved `lmflow_*` symbols; do not link `liblmflow.so` or `liblmflow.a`. |
| macOS | `.dylib` | Link with `-Wl,-undefined,dynamic_lookup`; do not link a second LMFlow framework/library. |
| Windows | `.dll` | Link against the `lmflow.exe` import library (`lmflow_cli.lib` beside the CLI when built by CMake). Plugins need the matching MSVC runtime. |

On Linux, a plugin compiled with a different C++ standard library ABI from the host is not safe.
On Windows, the CLI loads an absolute plugin path with `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
LOAD_LIBRARY_SEARCH_DEFAULT_DIRS`: private dependencies are searched beside that plugin, while the
working directory and raw `PATH` entries are not added. When `LMFLOW_FFMPEG_LIBRARY_DIR` is set to
one or more explicit absolute directories, the CLI registers them via `AddDllDirectory` so native
FFmpeg plugins resolve external FFmpeg DLLs without searching `PATH` or the working directory. Keep
each plugin and its own dependencies in an explicitly trusted installation directory. Before loading, the CLI also rejects a plugin set whose
directories contain different DLL files with the same basename, because Windows can otherwise bind
both plugins to the first same-named module already loaded. Rename private dependencies or move the
plugins into separate processes when they need incompatible same-named DLLs.

## ABI and failure behavior

- A plugin exports `lmflow_kernel_plugin_abi_version()`,
  `lmflow_kernel_plugin_core_abi_version()`, and
  `lmflow_kernel_plugin_register(const LMFlowKernelPluginApi*)`.
- Plugin ABI **3** is the only supported plugin ABI. Registration callbacks are synchronous and thread-affine: plugins submit every kernel/type registration on the entry point's calling thread before returning. The host validates `struct_size` and the exact ABI version before calling registration, then atomically publishes the staged batch.
- Core ABI **6** is the only supported core ABI. The required plugin core-version query lets the loader reject an incompatible plugin before resolving or invoking its registration entry point. The host also supplies a `core_abi_version` marker function for defense in depth inside the registration API.
- The API contains kernel registration, custom type registration, and an optional error callback.
  The C++ helper validates the API struct size/version and uses the callbacks only while flushing
  registrations during the entrypoint. Its RegisterType<T>() helper may lazily register a type
  through the host's ordinary C ABI later, when a graph contract or packet first uses that type.
- The CLI collects registration callbacks for the complete discovered plugin set before publishing
  them. Core validates all kernel names and type descriptors, then publishes the batch under the
  fixed type-registry-to-kernel-registry lock order. A failed callback or validation leaves both
  registries unchanged. Opened plugin handles remain owned by the process-wide PluginManager even
  when registration fails; the CLI exits without attempting unsafe unload. The lower-level batch
  C API copies descriptors and function pointers, not executable code: any host using it directly
  must keep the DSO and factory storage alive while registered kernels may still be used.
- Plugin ABI and core ABI markers are independent. Plugin ABI 3 requires core ABI 6, reported by the plugin query and by both host functions `lmflow_abi_version()` and `lmflow_kernel_abi_version()`. Incompatible combinations are rejected before registration and before any vtable callback.

## Trust boundary

Native plugins execute inside the host process with the host's operating-system privileges. They can read or modify host-accessible data, access the network, terminate the process, or execute arbitrary native code. ABI validation and atomic registration protect compatibility and registry integrity; they do not sandbox a plugin, authenticate its publisher, or prove that its code is safe.

### Plugin trust and provenance policy

Treat plugin trust as a deployment decision, not as a property inferred from successful loading:

- **Official:** published from a project-controlled repository/release. Prefer an immutable release tag or versioned artifact; verify the published checksum and any available signature or build attestation against the release source. “Official” identifies provenance, not a guarantee that every version has undergone an independent security audit.
- **Community:** maintained outside the LMFlow project. Review the source, maintainer, release history, dependencies, and artifact provenance before installation. Do not imply that community plugins are reviewed or audited by LMFlow.
- **Experimental:** pre-release, prototype, or otherwise insufficiently established plugins. Keep them out of production hosts unless the operator explicitly accepts the risk.

Install plugins only from sources you trust, into administrator-controlled directories that are not writable by untrusted users or workloads. Restrict write access to the plugin directory and its parent directories; protect environment-based search-path configuration (including `LMFLOW_KERNEL_PATH`) from untrusted modification. Avoid shared writable mounts and never treat the current working directory as a trusted plugin source.

For a production release, retain the plugin's exact version, source repository and immutable tag/commit, downloaded artifact, checksum, and available signature/attestation alongside deployment records. A checksum detects accidental or unauthorized artifact changes only when compared with a trusted expected value; a signature/attestation is meaningful only when its signer/identity and verification chain are independently trusted. Do not claim signature enforcement unless the host actually verifies it.

If a plugin is suspected compromised, stop deploying it, remove it from trusted plugin paths, block the affected version/artifact in deployment policy, preserve the artifact and logs for investigation, and roll hosts to a known-good release. Because loaded native libraries remain resident for process lifetime, revocation requires restarting affected host processes after removing the compromised plugin. Rebuild/redeploy only after verifying the replacement artifact and its provenance.

### Manifest and release provenance

The out-of-tree [`lmflow-plugin-template`](https://github.com/lmflow-ai/lmflow-plugin-template) already defines the `plugin.yaml` convention (schema version, plugin name/version/license, Core and Plugin ABI requirements, library target, kernel contracts, options, metadata, and counters). Use that file as the plugin's descriptive manifest; do not introduce a second manifest format or duplicate its options/README convention.

The current template manifest does **not** establish publisher identity or artifact integrity, and the LMFlow loaders do not parse it or verify signatures/checksums. Keep provenance and integrity evidence in the release channel for now: publish from a controlled source repository, use immutable version tags/releases, provide checksums for downloadable artifacts, and publish signatures or build attestations when available. Operators should record the source commit and verify evidence independently. Any future addition of publisher/source/integrity fields to `plugin.yaml`, or any host-side verification, must be coordinated with issue #528 and separately reviewed; it must not be described as enforced until the loader actually implements and tests it.


## Cross-plugin GPU buffers (`LMFlowGpuBuffer`)

To pass GPU tensors, Vulkan buffers, OpenCL buffers, Linux DMA-BUFs, or Android
`AHardwareBuffer`s across independently compiled plugins without CPU round-trips,
use the additive ABI v1 contract in `lmflow/gpu_buffer.h` / `lmflow/gpu_buffer.hpp`.
See [docs/gpu-buffer-contract.md](gpu-buffer-contract.md) for the descriptor layout,
external-memory export (`export_memory_fd`), synchronization semantics, and adapter
bridge kernels (`VkExportGpuBuffer`, `VkImportGpuBuffer`, `OclExportGpuBuffer`,
`OclImportGpuBuffer`, `VideoDecodeHw`, `GpuBufferFromHost`, `GpuBufferToHost`).

## Tests

Configure with `-DLMFLOW_BUILD_CLI=ON -DLMFLOW_BUILD_TESTS=ON` and run:

```bash
ctest --test-dir build -R 'kernel_plugin_cli|plugin_batch_rollback_recovery|python_plugin_loader' \
  --output-on-failure
```

The CLI integration test builds real shared-library fixtures and covers default discovery,
`LMFLOW_KERNEL_PATH`, working-directory exclusion, canonical-path deduplication, graph execution,
custom C++ packet types, independent plugins loaded together, ABI mismatch, missing entry points, and
duplicate registration. On Windows, `windows_plugin_private_dependency` additionally verifies that a
private dependency beside the plugin wins over a same-named working-directory decoy and that two
plugin directories with different same-named dependencies are rejected before loading. Rust plugin
tests also compile and load real C DSOs through the production loader, verify atomic publication and
duplicate rollback, and prove a failed load remains retained and callable.

The batch rollback/recovery test uses the public batch C ABI with real DSOs. It forces duplicate
kernel validation to fail after a custom type and kernel were staged, verifies whole-batch rollback
when a later plugin fails, and confirms previously committed plugins remain executable across later
failed loads. The Python-loader tests compile the same native loader used by the extension and cover
successful required/optional plugin publication, idempotence, required-plugin failure rollback, and
optional-plugin failure preserving an earlier required plugin. Each Python-loader scenario runs in a
separate process because attempt/loaded state is intentionally process-global.
