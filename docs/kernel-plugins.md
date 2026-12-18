# LMFlow kernel plugins

The CLI can load out-of-tree C/C++ kernels at startup without rebuilding LMFlow. Plugins use the
stable C ABI in `lmflow/plugin.h` and `lmflow/plugin.hpp`; they register the same kernel vtables and
packet types as statically linked kernels.

## Using plugins

Put a plugin in the **`kernels/` directory next to the `lmflow` executable**, or add directories to
`LMFLOW_KERNEL_PATH` (the platform path-list separator is `:` on Unix and `;` on Windows):

```text
lmflow-install/
  bin/
    lmflow
    kernels/
      liblmflow_example.so       # .dylib on macOS, .dll on Windows
```

```bash
lmflow kernels --json
lmflow check-config graph.yaml --json
lmflow run graph.yaml --json
lmflow --kernel-abi-v5 run graph.yaml --json
LMFLOW_KERNEL_PATH=/opt/lmflow-plugins lmflow kernels --json
```

`check-config`, `run`, and `kernels` load plugins. `--help` and `--version` do not. Discovery is
non-recursive, scans the executable-adjacent directory before `LMFLOW_KERNEL_PATH`, sorts paths
for deterministic order, and canonicalizes paths so the same file is not loaded twice. The current
working directory is **never** searched. A missing plugin directory is ignored; an unreadable
directory, missing entry point, ABI mismatch, or registration error fails the command with exit code
1 before graph execution.

Plugin handles are owned by a process-wide PluginManager and remain loaded until the CLI exits.
There is no unload API. The CLI stages every discovered plugin's kernel and custom-type callbacks
in a private batch; only after every plugin has registered successfully does the core validate and
publish the complete batch. A discovery, ABI, callback, or batch-validation failure leaves the
core registries unchanged. Kernel names share one global registry with built-ins: duplicate names
are rejected. Exact duplicate custom type descriptors are idempotent; conflicting descriptors are
rejected.

## Kernel ABI generations

The engine keeps the frozen v4 C ABI (`LMFlowKernelVTable`, `lmflow_abi_version() == 4`) unchanged. V5 is an explicit, independent symbol family: `LMFlowKernelV5Table`, `lmflow_kernel_abi_version_v5() == 5`, `lmflow_register_kernel_v5`, and the `_v5` runner/graph lifecycle and reporting functions. V5 callbacks are `create/get_contract/initialize/begin_run/process/end_run/shutdown/destroy`; Initialize is once per instance, BeginRun/EndRun occur once per run, and Shutdown is once at final teardown.

Normal CLI plugin loading accepts the frozen plugin ABI v2 and the backward-compatible v3 extension. `--kernel-abi-v5` requires plugin ABI v3 and rejects older plugins before their registration callback. The built-in Rust FileSource/FileSink kernels always use the v5 lifecycle. A v3 plugin may register both v4 and v5 kernels; the host publishes both families and custom types in one atomic transaction. The C++ helper remains a v4 consumer unless separately migrated.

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

These plugins are compiled against FFmpeg 7.x headers but have no link-time FFmpeg dependency.
At registration time they resolve versioned FFmpeg 7.x shared libraries with `dlopen`/`dlsym`,
validate all required symbols and ABI major versions, and retain the handles for the process
lifetime. `lmflow.has_ffmpeg_kernels()` reports whether either plugin loaded;
`lmflow.ffmpeg_kernel_load_error()` returns diagnostics, including partial-load failures.
`LMFLOW_FFMPEG_LIBRARY_DIR` adds a nonstandard runtime search directory, while
`LMFLOW_DISABLE_FFMPEG_KERNELS=1` skips loading entirely.

If FFmpeg 7.x development files are not found during configuration, CMake warns and disables this
option, producing a base extension without the media plugins.

## Authoring a C++ plugin

Use a shared-library target, not an executable or static archive. Include `lmflow/plugin.hpp`
instead of `lmflow/flow.hpp` in every translation unit that registers kernels or custom types.
This defers static registration until the CLI has validated the plugin ABI.

```cpp
#include <lmflow/plugin.hpp>

class DoubleKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSetBuiltin(0, LMFLOW_TYPE_I64);
    c.OutputSetBuiltin(0, LMFLOW_TYPE_I64);
  }

  lmflow::Status Open(lmflow::Context&) override {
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

```cmake
add_library(lmflow_example MODULE example.cc)
target_compile_features(lmflow_example PRIVATE cxx_std_17)
target_include_directories(lmflow_example PRIVATE /path/to/lmflow/lmflow/include)
# The host exports lmflow_* symbols; do not link a second copy of the engine.
```

For an installed SDK, add its `include/` directory to the plugin target's include path. Do not link
the engine or bundled kernel archive into the plugin: kernel and packet registrations must go
through the host callbacks.

`flow.hpp` hides the per-plugin registration queue and API state from dynamic symbol lookup. This keeps
independent plugins from sharing inline function-local state through ELF symbol interposition. Keep those
internals hidden when applying custom visibility flags; only the two C entry points need default visibility.

### Platform link requirements

The CLI exports the `lmflow_*` C ABI from its executable. Plugins must leave those symbols
unresolved for the host to supply:

| Platform | Plugin suffix | Link requirement |
|---|---|---|
| Linux | `.so`, `.so.*` | Shared module with unresolved `lmflow_*` symbols; do not link `liblmflow.so` or `liblmflow.a`. |
| macOS | `.dylib` | Link with `-Wl,-undefined,dynamic_lookup`; do not link a second LMFlow framework/library. |
| Windows | `.dll` | Link against the `lmflow.exe` import library (`lmflow_cli.lib` beside the CLI when built by CMake). Plugins need the matching MSVC runtime. |

On Linux, a plugin compiled with a different C++ standard library ABI from the host is not safe.
On Windows, do not place another `lmflow*.dll` in the plugin search path. Keep each plugin and its
own dependencies in an explicitly trusted installation directory.

## ABI and failure behavior

- A plugin exports `lmflow_kernel_plugin_abi_version()` and
  `lmflow_kernel_plugin_register(const LMFlowKernelPluginApi*)`.
- Plugin ABI **2** is frozen. It makes registration callbacks synchronous and thread-affine: plugins must submit every kernel/type registration on the registration entry point's calling thread before returning. The host then atomically publishes the staged batch. The CLI validates it before calling registration.
- Plugin ABI **3** preserves the exact v2 prefix and appends `register_kernel_v5` plus a host-owned `core_abi_v5` marker function. Plugins must validate `struct_size`, `abi_version`, and the marker before using appended fields. The marker is supplied by the host; it is not a plugin export.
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
- Plugin ABI and core ABI markers are independent. V2/v4 plugins use `lmflow_abi_version()`; v3/v5 negotiation additionally requires `lmflow_kernel_abi_version_v5() == 5`. Incompatible combinations are rejected before vtable callbacks. Do not append fields to the frozen v2 plugin API or v4 kernel vtable.

## Trust boundary

Loading a plugin executes native code inside the CLI process. A plugin has the same privileges as
the host and can crash it. Only install plugins from trusted sources. Do not use a writable shared
directory or the working directory as a plugin path. ABI checks are compatibility checks, **not**
signature verification. Use OS-level permissions and code-signing policy to protect plugin
locations.

## Tests

Configure with `-DLMFLOW_BUILD_CLI=ON -DLMFLOW_BUILD_TESTS=ON` and run:

```bash
ctest --test-dir build -R 'kernel_plugin_cli|plugin_batch_rollback_recovery|python_plugin_loader' \
  --output-on-failure
```

The CLI integration test builds real shared-library fixtures and covers default discovery,
`LMFLOW_KERNEL_PATH`, working-directory exclusion, canonical-path deduplication, graph execution,
custom C++ packet types, independent plugins loaded together, ABI mismatch, missing entry points, and
duplicate registration. Rust plugin tests also compile a real C ABI-v3 DSO that registers both v4 and v5 kernels, verify mixed atomic publication and duplicate rollback, and prove a failed load remains retained and callable.

The batch rollback/recovery test uses the public batch C ABI with real DSOs. It forces duplicate
kernel validation to fail after a custom type and kernel were staged, verifies whole-batch rollback
when a later plugin fails, and confirms previously committed plugins remain executable across later
failed loads. The Python-loader tests compile the same native loader used by the extension and cover
successful required/optional plugin publication, idempotence, required-plugin failure rollback, and
optional-plugin failure preserving an earlier required plugin. Each Python-loader scenario runs in a
separate process because attempt/loaded state is intentionally process-global.
