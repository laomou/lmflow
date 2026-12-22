# C++ kernels and out-of-tree plugins

## Authoring a C++ plugin (`lmflow/plugin.hpp`)

Include `<lmflow/plugin.hpp>` (instead of `<lmflow/flow.hpp>`) in every
translation unit of an out-of-tree plugin so static kernel and type
registrations are queued and flushed synchronously when the host invokes
`lmflow_kernel_plugin_register`. Place `LMFLOW_DEFINE_KERNEL_PLUGIN()` in
**exactly one** translation unit of the shared library.

```cpp
#include <cstdint>
#include <lmflow/plugin.hpp>

// Cross-toolchain stable custom packet type (declare in a shared header).
struct DetectionBox {
  float x, y, w, h, score;
  int32_t class_id;
};
LMFLOW_DECLARE_TYPE_NAME(DetectionBox, "myproj.DetectionBox")

namespace {

class BoxFilterKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    const size_t box_in = c.InputId("BOX", 0);
    if (box_in != LMFLOW_INVALID_ID) {
      c.InputSet<DetectionBox>(box_in);
    } else {
      c.InputSet<DetectionBox>(0);
    }
    c.OutputSet<DetectionBox>(0);
    c.RequireSidePacket("min_score");
  }

  lmflow::Status Initialize(lmflow::Context& cc) override {
    default_min_ = cc.OptionF64("default_min", 0.5);
    box_in_ = cc.InputId("BOX", 0);
    if (box_in_ == LMFLOW_INVALID_ID) box_in_ = 0;
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    double threshold = default_min_;
    if (cc.HasSidePacket("min_score")) {
      cc.SidePacket("min_score").AsF64(&threshold);
    }
    const auto* box = cc.Input(box_in_).Get<DetectionBox>();
    LMFLOW_RET_CHECK_MSG(cc, box != nullptr, "input must carry DetectionBox");
    if (box->score >= threshold) {
      cc.Forward(box_in_, 0);
    } else {
      cc.SetNextTimestampBound(0, cc.InputTimestamp() + 1);
    }
    return lmflow::Status::Ok();
  }

 private:
  size_t box_in_ = 0;
  double default_min_ = 0.5;
};

}  // namespace

LMFLOW_REGISTER_KERNEL_AS(BoxFilterKernel, "BoxFilter")
LMFLOW_DEFINE_KERNEL_PLUGIN()
```

### Contract patterns supported by `lmflow kernels --contracts`

- **Fixed positional:** `c.InputSetBuiltin(0, LMFLOW_TYPE_BUFFER)`,
  `c.OutputSet<MyStruct>(0)`, `c.InputSetAny(1)`.
- **Tagged ports:** resolve via `size_t id = c.InputId("VIDEO", 0);` (check
  `id != LMFLOW_INVALID_ID`) and pass `id` to `InputSet*` / `OutputSet*`.
- **Optional / variadic ports:** checking `if (c.NumInputs() != 0)` or looping
  `for (size_t i = 0; i < c.NumOutputs(); ++i)` is probed automatically and
  reported as `"status": "dynamic"` with `optional` / `variadic` flags.
- **Custom types:** wrap structs shared across compilers or separate plugins
  with `LMFLOW_DECLARE_TYPE_NAME(T, "namespace.TypeName")` before any
  `Packet` or `Contract` call; otherwise C++ RTTI `typeid(T).name()` differs
  across toolchains.

## C++ `KernelRunner` unit test

Include `<lmflow/flow.hpp>` in test executables linked against `lmflow::lmflow`:

```cpp
#include <cassert>
#include <lmflow/flow.hpp>

void test_box_filter() {
  lmflow::KernelRunner runner("BoxFilter", /*input_ports=*/1, /*output_ports=*/1);
  assert(runner.set_options_json(R"({"default_min": 0.4})").ok());
  assert(runner.set_side_packet("min_score", lmflow::Packet::FromF64(0.5)).ok());
  assert(runner.initialize().ok());
  assert(runner.begin_run().ok());

  DetectionBox keep{0, 0, 10, 10, 0.9f, 1};
  assert(runner.add_input(0, lmflow::Packet::Make<DetectionBox>(keep)).ok());
  assert(runner.process(100).ok());

  auto out = runner.try_next(0);
  assert(out.has_value() && out->Get<DetectionBox>()->class_id == 1);

  assert(runner.end_run(LMFLOW_TERMINATION_NORMAL).ok());
  assert(runner.shutdown().ok());
}
```

## Out-of-tree CMake & platform link rules

Against an installed LMFlow SDK, use `find_package(lmflow REQUIRED)` with
`lmflow_add_plugin()` (or link `lmflow::plugin` directly) so `LMFLOW_KERNEL_PLUGIN=1`,
C++17, PIC, macOS `.dylib` suffix / `-Wl,-undefined,dynamic_lookup`, and Windows
import-library wiring (`lib/lmflow_cli.lib` for CLI SDKs or `lmflow::core` for
shared-core SDKs) are configured automatically without linking a second engine:

```cmake
cmake_minimum_required(VERSION 3.18)
project(lmflow_my_plugin LANGUAGES CXX)

find_package(lmflow REQUIRED)

lmflow_add_plugin(lmflow_my_plugin my_plugin.cc)
```

When the SDK was built with `-DLMFLOW_BUILD_CLI=ON`, `lmflow::cli`
(`LMFLOW_CLI_EXECUTABLE`) is also exported for `CTest` smoke checks. On Linux
and macOS, the same `lmflow_add_plugin()` binary loads in both `lmflow` CLI
(`LMFLOW_KERNEL_PATH`) and Python (`lmflow.load_plugin(path)`).

| Platform | Suffix | Link & dependency rules |
|---|---|---|
| Linux | `.so`, `.so.*` | Unresolved `lmflow_*` symbols; match host C++ stdlib ABI. Keep internal template state hidden when overriding symbol visibility so independent plugins cannot interpose each other's registration queues. |
| macOS | `.dylib` | Pass `-Wl,-undefined,dynamic_lookup`; leave host `lmflow_*` symbols dynamic. |
| Windows | `.dll` | Link against `lmflow_cli.lib` and match MSVC runtime. Place private dependency DLLs beside the plugin; give distinct private DLLs distinct basenames across plugin directories. |

## Cross-plugin zero-copy GPU buffers (`LMFlowGpuBuffer`)

Include `<lmflow/gpu_buffer.hpp>` (zero GPU SDK dependencies) to exchange device
buffers across independent plugins under the canonical custom type name
`"lmflow.gpu.Buffer"` (ABI v1, additive on Core ABI v6 / Plugin ABI v3). Register
with `LMFLOW_REGISTER_GPU_BUFFER_TYPE()`, inspect with `lmflow::gpu::TryGet(pkt)`,
and fall back cleanly via `lmflow::gpu::HostMapGuard` when crossing GPU backends.
See `docs/gpu-buffer-contract.md` for `VK_BUFFER` / `AHARDWAREBUFFER` / `DMABUF` /
`OPENCL_MEM` handles, `export_memory_fd` cross-`VkDevice` sharing, and sync rules.

## Core ABI v6 & Plugin ABI v3 verification checklist

Every plugin shared library must satisfy all of the following before release:

1. **Exact C exports** (default visibility; `LMFLOW_DEFINE_KERNEL_PLUGIN()`
   generates all three):
   - `uint32_t lmflow_kernel_plugin_abi_version(void)` returning `3`
     (`LMFLOW_KERNEL_PLUGIN_ABI_VERSION`).
   - `uint32_t lmflow_kernel_plugin_core_abi_version(void)` returning `6`
     (`LMFLOW_ABI_VERSION`).
   - `LMFlowStatus lmflow_kernel_plugin_register(const LMFlowKernelPluginApi* api)`.
2. **Thread-affine synchronous registration:** submit every kernel and custom
   type via `api->register_kernel` / `api->register_type` on the entry point's
   calling thread before returning; the host validates and publishes the entire
   discovered plugin batch atomically.
3. **Raw C vtable safety:** when authoring a pure-C plugin (`lmflow/plugin.h`),
   set `vt.create = NULL` for stateless kernels (returning `NULL` from a
   non-NULL `create` fails construction in Core ABI v6) and check
   `api->struct_size >= sizeof(LMFlowKernelPluginApi)`,
   `api->abi_version == LMFLOW_KERNEL_PLUGIN_ABI_VERSION`, and
   `api->core_abi_version() == LMFLOW_ABI_VERSION`.
4. **Export & contract smoke checks:**

   ```bash
   # Linux: confirm required plugin exports and no bundled liblmflow linkage
   nm -D --defined-only liblmflow_my_plugin.so | grep lmflow_kernel_plugin_
   ldd liblmflow_my_plugin.so | grep -i lmflow || echo "OK: no direct liblmflow link"

   # Discover and statically probe all contracts through the host CLI
   LMFLOW_KERNEL_PATH=/path/to/plugin_dir lmflow kernels --json --contracts
   LMFLOW_KERNEL_PATH=/path/to/plugin_dir lmflow check-config smoke.yaml --json
   LMFLOW_KERNEL_PATH=/path/to/plugin_dir lmflow run smoke.yaml --json
   ```

5. **Repo CTest plugin suite** (when developing inside the LMFlow checkout):

   ```bash
   cmake -S . -B build -G Ninja -DLMFLOW_BUILD_CLI=ON -DLMFLOW_BUILD_TESTS=ON
   cmake --build build
   ctest --test-dir build -R 'kernel_plugin_cli|plugin_batch_rollback_recovery|python_plugin_loader' --output-on-failure
   ```
