# lmflow

[English](README.md) | **简体中文**

[![crates.io](https://img.shields.io/crates/v/lmflow.svg?logo=rust)](https://crates.io/crates/lmflow)
[![PyPI](https://img.shields.io/pypi/v/pylmflow.svg?logo=pypi&logoColor=white)](https://pypi.org/project/pylmflow/)
[![docs](https://img.shields.io/badge/docs-lmflow-blue)](https://lmflow-ai.github.io/lmflow/)
[![ci](https://github.com/lmflow-ai/lmflow/actions/workflows/ci.yml/badge.svg)](https://github.com/lmflow-ai/lmflow/actions/workflows/ci.yml)
[![macos-ci](https://github.com/lmflow-ai/lmflow/actions/workflows/macos-ci.yml/badge.svg)](https://github.com/lmflow-ai/lmflow/actions/workflows/macos-ci.yml)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

一个**面向实时多模态与 AI 推理的数据流图引擎**：纯 Rust 编写调度核心，对外暴露冻结的 **Core ABI v6（C ABI）** 与版本化 **Plugin ABI v3**。支持在 Python 中分钟级原型验证、动态加载独立 C++/ONNX/FFmpeg 插件，并把**同一份 YAML 图**直接部署到零 Python 的原生 CLI、C++ 或 Rust 宿主运行。

📖 **在线文档**：<https://lmflow-ai.github.io/lmflow/> — [Rust API](https://lmflow-ai.github.io/lmflow/rust/) · [C / C++ 与插件指南](https://lmflow-ai.github.io/lmflow/cpp/) · [Python API](https://lmflow-ai.github.io/lmflow/python/) · [工程深度解析](docs/launch-deep-dive.zh-CN.md)（[EN](docs/launch-deep-dive.md)）· [设计方案（中文）](https://lmflow-ai.github.io/lmflow/design/)

```mermaid
flowchart TB
  H["宿主层：lmflow CLI · Python (pylmflow) · Rust Crate · C / C++ SDK · Android / iOS / HarmonyOS"]
  E["纯 Rust 引擎 (lmflow-core)：严格锁序调度器 · 执行器 · 输入策略 · 零拷贝 Arc Packet · 背压 · --trace / --diag-dot"]
  K1["Rust 算子\n(trait Kernel)"]
  K2["C++ 算子\n(flow.hpp · 26 个内置)"]
  K3["Python 算子\n(@lmflow.kernel)"]
  K4["独立仓库插件\n(ONNX · NCNN · Whisper · Llama · TTS)"]
  H -- "Core ABI v6 (lmflow/flow.h — 0.5.x–0.11.x 冻结)" --> E
  E -- "Plugin ABI v3 (lmflow/plugin.h)" --> K1 & K2 & K3 & K4
```

---

## 旗舰示例：同构 YAML 实时 ONNX 视觉流水线

[`lmflow-ai/lmflow-onnx`](https://github.com/lmflow-ai/lmflow-onnx) 将 ONNX Runtime 封装为独立 **Plugin ABI v3** 插件（`OnnxDetect`、`OnnxDrawBoxes`、`OnnxJsonSink`，支持 `LMFlowGpuBuffer` 零拷贝输入），直接基于预编译 SDK tarball 构建，无需克隆主仓。原型阶段可在 Python 中通过 `lmflow.load_plugin()` 加载并混编 Python 节点，上线时直接用**同一份 YAML** 跑在零 Python 原生 CLI 上，并一键输出 `--trace` 与 `--diag-dot` 瓶颈诊断：

```mermaid
flowchart LR
  SRC["ImageSequenceRead\n(内置插件)"] --> DET["OnnxDetect\n(ONNX Runtime 插件)"]
  DET --> ROUTE{"type: route\nconfidence >= threshold"}
  ROUTE -- "高置信度" --> DRAW["OnnxDrawBoxes"] --> WRITE["ImageSequenceWrite"]
  ROUTE -- "全量审计" --> JSON["OnnxJsonSink\n(on_error: skip 容错)"]
```

**可复现 4 组对比实测（GitHub Actions CI）**（`tiny_vision_detector.onnx`，30 帧 @ 160×160，含 2 帧由 `on_error: skip` 容错跳过的坏帧，调优过程零 YAML 修改）：

| 平台（GitHub Actions CI） | 运行配置 | 稳态 FPS | 单阶段 p50 / p95 (ms) | 峰值 RSS (MiB) | 对比 Python 多线程 |
|---|---|---:|---:|---:|---|
| **Linux x86_64** (`ubuntu-latest`) | `python_seq` | 876.7 | 0.94 / 1.00 | 57.9 | — |
| **Linux x86_64** (`ubuntu-latest`) | `python_threaded` | 709.4 | 1.13 / 5.57 | 60.4 | 1.00× |
| **Linux x86_64** (`ubuntu-latest`) | `lmflow_tuned`（CLI，零 Python） | **2,333.3** | **0.16 / 0.32** | **39.6** | **3.29× FPS · p95 降 17.4× · 内存省 34%** |
| **macOS arm64** (`macos-15`) | `python_seq` | 577.0 | 0.86 / 2.74 | 45.7 | — |
| **macOS arm64** (`macos-15`) | `python_threaded` | 642.9 | 1.80 / 14.74 | 48.4 | 1.00× |
| **macOS arm64** (`macos-15`) | `lmflow_tuned`（CLI，零 Python） | **1,181.4** | **0.21 / 0.48** | **21.2** | **1.84× FPS · p95 降 30.7× · 内存省 56%** |

其他官方独立 **Plugin ABI v3** 生态仓库（预编译包均可通过 `lmflow plugin install` 一键安装并完成 SHA-256 + ABI 校验）：
- **[`lmflow-ai/lmflow-llama`](https://github.com/lmflow-ai/lmflow-llama)** — 本地 LLM / VLM 推理插件（基于 `llama.cpp` GGUF + `mtmd` 的 `LlamaGenerate`，支持 `LMFlowGpuBuffer` 零拷贝 VLM 输入、协作式低 TTFT 逐 token 流式输出、`Graph::reset()` 权重复用、`PromptTemplate`、CPU / Metal / Vulkan 与 Android `arm64-v8a` 静态库）。
- **[`lmflow-ai/lmflow-tts`](https://github.com/lmflow-ai/lmflow-tts)** — 流式神经网络 TTS 插件（封装 `sherpa-onnx` Kokoro / Piper VITS / Matcha 及离线合成回退的 `TtsSynthesize`，支持 `continue_streaming` 协作式 PCM 分块流式合成与 `update_node_options` 实时打断/barge-in）。与 `lmflow-ncnn` + `lmflow-whisper` + `lmflow-llama` 组合构成单 YAML 全双工 **See + Hear + Think + Speak** 语音助手示例（[指南](docs/demos/voice-assistant.md)）。
- **[`lmflow-ai/lmflow-whisper`](https://github.com/lmflow-ai/lmflow-whisper)** — 流式语音 AI 插件（内置 Silero VAD / 能量 VAD 的 `AudioVadGate` + 基于 `whisper.cpp` 的 `WhisperTranscribe`，支持 `type: route` 语音分支、`on_error: skip` 容错与 `--trace` RTF/RSS 基准）。
- **[`lmflow-ai/lmflow-ncnn`](https://github.com/lmflow-ai/lmflow-ncnn)** — 端侧与移动端轻量推理插件（封装 Tencent NCNN 的 `NcnnInfer`，支持 `LMFlowGpuBuffer` 零拷贝输入、`Graph::reset()` 权重常驻复用、同构 YAML Python ↔ 原生 CLI 一致性验证、桌面动态插件、Android `arm64-v8a` 静态库与 30 FPS YOLOv8n CameraX Android APK）。
- **[`lmflow-ai/lmflow-plugin-template`](https://github.com/lmflow-ai/lmflow-plugin-template)** — 5 分钟快速起步的独立 C++17 插件模板仓库。

仓库内 [`plugins/`](plugins/) 目录另提供基于已安装 SDK 构建的领域插件：`lmflow-record`（确定性多端口录制、离线回放与黄金输出 diff）、`lmflow-realtime-sinks`（非阻塞音频播放与画面预览 sink）、`lmflow-rtsp`（支持实时选项热更新与断线重连的 RTSP 拉流）、`lmflow-jsonl` 与 `lmflow-image`。

---

## 适用领域与核心定位

| 适用领域 | LMFlow 提供的核心能力 |
|---|---|
| **端侧与边缘实时视觉** | 摄像头 / RTSP 采集、图像预处理、ONNX / NCNN 检测推理、置信度条件路由（`type: route`）与跨插件 `LMFlowGpuBuffer` 零拷贝，覆盖桌面、Android、iOS 与 HarmonyOS |
| **流式语音与多模态交互** | Silero/能量 VAD 门控、`whisper.cpp` 流式识别、`llama.cpp` 协作式低 TTFT LLM/VLM、`sherpa-onnx` 流式神经网络 TTS 与运行期实时打断（barge-in），单份 YAML 统一编排 |
| **Python 原型 → 原生部署** | 原型期用 `@lmflow.kernel` + NumPy/DLPack 零拷贝与原生 C++ 插件混编，上线时用**同一份 YAML** 直接运行在 **2.6 MB** 原生 CLI 或 C++/Rust 宿主中 |
| **确定性嵌入式流式调度** | 纯 Rust 单进程多线程调度器，内置有界背压、`on_error: skip` 节点容错、零停机热更新选项、`--contracts` / `--trace` / `--diag-dot` 与确定性录制回放 |
| **轻量级跨语言工程集成** | 基于冻结的 Core ABI v6 与 Plugin ABI v3，直接对接标准 Cargo、CMake `find_package(lmflow)`、预编译 SDK、Android Prefab AAR 与 Apple XCFramework |

---

## 实测调度开销、零拷贝与体积

以下微基准可通过 [`lmflow/benchmarks/lmflow_native_throughput`](lmflow/benchmarks/README.md) 在本仓库直接复现（**Linux x86_64，AMD Ryzen Threadripper PRO 5975WX，Release 构建**）：

| 测项（`Input → Rust 调度器 → C++ 算子 → Poller`） | 载荷大小 | 单包延迟 | 吞吐 / 指标 |
|---|---:|---:|---:|
| `c_api/pass_through/i64`（C ABI 往返） | 8 B | **2.55 µs/pkt** | 391,421 pkt/s |
| `c_api/pass_through/buffer_768k`（O(1) `Arc` 零拷贝） | 768 KiB | **2.46 µs/pkt** | 406,416 pkt/s（**约 298 GiB/s 等效带宽**） |
| `c_api/callback_allocation_pool_off`（整帧覆写） | 75.5 MB F16 | 41.45 ms/frame | 1,737 MiB/s |
| `c_api/callback_allocation_pool_256m`（Graph 缓冲池复用） | 75.5 MB F16 | **9.37 ms/frame** | **7,686 MiB/s（4.42× 加速）** |
| Linux x86_64 strip 后原生体积 | — | — | `lmflow` CLI **2.6 MB** · `liblmflow_core.so` **3.7 MB** |

> 转发 **768 KiB** RGB 图像帧与转发 **8 B** 整数耗时几乎完全相同（约 **2.5 µs**）——载荷通过原子引用计数跨 Rust/C++ ABI 传递，全程零拷贝。

---

## 3 分钟快速上手

### 1. CLI 自省与性能闭环（零源码查契约 + 一键剖析）

一行命令安装预编译 CLI 与 C/C++ SDK（自动校验 [GitHub Releases](https://github.com/lmflow-ai/lmflow/releases) 的 `SHA256SUMS.txt`；Homebrew、Android/Maven Central 与 Apple SwiftPM 见 [docs/installation.md](docs/installation.md)）：

```bash
# Homebrew（macOS arm64 及 Linux x86_64 / aarch64）
brew install lmflow-ai/tap/lmflow
# 或 SHA-256 校验一键安装脚本（Linux / macOS）：
curl -fsSL https://lmflow-ai.github.io/lmflow/install.sh | sh
# Windows (x64 PowerShell): irm https://lmflow-ai.github.io/lmflow/install.ps1 | iex
```

```bash
# 1. 一键安装预编译官方插件（强制 SHA-256 与 Plugin ABI v3 校验）
lmflow plugin search
lmflow plugin install lmflow-onnx

# 2. 静态探测所有已加载插件的端口契约（无需阅读 C++ 源码）
lmflow kernels --json --contracts

# 3. 离线校验 YAML、端口契约与任务参数（不启动工作线程）
lmflow check-config graph.yaml --json -- input=numbers.txt output=doubled.txt factor=2

# 4. 原生运行并启动实时 Web 监视器 (--ui，或显式 --ui-control 开启实时调参/路由热切换) + Perfetto 火焰图 (--trace) + 热力图 (--diag-dot)
lmflow run graph.yaml --ui 127.0.0.1:8080 --json --trace trace.json --diag-dot diag.dot -- \
  input=numbers.txt output=doubled.txt factor=2
```

### 2. Python（`pylmflow`）

```bash
pip install pylmflow                # 预编译 wheel（Linux x86_64/aarch64、macOS arm64、Windows x64）
```

```python
import lmflow

# 可在 Python 中直接加载任意独立仓库的 C++ Plugin ABI v3 插件：
# lmflow.load_plugin("build/liblmflow_onnx_plugin.so")

@lmflow.kernel("Double")
class Double(lmflow.Kernel):
    def process(self, cc):
        cc.emit(0, cc.input(0).as_int() * 2)

g = lmflow.Graph.from_yaml("""
nodes:
  - { name: d, kernel: Double, input_ports: [in], output_ports: [out] }
input_ports: [in]
output_ports: [out]
""")
out = g.add_poller("out")
g.start()
g.input("in").send(21, ts=0)
print(out.next(timeout=5.0).as_int())   # 42
g.close_all_inputs(); g.wait_done(timeout=5.0)
```

<details>
<summary>Python 进阶：可选 FFmpeg 7.x 插件、asyncio 事件流、KernelRunner 单测与源码构建</summary>

- **FFmpeg 音视频插件（Linux/macOS wheel）**：预编译 wheel 以可选插件形式包含全部 11 个 FFmpeg 音视频算子（`AudioCapture`、`AudioFileRead`、`AudioFileWrite`、`AudioDecode`、`AudioEncode`、`VideoCapture`、`VideoFileRead`、`VideoFileWrite`、`VideoDecode`、`VideoEncode`、`MediaMux`），导入时从宿主系统加载兼容的 **FFmpeg 7.x** 动态库（wheel 本身不捆绑 FFmpeg 二进制）。缺失 FFmpeg 时导入仍成功，可用 `lmflow.has_ffmpeg_kernels()` / `lmflow.ffmpeg_kernel_load_error()` 诊断，或设置 `LMFLOW_FFMPEG_LIBRARY_DIR` / `LMFLOW_DISABLE_FFMPEG_KERNELS=1`。图示例见 [`lmflow/examples/ffmpeg/`](lmflow/examples/ffmpeg/README.md)。
- **Asyncio 强类型事件流**（见 [`lmflow/examples/python/async_pipeline`](lmflow/examples/python/async_pipeline)）：
  ```python
  async for event in graph.events("out"):
      if isinstance(event, lmflow.PacketEvent):
          handle(event.packet)
      elif isinstance(event, lmflow.TimestampBoundEvent):
          advance_watermark(event.timestamp)
      else:  # DoneEvent
          break
  ```
- **单算子隔离单元测试**（Rust / C++ / Python 均提供 `KernelRunner`，不解析 YAML 也不启动执行器）：
  ```python
  runner = lmflow.KernelRunner("Double", input_ports=1, output_ports=1)
  runner.initialize(); runner.begin_run()
  runner.add_input(0, 21, ts=7); runner.process(7)
  assert runner.try_next(0).as_int() == 42
  runner.end_run(); runner.shutdown()
  ```
- **DLPack 零拷贝互通与实时控制面**：`Packet` / `from_dlpack()` / `from_dlpack_gpu()` 实现 DLPack v0.8 & v1.0（`__dlpack__` / `__dlpack_device__`），零额外构建依赖与 PyTorch、JAX、CuPy 零拷贝交换张量；`Graph.update_node_options()` / `node_options_json()` 支持不断流热更新节点参数与 `route` 路由规则。
- **类型存根与事件循环宿主**：完整类型声明见 `lmflow/python/lmflow/__init__.pyi`；`DelegatingExecutor` 宿主可用 `Graph.pump_steps(max_steps)` 做有界调度推进。
- **从源码构建 wheel**（PyPI 仅发布预编译 wheel）：
  ```bash
  git clone --recursive https://github.com/lmflow-ai/lmflow
  pip install ./lmflow          # scikit-build-core 驱动根 CMake → cargo + pybind11
  ```

</details>

### 3. Rust（纯引擎 Crate，零 C++ 工具链）

```bash
cargo add lmflow
```

```rust
use lmflow::{register_kernel, Graph, Kernel, KernelCtx, Packet};

#[derive(Default)]
struct Double;
impl Kernel for Double {
    fn process(&mut self, cc: &mut KernelCtx) -> lmflow::Result<()> {
        let v = cc.input(0).and_then(|p| p.as_i64()).unwrap_or(0);
        cc.emit(0, Packet::from_i64(v * 2))
    }
}

register_kernel::<Double>("Double")?;          // 建图前注册
let g = Graph::from_yaml(yaml)?;
```

在仓库内本地构建和测试：

```bash
cd lmflow/core && cargo test                   # 纯 Rust 引擎、ABI 布局与算子测试
cd ../.. && cmake -B build && cmake --build build && ctest --test-dir build
```

### 4. C++ 算子与独立仓库插件（预编译 SDK + CMake）

直接消费已发布的 `lmflow-v0.10.0-<platform>.tar.gz` 归档：

```cmake
find_package(lmflow REQUIRED)
lmflow_add_plugin(my_plugin SOURCES my_kernel.cc)        # 构建 Plugin ABI v3 运行时插件
# target_link_libraries(my_app PRIVATE lmflow::kernels)  # 或静态嵌入官方基础/图像算子
```

```cpp
#include "lmflow/plugin.hpp"

class PassThroughKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) { c.InputSetAny(0); c.OutputSetAny(0); }
  lmflow::Status Process(lmflow::Context& cc) override {
    cc.Forward(0, 0);                      // O(1) 零拷贝直通
    return lmflow::Status::Ok();
  }
};
```

---

## 核心概念

| 概念 | 说明 |
|---|---|
| `Graph` | 通过 YAML 声明的计算图，负责建图校验、启动、输入关闭、复位复用与终止 |
| `Node` | 图中的节点，持有一个算子实例（另支持 `type: route` / `type: block` 控制流节点） |
| `Kernel` | 业务逻辑实现，包含 `Initialize / BeginRun / Process / EndRun / Shutdown` 与 `GetContract` |
| `Edge / Port` | 具名端口连接，承载有界时间戳包队列，支持 `sync` / `immediate` / `fixed_size` / `sync_set` / `batch` 输入策略与 `back_edges` 反馈回路 |
| `Packet` | 不可变 `Arc` 共享载荷 + 微秒时间戳；支持 O(1) 零拷贝转发与写时复制（CoW） |
| `Contract` | 建图期跨边静态校验端口类型契约，并可通过 `lmflow kernels --contracts` 机器可读探测 |
| `Poller / Observer` | 拉取或推送消费图输出；有界 Poller 支持 `block` / `drop` / `latest` 策略 |

具名具体类型的跨边契约在建图阶段即静态拒绝（如 `I64 → F64` 在线程启动前报错）；`any` 端口保留运行时校验，算子输出包亦受其输出契约约束。

---

## 命令行接口

独立的 `lmflow` 可执行文件（位于 `lmflow/cli`）提供离线校验、原生执行、性能剖析与插件自省能力：

```bash
lmflow plugin search|install|list|verify|remove ...
lmflow check-config graph.yaml [--json|--dot] [-- <key=value>...]
lmflow run graph.yaml [--ui [addr]] [--ui-control [addr]] [--json] [--trace <file.json>] [--diag-dot <file.dot>] [-- <key=value>...]
lmflow kernels [--json] [--contracts]
lmflow --help | --version
```

- **`check-config`**：解析 YAML、展开 `include` 与 `subgraphs`、替换 `${key}` 任务参数，并校验拓扑、端口、队列策略与执行器引用，不启动工作线程。
- **`run`**：运行自包含图至结束，`--json` 模式仅向 stdout 输出 JSON（引擎/算子日志统一写 stderr）；可选启动默认只读的实时 Web 监视器（`--ui`）或显式回环实时调参/路由热切换控制面板（`--ui-control`，见 [`docs/runtime-control-plane.md`](docs/runtime-control-plane.md)），以及 Perfetto / Chrome Trace 时间线（`--trace`）与耗时/背压热力图（`--diag-dot`）。
- **`kernels --json --contracts`**：在只读探测模式下调用每个已加载算子的 `GetContract`，输出确定性 JSON（实现语言、端口名/tag、载荷类型与 `required_side_packets`）。
- **任务参数（`-- key=value`）**：整值占位符保留标量类型（`factor=2` → 整数），嵌入占位符按原始文本拼接（`output-${name}.txt`）；缺失、重复、非法或未使用的参数一律明确报错。
- **内置算子**：`lmflow` 内置 Rust `FileSource` / `FileSink`；全部 26 个官方基础/图像 C++ 算子（含 `ImageSequenceRead`、`ImageSequenceWrite`、`ImageToAscii`）从可执行文件旁的 `kernels/` 或 `LMFLOW_KERNEL_PATH` 加载。完整示例见 [`lmflow/examples/cli`](lmflow/examples/cli)，编辑器 Schema 见 [`docs/lmflow-config.schema.json`](docs/lmflow-config.schema.json)。

---

## 原生 SDK、CMake 开关与移动端

每个 tag 的 [GitHub Release](https://github.com/lmflow-ai/lmflow/releases) 发布各平台预编译归档（`linux-x86_64`、`linux-aarch64`、`macos-arm64`、`windows-x86_64`、`ios-arm64`、`android-arm64`，以及桌面版 `-ffmpeg` 变体、Android Prefab AAR 与 Apple `CLmFlow.xcframework`）：

```text
lmflow-v0.10.0-linux-x86_64/
├── bin/lmflow          可执行 CLI（桌面归档）
├── bin/kernels/        liblmflow_cpp_plugin + 可选 FFmpeg 音视频插件
├── FFMPEG-ABI.txt      原生 FFmpeg 运行时 ABI 主版本清单（FFmpeg 变体）
├── include/lmflow/     flow.h · flow.hpp · plugin.h · plugin.hpp · mat.hpp · gpu_buffer.h · gpu_buffer.hpp · flow_platform_log.hpp
└── lib/                liblmflow_core.{a,so} · liblmflow_kernels.a · liblmflow.so · cmake/lmflow/
```

<details>
<summary>本地 CMake 构建开关、FFmpeg 运行时 ABI 说明、导出目标与移动端示例</summary>

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -DLMFLOW_BUILD_SHARED_LIBS=ON \
  -DLMFLOW_BUILD_CLI=ON
cmake --build build
ctest --test-dir build
cmake --install build --prefix /opt/lmflow
```

- `LMFLOW_BUILD_SHARED_LIBS=ON`（默认）：安装 `liblmflow_core.so` 与纯 core 的 `liblmflow.so`；设为 `OFF` 生成静态 `liblmflow_core.a` + `liblmflow_kernels.a`。
- `LMFLOW_BUILD_CLI=ON`：构建 `bin/lmflow` 与 `bin/kernels/liblmflow_cpp_plugin`。
- `LMFLOW_BUILD_PYTHON=ON`：构建 Python 扩展（要求 `LMFLOW_BUILD_SHARED_LIBS=ON`）。
- `LMFLOW_BUILD_FFMPEG_PLUGINS=ON`（默认 `OFF`）：构建全部 11 个音视频运行时插件（CLI 构建需 FFmpeg 5.1+ 开发库，运行需与 `FFMPEG-ABI.txt` 主版本一致；Python 面向 FFmpeg 7.x 头文件编译并在运行时加载宿主 FFmpeg 7.x）。
- 导出 CMake 目标：`lmflow::kernels`（core + 静态官方算子）、`lmflow::lmflow`（仅 core）、`lmflow::core` / `lmflow::core_static`、`lmflow::plugin` + `lmflow_add_plugin()`（独立仓库 Plugin ABI v3 辅助函数）、`lmflow::cli` 及可选 `lmflow::opencv`。
- 一等公民移动端 SDK 包：**Android Prefab AAR + Kotlin SDK**（[`lmflow/android`](lmflow/android)，1 行 Gradle 依赖、STL 无关 `lmflow-android::lmflow` Prefab 目标、Android 15+ 16 KB 页对齐）与 **Apple `CLmFlow.xcframework` + SwiftPM**（[`lmflow-ai/lmflow-apple`](https://github.com/lmflow-ai/lmflow-apple) / [`lmflow/apple`](lmflow/apple)，含 `ios-arm64` / `ios-arm64-simulator` / `macos-arm64` 切片与 `import LmFlow` 封装）。
- 移动端实时相机与静态链接示例（`lmflow::InstallPlatformLogSink()`）：[`lmflow/examples/android/camerax_vision`](lmflow/examples/android/camerax_vision)（Android CameraX 零拷贝实时视觉示例）、[`lmflow/examples/ios/avfoundation_vision`](lmflow/examples/ios/avfoundation_vision)（iOS AVFoundation + CoreVideo 零拷贝 + SwiftUI 实时热调参视觉示例）、[`lmflow/examples/harmonyos/camerax_vision`](lmflow/examples/harmonyos/camerax_vision)（HarmonyOS CameraKit 零拷贝实时视觉示例，NAPI + 原生 SDK）、[`lmflow/examples/android/hello_world`](lmflow/examples/android/hello_world)（极简 JNI）、[`lmflow/examples/ios/hello_world`](lmflow/examples/ios/hello_world)（极简 Swift）、[`lmflow/examples/harmonyos/hello_world`](lmflow/examples/harmonyos/hello_world)（极简 NAPI）。

</details>

---

## 仓库结构与性能基准

<details>
<summary>仓库目录结构</summary>

```text
lmflow/
├── lmflow/                    全部第一方源码
│   ├── core/                  纯 Rust 引擎 crate（`lmflow`，Core ABI v6）
│   ├── cli/                   独立 CLI crate（`lmflow-cli`，--contracts / --trace / --diag-dot）
│   ├── include/lmflow/        公开头文件 — flow.h · flow.hpp · plugin.h · plugin.hpp · mat.hpp · gpu_buffer.{h,hpp} · flow_platform_log.hpp
│   ├── adapters/              可选后端适配器 — opencv/ · opencl/ · vulkan/
│   ├── android/               Android Prefab AAR + Kotlin SDK（16 KB 页对齐、stl: none）
│   ├── apple/                 Apple CLmFlow.xcframework + SwiftPM 包（`import LmFlow`）
│   ├── cpp/                   26 个官方 C++ 算子 · ABI 断言 · 测试
│   ├── python/                pybind11 绑定 + `lmflow` 包 + DLPack + .pyi 类型存根
│   ├── benchmarks/            原生 C ABI、Python/NumPy 与可重复采样基准框架
│   └── examples/              cli/ · cpp/ · rust/ · python/ · ffmpeg/ · rtsp/ · voice_assistant/ · android/ · ios/ · harmonyos/
├── plugins/                   仓库内 SDK 插件 — lmflow-record · lmflow-realtime-sinks · lmflow-rtsp · lmflow-jsonl · lmflow-image
├── .agents/skills/            内置 Agent Skill：`lmflow`（编排与剖析）与 `lmflow-dev`（算子/插件开发）
├── cmake/                     engine.cmake · install-sdk.cmake · lmflowConfig.cmake.in
├── docs/                      design.md · installation.md · runtime-control-plane.md · gpu-buffer-contract.md · benchmarks/ · demos/ · web/
├── ROADMAP.md                 阶段路线图与明确非目标
├── CHANGELOG.md               crate / wheel / 原生 SDK 统一发布说明
├── CMakeLists.txt             统一顶层原生与 Python 构建定义
└── pyproject.toml             Python wheel（scikit-build-core → 根 CMake）
```

</details>

复现 Rust、原生 C ABI 与 Python/NumPy 基准（详见 [`lmflow/benchmarks/README.md`](lmflow/benchmarks/README.md)）：

```bash
cd lmflow/core
cargo bench --bench dispatch    # 调度器/执行器派发成本
cargo bench --bench throughput  # Rust Input → Graph → Poller 端到端
cargo bench --bench packet      # Packet clone 与写时复制
```

---

## 文档与 Agent Skills

- **文档门户**：<https://lmflow-ai.github.io/lmflow/> — [安装指南](https://lmflow-ai.github.io/lmflow/install/) · [Rust API](https://lmflow-ai.github.io/lmflow/rust/)（[docs.rs](https://docs.rs/lmflow)）· [C / C++ 指南](https://lmflow-ai.github.io/lmflow/cpp/) · [插件指南](https://lmflow-ai.github.io/lmflow/plugins/) · [Python API](https://lmflow-ai.github.io/lmflow/python/) · [实时控制面](https://lmflow-ai.github.io/lmflow/control-plane/) · [GPU 零拷贝](https://lmflow-ai.github.io/lmflow/gpu/) · [语音助手](https://lmflow-ai.github.io/lmflow/voice-assistant/) · [硬件认证报告](https://lmflow-ai.github.io/lmflow/qualification/) · [工程深度解析](https://lmflow-ai.github.io/lmflow/deep-dive/) · [设计方案（中文）](https://lmflow-ai.github.io/lmflow/design/)
- **核心文档**：[`docs/installation.md`](docs/installation.md) · [`docs/launch-deep-dive.zh-CN.md`](docs/launch-deep-dive.zh-CN.md)（[EN](docs/launch-deep-dive.md)）· [`docs/runtime-control-plane.md`](docs/runtime-control-plane.md) · [`docs/gpu-buffer-contract.md`](docs/gpu-buffer-contract.md) · [`docs/benchmarks/gpu-zero-copy.md`](docs/benchmarks/gpu-zero-copy.md) · [`docs/demos/voice-assistant.md`](docs/demos/voice-assistant.md) · [`docs/kernel-plugins.md`](docs/kernel-plugins.md) · [`docs/conditional-routing.md`](docs/conditional-routing.md) · [`docs/qualification-report.md`](docs/qualification-report.md) · [`docs/production-readiness.md`](docs/production-readiness.md) · [`docs/support-tiers.md`](docs/support-tiers.md) · [`ROADMAP.md`](ROADMAP.md) · [`CHANGELOG.md`](CHANGELOG.md)
- **内置 Agent Skills**：[`lmflow`](.agents/skills/lmflow/SKILL.md)（YAML 编排、契约探测与 `--trace`/`--diag-dot` 瓶颈剖析）与 [`lmflow-dev`](.agents/skills/lmflow-dev/SKILL.md)（Rust/C++/Python 算子与 Plugin ABI v3 开发）。

本地预览文档站（每次推 `main` 由 `.github/workflows/docs.yml` 自动部署）：

```bash
pip install pdoc                                    # 顺带带来 markdown2 + pygments
cargo doc --no-deps --manifest-path lmflow/core/Cargo.toml
python docs/web/build.py site
cp -R lmflow/core/target/doc/. site/rust/ && rm -f site/rust/.lock
python -m pdoc lmflow -o site/python                # 需先 `pip install .`
python -m http.server -d site 8000
```

## 参与贡献

欢迎贡献 —— 尤其是基于 **Plugin ABI v3 的独立算子插件**（可从 [`lmflow-ai/lmflow-plugin-template`](https://github.com/lmflow-ai/lmflow-plugin-template) 5 分钟起步）以及 **Tier 2 平台/后端能力**（Windows FFmpeg 打包、OpenCL 算子、Android/iOS/HarmonyOS 真机示例）。

- 浏览可认领的新手与社区任务：[`good first issue`](https://github.com/lmflow-ai/lmflow/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) · [`help wanted`](https://github.com/lmflow-ai/lmflow/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22)
- 本地构建/测试命令与 ABI 护栏见 [`CONTRIBUTING.md`](CONTRIBUTING.md)，Tier 1 / Tier 2 支持边界见 [`docs/support-tiers.md`](docs/support-tiers.md)。
