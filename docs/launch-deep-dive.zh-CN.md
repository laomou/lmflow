# 为什么我们用 Rust + 稳定 C ABI 重写了一个不依赖 Bazel 的多模态数据流引擎

做实时音视频与端侧 AI 推理流水线时，工程上一直存在一条尴尬的断层：

- **停留在纯 Python**：一下午就能拼出原型，但只要视频解码、图像预处理、ONNX/TensorRT 推理与结果渲染同时跑起来，GIL 竞争、长尾延迟抖动和重复内存拷贝就会迅速暴露。
- **转向 MediaPipe**：图执行模型非常成熟，但团队立刻要背上 Bazel、Protobuf Schema 和庞大的 C++ Monorepo 构建栈，想嵌进 Rust 服务、常规 CMake 工程或轻量化边缘设备都很痛苦。
- **使用 GStreamer**：媒体传输和编解码生态无敌，但遇到强类型 AI 端口契约、Python/Rust/C++ 混编算子、以及声明式延迟/背压诊断时，体验总像外挂拼装。

**LMFlow** 就是针对这条断层做出的工程选择：一个**纯 Rust 编写的单进程多线程数据流计算引擎**，对外暴露冻结的 **Core ABI v6（C ABI）** 与版本化 **Plugin ABI v3**，**零 Bazel、零 Protobuf**。

它的核心工作流很直接：**在 Python 里用分钟级迭代拼出多模态流水线原型，上线时把同一份 YAML 原封不动交给零 Python 的原生 `lmflow` CLI、C++ 或 Rust 宿主运行。**

---

## 1. 架构取舍：纯 Rust 调度核 + 任意语言算子

LMFlow 将计算抽象为 YAML 声明的有向数据流图：节点承载 **Kernel（算子）**，边承载带有微秒时间戳的不可变引用计数 **Packet（数据包）**。

```text
  宿主（CLI / Python / Rust / C++ / 移动端）
        │  Core ABI v6（lmflow/flow.h — 0.5.x 仅增量扩展）
        ▼
  纯 Rust 调度引擎（lmflow-core）
  · 严格锁序调度器 · ThreadPool / Delegating 执行器
  · Sync / Immediate / FixedSize / SyncSet / Batch 输入策略
  · 有界背压 · Graph 级缓冲池 · Watchdog · Trace & DOT 诊断
        │  Plugin ABI v3（lmflow/plugin.h — 运行时动态加载）
        ▼
  算子（Rust trait · C++ flow.hpp · Python @lmflow.kernel · 独立仓库插件 .so/.dylib/.dll）
```

三个核心设计决定了它在生产环境里的形态：

### A. 统一函数指针 Vtable，算子彼此语言无关
Rust `trait Kernel`、C++ `lmflow::Kernel`、Python `@lmflow.kernel` 以及动态加载的独立插件，都通过同一套生命周期回调（`Initialize` / `BeginRun` / `Process` / `EndRun` / `Shutdown` / `GetContract`）注册到引擎。同一个图里可以无缝混用 C++ FFmpeg 解码器、C++ ONNX Runtime 推理算子和 Python 后处理原型——等原型稳定后，把 Python 节点替换成 C++ 插件，图拓扑完全不变。

### B. 轻核心 + 重领域运行时外置
重型推理框架和媒体依赖绝不塞进核心仓库：
- 发布到 crates.io 的 `lmflow` crate **纯 Rust 构建，零 C++ 工具链依赖**。
- 在 Linux x86_64（Release、strip 后）下，`liblmflow_core.so` 仅 **3.7 MB**，独立 `lmflow` CLI 可执行文件仅 **2.6 MB**。
- 基础/图像 C++ 算子与可选 FFmpeg 媒体算子均以运行时插件交付；ONNX Runtime 等重依赖放在独立生态仓库（如 [`lmflow-ai/lmflow-onnx`](https://github.com/lmflow-ai/lmflow-onnx)），直接消费预编译 Release SDK 与 CMake 的 `find_package(lmflow REQUIRED)` / `lmflow_add_plugin()`。

### C. 拒绝静默降级：建图期契约检查 + 明确报错
在流式系统中，静默忽略配置是最难排查的故障。LMFlow 在建图阶段就会跨边校验端口类型契约（`I64 → F64` 在启动任何工作线程前直接拒绝），任何未实现字段都会显式返回 `LMFLOW_ERR_UNSUPPORTED`，算子输出包也会在运行时接受契约校验。

---

## 2. 从第一性原理加固并发与 FFI 边界

把多线程 Rust 调度器放在 C++ 和 Python 回调下方，任何细微的锁序失误或生命周期错配都会立刻演变成死锁或段错误。LMFlow 在 CI 中将 **ThreadSanitizer** 作为必过门禁，并辅以 **AddressSanitizer** 和 **Miri** 持续验证结构性不变量：

1. **绝不持锁调用用户回调**：调度器状态迁移、水位检查和队列入队遵循明确记录的全局锁序，所有内部锁都会在进入 `Initialize` / `Process` / `EndRun` / `Shutdown` 以及自定义 Packet 析构器前彻底释放，从根源阻断回调重入死锁。
2. **Panic 安全防火墙**：每个 `extern "C"` 入口都由 `catch_unwind` 兜底，将 panic 转换为 `LMFLOW_ERR_PANIC` 并写入线程局部/图局部诊断信息，绝不跨 C 或 Python 栈帧 unwind。
3. **入口快速失败与生命周期确定性**：非法时间戳和未注册/保留类型 ID 在进入水位等待与 ingress guard 之前即快速拒绝；Python 回调在多次嵌入式重启场景下严格管理解释器生命周期。
4. **基于 `Arc` 的 O(1) 零拷贝转发 + Graph 缓冲池**：`Packet` 内部使用引用计数共享只读载荷，`cc.forward(in_port, out_port)` 只做原子引用计数递增；需要频繁分配大尺寸图像帧的算子可通过 `lmflow_packet_new_buffer_uninit` 复用 Graph 级缓冲池。

---

## 3. 实测数据：调度开销、零拷贝与大帧缓冲池

所有微基准均可在本仓库通过 [`lmflow/benchmarks/lmflow_native_throughput`](../lmflow/benchmarks/README.md) 直接复现。以下数据实测于 **Linux x86_64（AMD Ryzen Threadripper PRO 5975WX，Release 构建，10,000 次迭代）**：

```bash
cmake -S . -B build-bench -DCMAKE_BUILD_TYPE=Release \
  -DLMFLOW_BUILD_TESTS=OFF -DLMFLOW_BUILD_BENCHMARKS=ON
cmake --build build-bench --target lmflow_native_throughput --parallel
./build-bench/lmflow/benchmarks/lmflow_native_throughput 10000 --json
```

| 基准项（`Input → Rust 调度器 → C++ 算子 → Poller`） | 载荷大小 | 单包延迟 | 吞吐 | 等效转发带宽 |
|---|---:|---:|---:|---:|
| `c_api/pass_through/i64` | 8 B | **2.55 µs** | 391,421 pkt/s | 3.0 MiB/s |
| `c_api/pass_through/buffer_768k` | 768 KiB | **2.46 µs** | 406,416 pkt/s | **304,812 MiB/s（约 298 GiB/s）** |
| `c_api/callback_allocation_pool_off`（整帧覆写） | 75.5 MB F16 | 41.45 ms | 24.1 frame/s | 1,737 MiB/s |
| `c_api/callback_allocation_pool_256m`（开启缓冲池） | 75.5 MB F16 | **9.37 ms** | **106.7 frame/s** | **7,686 MiB/s（4.42×）** |

两个直接结论：
- **真正的跨语言 O(1) 零拷贝**：转发一张 768 KiB RGB 图像与转发一个 8 字节整数延迟完全一致（约 **2.5 µs**），证明载荷字节不会在 Rust/C++ 边界发生拷贝。
- **大帧分配提速 4.42×**：在每帧完整写入 75.5 MB（3072×4096×3 F16）数据的场景下，开启 256 MiB Graph 缓冲池消除了系统页错误与清零抖动，单帧耗时从 **41.45 ms** 降至 **9.37 ms**。

---

## 4. 同构 YAML 部署：从 Python 原型到零 Python ONNX 视觉管线

为了验证完整的端到端体验，我们构建了独立插件仓库 [`lmflow-ai/lmflow-onnx`](https://github.com/lmflow-ai/lmflow-onnx)（包含 `OnnxDetect`、`OnnxDrawBoxes`、`OnnxJsonSink`），运行一条带 **`type: route` 置信度条件路由**的实时视觉推理流水线：

```text
ImageSequenceRead ──► OnnxDetect ──► route（confidence >= threshold）
                                        ├──► OnnxDrawBoxes ──► ImageSequenceWrite
                                        └──► OnnxJsonSink（检测元数据记录）
```

原型阶段可在 Python 中直接加载同一个原生插件并用 `@lmflow.kernel` 迭代自定义节点：

```python
import lmflow

lmflow.load_plugin("build/liblmflow_onnx_plugin.so")   # 注册 OnnxDetect / OnnxDrawBoxes / OnnxJsonSink
```

部署到边缘端或无 Python 服务器时，**`pipeline.yaml` 一行不用改**，直接通过 CLI 和 `--` 任务参数调优运行：

```bash
LMFLOW_KERNEL_PATH=./build \
  lmflow run graphs/pipeline.yaml --json --trace trace.json --diag-dot diag.dot -- \
    frames_dir=./frames model=./model.onnx threads=2 max_in_flight=2 queue_size=16
```

### 可复现 4 组对比实测（`lmflow-ai/lmflow-onnx` GitHub Actions CI）

同一份 `tiny_vision_detector.onnx` 负载（30 帧 @ 160×160，含 2 帧由 `on_error: skip` 自动容错跳过的损坏输入）：

| 平台 | 运行配置 | 稳态 FPS | 单阶段 p50 / p95 (ms) | 峰值 RSS (MiB) | 对比 Python 多线程 |
|---|---|---:|---:|---:|---:|
| **Linux x86_64** (`ubuntu-latest`) | `python_seq` | 876.7 | 0.94 / 1.00 | 57.9 | — |
| **Linux x86_64** (`ubuntu-latest`) | `python_threaded` | 709.4 | 1.13 / 5.57 | 60.4 | 1.00× |
| **Linux x86_64** (`ubuntu-latest`) | `lmflow_tuned`（CLI，零 Python） | **2,333.3** | **0.16 / 0.32** | **39.6** | **3.29× FPS · p95 降低 17.4× · 内存省 34%** |
| **macOS arm64** (`macos-15`) | `python_seq` | 577.0 | 0.86 / 2.74 | 45.7 | — |
| **macOS arm64** (`macos-15`) | `python_threaded` | 642.9 | 1.80 / 14.74 | 48.4 | 1.00× |
| **macOS arm64** (`macos-15`) | `lmflow_tuned`（CLI，零 Python） | **1,181.4** | **0.21 / 0.48** | **21.2** | **1.84× FPS · p95 降低 30.7× · 内存省 56%** |

可以看到，纯 Python 引入多线程后（`python_threaded`），受 GIL 竞争影响在 Linux 上吞吐反而跌破单线程（709 vs 877 FPS），p95 延迟飙升到 5.57 ms（macOS 上高达 14.74 ms）；切换到零 Python 的 LMFlow CLI 后，**p95 稳定在 0.32–0.48 ms**，内存降低 34–56%，且所有线程/并发/队列调优都无需修改 YAML 文件。

---

## 5. 面向开发者与 AI Agent 的原生可观测闭环

传统图引擎调优往往要翻 C++ 源码查端口名、手动埋点计时。从 `v0.5.1` 起，LMFlow 提供完整的 CLI 自省与性能分析闭环：

1. **零源码静态探测算子契约**：
   ```bash
   LMFLOW_KERNEL_PATH=./build lmflow kernels --json --contracts
   ```
   在只读探测模式下调用每个已加载插件的 `GetContract` 回调（Core ABI v6 零破坏），直接输出所有端口名、tag、载荷类型与 `required_side_packets`。
2. **离线校验拓扑与参数替换**：`lmflow check-config pipeline.yaml --json -- threads=2`。
3. **一次运行同时产出火焰图与热力拓扑图**：`lmflow run pipeline.yaml --json --trace trace.json --diag-dot diag.dot`——`trace.json` 可直接在 Perfetto / `chrome://tracing` 打开，`diag.dot` 标注每个节点的平均/最大处理耗时、错误数以及每条边的背压阻塞次数与累计阻塞时长。
4. **原生双 Agent Skill**：仓库内置 [`lmflow`](../.agents/skills/lmflow/SKILL.md)（编排、校验、调优图配置）与 [`lmflow-dev`](../.agents/skills/lmflow-dev/SKILL.md)（用 Rust/C++/Python 编写与单测算子/插件）。

---

## 6. 明确的非目标 & 5 分钟写出你的第一个插件

LMFlow 刻意保持克制：
- **不做分布式集群编排**——专注单进程嵌入式数据流；跨机调度请结合 Ray/Dask/Kafka。
- **不把重型 ML 框架塞进主仓**——`0.5.x` 冻结 Core ABI v6 与 Plugin ABI v3（仅增量演进），让外部插件直接依赖预编译 SDK tarball。
- **透明的 Tier 1 / Tier 2 支持分层**——Linux x86_64/aarch64 与 macOS arm64 为 Tier 1；Windows MSVC、OpenCL 与 Android/iOS/HarmonyOS 保持 CI 绿灯并通过社区 `help wanted` 持续深化（见 [`docs/support-tiers.md`](support-tiers.md)）。

想把自己的推理后端、传感器驱动或音视频滤镜接入 LMFlow？无需克隆主仓库，直接从模板仓库 5 分钟起步：

- **5 分钟插件模板**：[`lmflow-ai/lmflow-plugin-template`](https://github.com/lmflow-ai/lmflow-plugin-template)
- **旗舰 ONNX 实时视觉流水线与基准**：[`lmflow-ai/lmflow-onnx`](https://github.com/lmflow-ai/lmflow-onnx)
- **在线文档站**：<https://lmflow-ai.github.io/lmflow/>
- **路线图与社区任务池**：[`ROADMAP.md`](../ROADMAP.md) · [Good First Issues](https://github.com/lmflow-ai/lmflow/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
