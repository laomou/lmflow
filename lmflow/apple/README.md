# LMFlow Apple SDK (`CLmFlow.xcframework` + SwiftPM)

First-class Apple packaging for LMFlow covering **iOS (`arm64`)**, **iOS Simulator (`arm64`)**, and **macOS (`arm64`)** in a single `CLmFlow.xcframework` with an idiomatic Swift wrapper (`import LmFlow`) and full C/C++ SDK headers (`#include <CLmFlow/flow.h>`, `#include <CLmFlow/flow.hpp>`, `#include <CLmFlow/gpu_buffer.hpp>`).

## Quick Start (Swift Package Manager)

### Option 1: Swift Package Manager (Recommended)

Add the official [`lmflow-ai/lmflow-apple`](https://github.com/lmflow-ai/lmflow-apple) package in `Package.swift` or Xcode (**File → Add Package Dependencies…**):

```swift
// Package.swift
dependencies: [
    .package(url: "https://github.com/lmflow-ai/lmflow-apple.git", from: "0.10.0"),
]
```

### Option 2: Direct `.binaryTarget` from GitHub Releases

Alternatively, reference `CLmFlow-<tag>.xcframework.zip` directly with its SHA-256 checksum from `SHA256SUMS.txt` (or use the `Package.swift` bundled inside `lmflow-<tag>-apple-swiftpm.zip`):

```swift
// Package.swift
.binaryTarget(
    name: "CLmFlow",
    url: "https://github.com/lmflow-ai/lmflow/releases/download/v0.10.0/CLmFlow-v0.10.0.xcframework.zip",
    checksum: "<sha256>"
)
```

### Option 3: Build Locally on macOS

```bash
# Prerequisites: Xcode 15+, Rust toolchain with iOS/macOS targets, CMake
rustup target add aarch64-apple-ios aarch64-apple-ios-sim aarch64-apple-darwin

# Build CLmFlow.xcframework (ios-arm64 + ios-arm64-simulator + macos-arm64)
./scripts/build_apple_xcframework.sh --install-package-xcframework

# Run Swift unit & graph tests on macOS
swift test --package-path lmflow/apple
```

## Swift Example

```swift
import LmFlow

let graph = try Graph(yaml: """
input_ports: ["x"]
output_ports: ["y"]
nodes:
  - name: "scale"
    kernel: "ScaleKernel"
    input_ports: ["x"]
    output_ports: ["y"]
    options: { factor: 3 }
""")
let poller = try graph.addPoller("y")
try graph.start()

let input = try graph.input("x")
try input.send(try Packet(int64: 7, timestamp: 1))

// Zero-downtime live option update (merge-patch, replace, or scheduled effectiveTimestamp)
try graph.updateNodeOptions("scale", optionsJSON: #"{"factor": 5}"#)
try input.send(try Packet(int64: 7, timestamp: 2))
input.closeInput()
input.close()

while let pkt = try poller.next() {
    print("output =", try pkt.int64Value())
}
print("active scale options =", try graph.nodeOptions("scale"))
try graph.waitDone()

// Zero-copy adoption of an external buffer (e.g. locked CVPixelBuffer plane):
// let framePkt = try Packet(
//     adoptingBuffer: basePtr,
//     dtype: .u8,
//     shape: [height, width],
//     strides: [bytesPerRow, 1],
//     readOnly: true,
//     timestamp: ptsUs
// ) {
//     CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly)
// }

// Dynamically verify & load a Plugin ABI v3 shared library (e.g. on macOS):
// let info = try LmFlow.verifyPlugin(at: pluginURL)
// try LmFlow.loadPlugin(at: pluginURL)
```

For a complete real-device iOS camera app using `AVFoundation` + `CoreVideo` zero-copy frame adoption, built-in `ResizeKernel`, a custom Sobel/motion/thermal `CameraVisionKernel`, and zero-downtime live option controls in SwiftUI, see [`lmflow/examples/ios/avfoundation_vision`](../examples/ios/avfoundation_vision).

## C / Objective-C++ / Custom Kernels

Drag `CLmFlow.xcframework` into Xcode (Embed & Sign) or depend on `CLmFlow`:

```cpp
#include <CLmFlow/flow.hpp>
#include <CLmFlow/gpu_buffer.hpp>
```

All built-in C++ kernels (`PassThroughKernel`, `ScaleKernel`, `Resize`, `GpuBufferFromHost`, `GpuBufferToHost`, etc.) are linked into `CLmFlow.framework` while exporting only the pure C ABI (`lmflow_*`), avoiding C++ symbol collisions with companion frameworks (NCNN, llama.cpp, ONNX Runtime, OpenCV).
