# LMFlow Android SDK (Prefab AAR + Kotlin)

First-class Android packaging for LMFlow shipping **Kotlin bindings (`dev.lmflow.*`)**, **26 bundled C++ kernels**, and **Prefab C/C++ native headers & `liblmflow.so`** in a single `arm64-v8a` AAR (`io.github.lmflow-ai:lmflow-android`, minSdk 24, 16 KB page-aligned for Android 15+ Play compliance).

## Highlights

- **1-line Gradle dependency** — brings both the Kotlin API (`LmFlow`, `Graph`, `Packet`, `Input`, `Poller`, `BufferData`) and Prefab C/C++ integration (`find_package(lmflow-android REQUIRED CONFIG)`).
- **STL-agnostic Prefab (`stl: "none"`)** — `liblmflow.so` links a private static `libc++` hidden behind a linker version script (`lmflow_exports.map`) and exports strictly pure-C ABI symbols (`lmflow_*`), so downstream apps can link `lmflow-android::lmflow` with **`c++_shared`**, **`c++_static`**, or pure C without ABI/STL conflicts.
- **Single process-wide registry** — Kotlin `Graph` and custom C++ Prefab kernels share the same `liblmflow.so` kernel/type registry in-process.
- **Android 15+ 16 KB page-size compliant** — both `liblmflow.so` and `liblmflow_jni.so` are linked with `-Wl,-z,max-page-size=16384` (`PT_LOAD` alignment `0x4000`).
- **Bundled ProGuard / R8 consumer rules** — preserves JNI entry points and `Observer` callbacks automatically.

## Quick Start

### 1. Add the Maven repository & dependency

Download and unpack `lmflow-android-<tag>-maven.zip` from [GitHub Releases](https://github.com/lmflow-ai/lmflow/releases) (or build locally below), then point Gradle at the repository:

```kotlin
// settings.gradle.kts
dependencyResolutionManagement {
    repositories {
        maven { url = uri("file:///path/to/maven-repo") }
        google()
        mavenCentral()
    }
}
```

```kotlin
// app/build.gradle.kts
android {
    buildFeatures {
        prefab = true
    }
    packaging {
        jniLibs {
            // Avoid duplicate-packaging warnings when Prefab and AAR jni/ both carry liblmflow.so
            pickFirsts += "**/liblmflow.so"
        }
    }
}

dependencies {
    implementation("io.github.lmflow-ai:lmflow-android:0.10.0")
}
```

### 2. Run a graph from Kotlin

```kotlin
import dev.lmflow.Graph
import dev.lmflow.LmFlow
import dev.lmflow.Packet

LmFlow.installPlatformLogSink()

val yaml = """
    input_ports: ["x"]
    output_ports: ["y"]
    nodes:
      - name: "scale"
        kernel: "ScaleKernel"
        input_ports: ["x"]
        output_ports: ["y"]
        options: { factor: 3 }
""".trimIndent()

Graph.fromYaml(yaml).use { graph ->
    graph.addPoller("y").use { poller ->
        graph.start()
        graph.input("x").use { input ->
            input.send(Packet.fromLong(7L, timestamp = 1L))
            // Zero-downtime live option update (merge-patch, replace, or scheduled effectiveTs)
            graph.updateNodeOptions("scale", """{"factor": 5}""")
            input.send(Packet.fromLong(7L, timestamp = 2L))
            input.closeInput() // signal EOF on stream (close() only frees the handle)
        }
        while (true) {
            val pkt = poller.next() ?: break
            pkt.use { println("output = ${it.asLong()}") }
        }
        println("active scale options = ${graph.nodeOptions("scale")}")
        graph.waitDone()
    }
}

// Dynamically verify & load a packaged Plugin ABI v3 library (supports both
// extractNativeLibs=true and 16 KB uncompressed APK / split-APK installs):
// val pluginPath = LmFlow.resolvePluginPath(applicationInfo, "my_plugin")
// val info = LmFlow.verifyPlugin(pluginPath)
// LmFlow.loadPlugin(pluginPath)
```

### 3. Add a custom C++ kernel via Prefab (optional)

```cmake
# app/src/main/cpp/CMakeLists.txt
cmake_minimum_required(VERSION 3.22.1)
project(my_kernels LANGUAGES CXX)

find_package(lmflow-android REQUIRED CONFIG)

add_library(my_kernels SHARED my_kernel.cc)
target_compile_features(my_kernels PRIVATE cxx_std_17)
target_link_libraries(my_kernels PRIVATE lmflow-android::lmflow)
```

Include `"lmflow/flow.hpp"`, register your kernel with `LMFLOW_REGISTER_KERNEL(MyKernel)`, and call `System.loadLibrary("my_kernels")` (or build a Plugin ABI v3 DSO with `"lmflow/plugin.hpp"` and call `LmFlow.loadPlugin(path)`) — the kernel is immediately usable from YAML graphs executed via `dev.lmflow.Graph`.

See [`smoke-app/`](smoke-app) for a complete end-to-end consumer app verified on physical `arm64-v8a` hardware with both `ANDROID_STL=c++_shared` and `ANDROID_STL=c++_static`.

## Building Locally

```bash
# Prerequisites: JDK 17, Android SDK (API 35) + NDK r27, Rust aarch64-linux-android target
rustup target add aarch64-linux-android

# Build Prefab AAR + local Maven repo + verify ELF/Prefab/16KB invariants
./scripts/build_android_aar.sh

# Or reuse an already-installed static android-arm64 SDK
./scripts/build_android_aar.sh --sdk-dir /path/to/lmflow-v0.10.0-android-arm64

# Verify the 1-line Prefab consumer smoke app with both STL modes
cd lmflow/android/smoke-app
../gradlew :app:assembleDebug -PsmokeStl=c++_shared --no-daemon
../gradlew :app:assembleDebug -PsmokeStl=c++_static --no-daemon
```
