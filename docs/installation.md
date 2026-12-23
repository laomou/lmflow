# Installing LMFlow

LMFlow ships prebuilt binaries across Python, native CLI & C/C++ SDK, Rust, Android, and Apple platforms without requiring Bazel or local C++/Rust compilation.

## 1. Python (`pylmflow`)

```bash
pip install pylmflow
```

Prebuilt wheels cover Python 3.8–3.12 on Linux `x86_64` / `aarch64`, macOS `arm64` (Python 3.9–3.12), and Windows `x64`. FFmpeg media kernels load your system FFmpeg 7.x libraries dynamically without bundling LGPL/GPL binaries inside the wheel.

## 2. One-Line Native CLI & C/C++ SDK Installer

### Linux (`x86_64`, `aarch64`) & macOS (`arm64`)

```bash
curl -fsSL https://lmflow-ai.github.io/lmflow/install.sh | sh
```

Optional flags (pass via `sh -s -- ...` or environment variables):

```bash
# Install with FFmpeg media plugins into a custom prefix
curl -fsSL https://lmflow-ai.github.io/lmflow/install.sh | sh -s -- --with-ffmpeg --prefix "$HOME/.lmflow"

# Pin a specific release tag
curl -fsSL https://lmflow-ai.github.io/lmflow/install.sh | sh -s -- --version v0.9.0
```

### Windows (`x64`)

```powershell
irm https://lmflow-ai.github.io/lmflow/install.ps1 | iex
```

With options:

```powershell
& ([scriptblock]::Create((irm https://lmflow-ai.github.io/lmflow/install.ps1))) -Version v0.9.0 -WithFfmpeg -AddToPath
```

Both installers verify the downloaded archive against the release's `SHA256SUMS.txt` before extraction and install a self-contained SDK usable directly with CMake (`-DCMAKE_PREFIX_PATH=$HOME/.lmflow`).

## 3. Homebrew (macOS `arm64` & Linux)

```bash
brew install lmflow-ai/tap/lmflow
# Or with FFmpeg 7.x media kernel plugins:
brew install lmflow-ai/tap/lmflow-ffmpeg
```

## 4. Rust Engine Crate

```bash
cargo add lmflow
```

## 5. Android SDK (Prefab AAR / Maven Central)

Add the Gradle dependency (once published to Maven Central, or from the GitHub Release `lmflow-android-v<ver>-maven.zip` local Maven repository):

```kotlin
// app/build.gradle.kts
android {
    buildFeatures {
        prefab = true
    }
}

dependencies {
    implementation("io.github.lmflow-ai:lmflow-android:0.9.0")
}
```

Native C/C++ code can immediately `find_package(lmflow-android REQUIRED CONFIG)` and link `lmflow-android::lmflow` under either `c++_shared` or `c++_static` (the Prefab module exports pure Core ABI v6 C symbols with `"stl": "none"` and 16 KB page alignment). See [lmflow/android/README.md](../lmflow/android/README.md).

## 6. Apple SDK (`CLmFlow.xcframework` / SwiftPM)

Add the SwiftPM package in Xcode or `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/lmflow-ai/lmflow-apple.git", from: "0.9.0"),
]
```

Or reference `CLmFlow-<tag>.xcframework.zip` directly from GitHub Releases with its checksum from `SHA256SUMS.txt`. See [lmflow/apple/README.md](../lmflow/apple/README.md).

## 7. Out-of-Tree AI & Media Plugins

Once the CLI is installed:

```bash
lmflow plugin search
lmflow plugin install lmflow-onnx
lmflow plugin install lmflow-ncnn
lmflow plugin install lmflow-llama
```

## Maintainer Distribution Automation

- **Homebrew tap update**: `python3 scripts/generate_homebrew_formula.py --version vX.Y.Z --checksums SHA256SUMS.txt --out Formula/lmflow.rb`
- **Maven Central upload**: build signed artifacts via `ORG_GRADLE_PROJECT_signingInMemoryKey=... ./scripts/build_android_aar.sh --version X.Y.Z` then upload via `./scripts/publish_maven_central.sh dist/android/lmflow-android-vX.Y.Z-maven.zip`
- **SwiftPM package sync**: `./scripts/sync_swiftpm_package.sh --version vX.Y.Z --checksums-file SHA256SUMS.txt --out-dir /path/to/lmflow-apple`
