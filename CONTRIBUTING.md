# Contributing to LMFlow

Thank you for your interest in contributing to **LMFlow** (`lm-flow`). This guide explains where code lives, how to build and verify changes locally, the ABI and architectural guardrails we maintain, and the fastest ways to make a high-impact contribution.

## Fastest Ways to Contribute

1. **Build an out-of-tree kernel plugin (recommended entry path):**
   Heavy domain and ML inference integrations (ONNX Runtime, Whisper/VAD, NCNN/MNN, RTSP, custom domain I/O) belong **out-of-tree** as Plugin ABI v3 shared libraries rather than inside the core repository. You can develop, test with `KernelRunner`, and load plugins via `LMFLOW_KERNEL_PATH` without rebuilding the full monorepo. See [`docs/kernel-plugins.md`](docs/kernel-plugins.md).
2. **Deepen a Tier 2 platform or backend:**
   Tier 2 areas (Windows full media packaging, OpenCL ops/hardware tests, Android/iOS/HarmonyOS real-device & camera demos) keep CI baselines green and welcome community ownership. See [`docs/support-tiers.md`](docs/support-tiers.md).
3. **Core engine, CLI, bindings, docs, or benchmarks:**
   Bug fixes, diagnostics/CLI ergonomics, Python/C++ ergonomics, and reproducible benchmark coverage are always welcome. Check [`ROADMAP.md`](ROADMAP.md) and open [GitHub Milestones](https://github.com/lmflow-ai/lmflow/milestones) before starting large work.

---

## Repository Layout

| Path | Role |
|---|---|
| `lmflow/core/` | Pure-Rust dataflow engine crate (`lmflow` on crates.io; `lib` + `staticlib`, zero C++ deps) |
| `lmflow/cli/` | Standalone Rust CLI crate (`lmflow`: `run`, `check-config`, `kernels`, `show-schema`) |
| `lmflow/include/lmflow/` | Public C ABI (`flow.h`, `plugin.h`) and header-only C++17 facades (`flow.hpp`, `plugin.hpp`) |
| `lmflow/cpp/` | Bundled C++ kernel plugins (base/image + optional FFmpeg media) and native C++ tests |
| `lmflow/python/` | `pylmflow` pybind11 extension, Python wrapper, asyncio driver, and Python test suite |
| `lmflow/adapters/` | Optional zero-copy adapters (`opencv`, `vulkan`, `opencl`) |
| `lmflow/benchmarks/` | Native C/C++, Python/NumPy, and repeatability/comparison benchmark tooling |
| `docs/` | Architecture design (`docs/design.md`), plugin guide, support tiers, production readiness, web docs |
| `.agents/skills/` | Agent skill definitions (`lmflow/`, `lmflow-dev/`) |
| `third_party/pybind11` | Git submodule used for building the Python extension |

---

## Local Build & Verification Commands

All commands below mirror [`.github/workflows/ci.yml`](.github/workflows/ci.yml); Apple-specific commands also mirror the main-branch/scheduled [`.github/workflows/macos-ci.yml`](.github/workflows/macos-ci.yml).

### Prerequisites

- **Rust** stable toolchain with `rustfmt` and `clippy` (nightly + `rust-src` / `miri` only if running local TSan/ASan/Miri)
- **CMake >= 3.18** and a **C++17** compiler (`gcc`/`clang` on Linux/macOS, MSVC on Windows)
- **Python >= 3.8** + `numpy` (for Python extension builds; initialize submodules first via `git submodule update --init --recursive`)
- Optional: **Graphviz** (`dot`) for SVG rendering tests, **FFmpeg 7.x**, **OpenCV**, **Vulkan**, or **OpenCL** dev headers when testing optional plugins/adapters

### 1. Pure Rust Core (`lmflow/core`)

```bash
cd lmflow/core
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test                                # set LMFLOW_REQUIRE_GRAPHVIZ=1 when Graphviz dot is installed
cargo publish --dry-run                   # verifies pure-Rust crate stays self-contained (zero C++)
```

Optional memory-watermark soak test (run single-threaded because RSS is process-wide):

```bash
cd lmflow/core
LMFLOW_SOAK_PACKETS=8000 cargo test --test soak -- --ignored --nocapture --test-threads=1
```

### 2. CLI (`lmflow/cli`)

```bash
cd lmflow/cli
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test
```

### 3. C/C++ Headers & CMake SDK + CLI + C++ Tests

From the repository root:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -DLMFLOW_BUILD_SHARED_LIBS=OFF \
  -DLMFLOW_BUILD_CLI=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

> **Note:** If you previously built CLI plugins against an older plugin ABI or toggled `LMFLOW_BUILD_FFMPEG_PLUGINS`, remove stale plugin libraries under `lmflow/cli/target/<profile>/kernels/` before running `ctest` so `lmflow` does not load mismatched ABI binaries.

Optional CMake switches (off by default):

- `-DLMFLOW_BUILD_SHARED_LIBS=ON` — build shared `liblmflow` / `liblmflow_core`
- `-DLMFLOW_BUILD_FFMPEG_PLUGINS=ON` — optional FFmpeg audio/video plugins
- `-DLMFLOW_BUILD_OPENCV_ADAPTER=ON` — optional OpenCV `Mat` adapter
- `-DLMFLOW_BUILD_VULKAN_ADAPTER=ON` — optional Vulkan compute adapter
- `-DLMFLOW_BUILD_OPENCL_ADAPTER=ON` — optional OpenCL compute adapter
- `-DLMFLOW_BUILD_BENCHMARKS=ON` — native C/C++ benchmark targets

### 4. Python Bindings (`pylmflow`)

`pylmflow` supports **Python >= 3.8** (CI tests both 3.8 and 3.11). Avoid Python 3.9+ runtime-only syntax/APIs in `lmflow/python/`.

```bash
git submodule update --init --recursive
python -m pip install -v . \
  --config-settings=build-dir=build/python-dev \
  --config-settings=cmake.define.LMFLOW_BUILD_TESTS=ON
python -m unittest discover -s lmflow/python/tests -v
python -m compileall -q lmflow/python
```

### 5. Sanitizers & Miri (Rust Core, Nightly)

TSan and ASan/Miri on pure-Rust core are **required CI gates**:

```bash
cd lmflow/core
# ThreadSanitizer (required in CI)
RUSTFLAGS="-Zsanitizer=thread" cargo +nightly test -Zbuild-std \
  --target x86_64-unknown-linux-gnu --lib --tests

# AddressSanitizer (required in CI)
RUSTFLAGS="-Zsanitizer=address" cargo +nightly test -Zbuild-std \
  --target x86_64-unknown-linux-gnu --lib --tests

# Miri on FFI/unsafe unit tests (required in CI)
cargo +nightly miri test --lib
```

### 6. Documentation Preview

```bash
RUSTDOCFLAGS=-D warnings cargo doc --no-deps --manifest-path lmflow/core/Cargo.toml
python docs/web/build.py site
cp -R lmflow/core/target/doc/. site/rust/ && rm -f site/rust/.lock
python -m pdoc lmflow -o site/python    # requires `pip install .` and `pip install pdoc`
python -m http.server -d site 8000
```

---

## Architectural & ABI Guardrails

Please check these invariants before opening a PR:

- **Pure-Rust core stays zero-C++:** `lmflow/core` must remain publishable on crates.io without compiling C++ or pulling `lmflow/include` / `lmflow/cpp` into the crate. Keep `cargo publish --dry-run` green.
- **Core ABI v6 & Plugin ABI v3 stability (`0.5.x`):** Throughout the `0.5.x` series, Core ABI v6 (`flow.h`) and Plugin ABI v3 (`plugin.h`) are **frozen against breaking changes**. Changes must be strictly additive or live behind higher-level Rust/CLI/plugin seams.
- **Thin core repository:** Keep heavy ML frameworks and domain-specific runtimes out-of-tree as Plugin ABI v3 libraries.
- **No exceptions or panics across FFI:** Rust `extern "C"` boundaries must catch panics; C++ kernel callbacks and destructors must not throw across `LMFlowKernelVTable`.
- **Deterministic regression tests:** Every bug fix must ship with a deterministic test that fails before the fix and passes after it.
- **Honest verification boundaries:** State exactly what you ran. Do not claim skipped optional tests, software ICDs (e.g., POCL CPU OpenCL or software Vulkan), or compile-only cross-builds as physical hardware validation.


### Architecture-impacting change review

For changes that affect Runtime behavior, public APIs, plugins, bindings, or deployment:

- **Preserve the established boundaries:** the pure-Rust Core owns graph execution, scheduling, Packet/queue semantics, backpressure, and lifecycle. CLI, SDK conveniences, deployment wrappers, and concrete optional integrations must not become Core dependencies.
- **Keep the ABI boundary intentional:** the C ABI is the stable cross-language binary contract. C++ wrappers are convenience layers, not a separate stable C++ ABI. Rust-internal calls should remain Rust APIs unless crossing the language boundary is required.
- **Protect compatibility and ownership:** assess Core ABI / Plugin ABI versioning, struct layout, callback lifetime, DSO lifetime, buffer release, panic/exception containment, cancellation, reset, shutdown, and cleanup behavior. The current 0.5.x ABI v6 / Plugin ABI v3 commitment is additive-only.
- **Do not duplicate Runtime semantics:** Flow may parse, expand, validate, and plan graphs; it must not add a second scheduler, packet queue, backpressure mechanism, or lifecycle. Plugin loading owns discovery, registration, and library lifetime—not graph scheduling. Deploy integrations supervise a host; they do not add Docker/systemd/service-manager dependencies to Core.
- **Use existing decisions as authority:** check the relevant ADRs in [`docs/design.md`](docs/design.md), public headers under [`lmflow/include/lmflow/`](lmflow/include/lmflow/), implementation, and regression tests before proposing a new abstraction or changing a contract. If sources disagree, document the contradiction and resolve it explicitly; do not silently reinterpret an ADR.
- **Show evidence:** link the affected implementation and tests, distinguish static inspection from tests actually run, and keep cross-platform / hardware claims within the CI evidence.
- **Keep the review proportional:** documentation-only and trivial changes do not need an exhaustive architecture report. For a confirmed architectural defect, open a focused issue with reproduction/evidence rather than hiding it in a broad refactor.

---

## Pull Request Hygiene

1. Keep PRs focused on a single problem or cohesive feature and link the relevant issue.
2. Follow the checklist in [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md), including the **ABI impact** and **Verification** sections.
3. Add a concise entry under `## [Unreleased]` in [`CHANGELOG.md`](CHANGELOG.md) for user-visible behavior, API, or CLI changes.
4. Ensure required CI gates pass (headers, Rust fmt/clippy/test, external C++ ABI host alignment, CMake SDK, TSan, Python 3.8 & 3.11, cross-platform builds, and adapter integration suites).
