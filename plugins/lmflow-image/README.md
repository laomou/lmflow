# lmflow-image

In-repo C++17 LMFlow kernel plugin (`plugins/lmflow-image/`) for image letterbox resizing and tensor preprocessing. It builds via `find_package(lmflow CONFIG REQUIRED)` and `lmflow_add_plugin()` against an installed or prebuilt LMFlow `v0.5.1+` native SDK (Core ABI v6 / Plugin ABI v3) and has no OpenCV, Eigen, or other heavy runtime dependency.

Both kernels consume a CPU `U8` `Buffer` with logical shape `[H, W, C]`. Inputs may be non-contiguous as long as all byte strides are non-negative and within addressable bounds. Outputs use LMFlow's graph-buffer allocator, so the engine can reuse pooled storage without an extra copy.

## Kernels

### `LetterboxResize`

Preserves the input aspect ratio while resizing to an exact output size. The image is scaled by `min(width / input_width, height / input_height)`, sampled with bilinear interpolation, and centered in a canvas filled with `pad_value`. Any remaining odd padding pixel is placed on the right and bottom.

| Option | Type | Default | Behavior |
| --- | --- | --- | --- |
| `width` | integer | required | Positive output width. |
| `height` | integer | required | Positive output height. |
| `pad_value` | integer | `0` | Canvas fill value in the inclusive range 0–255. |
| `emit_metadata` | bool | `true` | Attach scale and padding metadata to each output packet. |

The output is a contiguous `U8 [height, width, C]` buffer. When metadata is enabled, the packet carries `scale`, `scaled_width`, `scaled_height`, `pad_left`, `pad_top`, `pad_right`, and `pad_bottom`. Counter: `letterbox.images_processed`.

### `ImageToTensor`

Converts a `U8 [H, W, C]` image to normalized `F32` data in either NCHW or NHWC order using `(pixel - mean) / std`.

| Option | Type | Default | Behavior |
| --- | --- | --- | --- |
| `layout` | string | `"NCHW"` | `NCHW` or `NHWC` (case-insensitive). |
| `mean` | number or number array | `0` | Finite scalar, singleton array, or one finite number per channel. |
| `std` | number or number array | `1` | Finite non-zero scalar, singleton array, or one finite non-zero number per channel. |
| `bgr_to_rgb` | bool | `false` | Swap the first and third channels; requires at least three channels. |

The output is a contiguous `F32 [C, H, W]` or `F32 [H, W, C]` buffer. Normalization is performed in double precision before the final finite `float` conversion, and upstream packet metadata (such as `LetterboxResize` scale and padding keys) is forwarded to the emitted tensor packet so downstream postprocessors can de-letterbox coordinates. Counter: `image_to_tensor.images_processed`.

Both kernels validate their options and input payloads strictly and expose exact `Buffer` port contracts. LMFlow resets graph counters automatically across `Graph::reset()` sessions.

## Build and test

Install an SDK from this repository (`cmake --install <build-dir> --prefix <sdk-dir>`) or unpack a release archive from [LMFlow Releases](https://github.com/lmflow-ai/lmflow/releases):

```bash
cmake -S plugins/lmflow-image -B build-image \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="/path/to/lmflow-sdk"
cmake --build build-image --parallel
ctest --test-dir build-image --output-on-failure
```

CTest runs:

1. `image_kernel_test` — `lmflow::KernelRunner` and end-to-end `LMFlowGraph` tests for aspect ratio, asymmetric padding, bilinear sampling, non-contiguous byte strides, metadata emission and forwarding, `Graph::reset()` counter integrity, NCHW/NHWC conversion, normalization, BGR/RGB swapping, and strict option/payload validation.
2. `image_cli_smoke` — verifies `lmflow kernels --json --contracts`, generates PNG inputs with the Python standard library, runs the sample graph, and checks output PNG dimensions, exact decoded pixel colors (verifying no R/B channel swap), per-kernel counters, trace, and diagnostic files.

The CLI smoke test is added when the SDK provides `lmflow::cli` and Python 3 is available. In repository CI, root `.github/workflows/ci.yml` builds and runs CTest for every `plugins/*/` plugin on Linux; the scheduled `.github/workflows/macos-ci.yml` performs the equivalent macOS verification against the freshly installed SDK.

## Run the sample graph

The plugin includes two small RGB fixtures, `examples/frames/frame_0000.png` and `examples/frames/frame_0001.png`, with different aspect ratios.

```bash
export LMFLOW_KERNEL_PATH="$PWD/build-image"

/path/to/lmflow-sdk/bin/lmflow kernels --json --contracts

/path/to/lmflow-sdk/bin/lmflow run plugins/lmflow-image/examples/pipeline.yaml \
  --trace build-image/pipeline.trace.json \
  --diag-dot build-image/pipeline.diag.dot \
  -- \
  input_pattern="$PWD/plugins/lmflow-image/examples/frames/frame_%04d.png" \
  output_pattern="$PWD/build-image/output/frame_%04d.png"
```

The graph runs `ImageSequenceRead -> LetterboxResize -> ImageToTensor`, with a branch from `LetterboxResize` to `ImageSequenceWrite` (using matching `color_order: bgr`) so the resize can be inspected as PNG output. A terminal `SinkKernel` consumes the tensor stream. Both written images are 4×4.

## Project layout

| Path | Purpose |
| --- | --- |
| [`CMakeLists.txt`](CMakeLists.txt) | `find_package(lmflow)` + `lmflow_add_plugin()` + CTest wiring |
| [`plugin.yaml`](plugin.yaml) | ABI versions, kernel contracts, options, metadata, and counters |
| [`src/image_kernel.hpp`](src/image_kernel.hpp) | Both kernel implementations and buffer/numeric helpers |
| [`src/plugin.cc`](src/plugin.cc) | Plugin registration and required ABI entry points |
| [`tests/image_kernel_test.cc`](tests/image_kernel_test.cc) | `KernelRunner` and `Graph` unit/integration tests |
| [`tests/cli_smoke.py`](tests/cli_smoke.py) | CLI contract and pipeline smoke test |
| [`examples/pipeline.yaml`](examples/pipeline.yaml) | Runnable read → resize → tensor graph |

## License

Apache-2.0 — see the repository root [`LICENSE`](../../LICENSE).
