# lmflow-image

Out-of-tree C++17 LMFlow kernel plugin for image letterbox resizing and tensor preprocessing. It builds against a prebuilt LMFlow `v0.5.1+` native SDK (Core ABI v6 / Plugin ABI v3) and has no OpenCV, Eigen, or other heavy runtime dependency.

Both kernels consume a CPU `U8` `Buffer` with logical shape `[H, W, C]`. Inputs may be non-contiguous as long as all byte strides are non-negative. Outputs use LMFlow's graph-buffer allocator, so the engine can reuse pooled storage without an extra copy.

## Kernels

### `LetterboxResize`

Preserves the input aspect ratio while resizing to an exact output size. The image is scaled by `min(width / input_width, height / input_height)`, sampled with bilinear interpolation, and centered in a canvas filled with `pad_value`. Any remaining padding is placed on the right and bottom.

| Option | Type | Default | Behavior |
| --- | --- | --- | --- |
| `width` | integer | required | Positive output width. |
| `height` | integer | required | Positive output height. |
| `pad_value` | integer | `0` | Canvas fill value in the inclusive range 0–255. |
| `emit_metadata` | bool | `true` | Attach scale and padding metadata to each output packet. |

The output is a contiguous `U8 [height, width, C]` buffer. When metadata is enabled, the packet carries `scale`, `scaled_width`, `scaled_height`, `pad_left`, `pad_top`, `pad_right`, and `pad_bottom`.

### `ImageToTensor`

Converts a `U8 [H, W, C]` image to normalized `F32` data in either NCHW or NHWC order using `(pixel - mean) / std`.

| Option | Type | Default | Behavior |
| --- | --- | --- | --- |
| `layout` | string | `"NCHW"` | `NCHW` or `NHWC` (case-insensitive). |
| `mean` | number or number array | `0` | Scalar, singleton, or one value per channel. |
| `std` | number or number array | `1` | Scalar, singleton, or one finite nonzero value per channel. |
| `bgr_to_rgb` | bool | `false` | Swap the first and third channels; requires at least three channels. |

The output is a contiguous `F32 [C, H, W]` or `F32 [H, W, C]` buffer. Normalization is performed in double precision before the final finite `float` conversion.

Both kernels validate their options and input payload, expose exact `Buffer` port contracts, and maintain an `images_processed` counter that resets at the beginning of each run.

## Build and test

Download a native SDK archive from [LMFlow Releases](https://github.com/laomou/lmflow/releases), or install one from an existing LMFlow build with `cmake --install <build-dir> --prefix <sdk-dir>`.

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/sdk"
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

CTest runs:

1. `image_kernel_test` — standalone `lmflow::KernelRunner` tests for aspect ratio, padding, bilinear sampling, metadata, run reset, NCHW/NHWC conversion, normalization, BGR/RGB swapping, non-contiguous byte strides, and invalid options/payloads.
2. `image_cli_smoke` — verifies `lmflow kernels --json --contracts`, generates PNG inputs with the Python standard library, runs the sample graph, and checks output dimensions plus trace and diagnostic files.

The CLI smoke test is added when the SDK provides `lmflow::cli` and Python 3 is available.

## Run the sample graph

The repository includes two small RGB fixtures, `examples/frames/frame_0000.png` and `examples/frames/frame_0001.png`, with different aspect ratios.

```bash
export LMFLOW_KERNEL_PATH="$PWD/build"

./sdk/bin/lmflow kernels --json --contracts

./sdk/bin/lmflow run examples/pipeline.yaml \
  --trace build/pipeline.trace.json \
  --diag-dot build/pipeline.diag.dot \
  -- \
  input_pattern="$PWD/examples/frames/frame_%04d.png" \
  output_pattern="$PWD/build/output/frame_%04d.png"
```

The graph runs `ImageSequenceRead -> LetterboxResize -> ImageToTensor`, with a branch from `LetterboxResize` to `ImageSequenceWrite` so the resize can be inspected as PNG output. A terminal `SinkKernel` consumes the tensor stream. Both written images are 4×4.

## Project layout

| Path | Purpose |
| --- | --- |
| [`CMakeLists.txt`](CMakeLists.txt) | `find_package(lmflow)` + `lmflow_add_plugin()` + CTest wiring |
| [`plugin.yaml`](plugin.yaml) | ABI versions, kernel contracts, options, metadata, and counters |
| [`src/image_kernel.hpp`](src/image_kernel.hpp) | Both kernel implementations and buffer/numeric helpers |
| [`src/plugin.cc`](src/plugin.cc) | Plugin registration and required ABI entry points |
| [`tests/image_kernel_test.cc`](tests/image_kernel_test.cc) | KernelRunner unit tests |
| [`tests/cli_smoke.py`](tests/cli_smoke.py) | CLI contract and pipeline smoke test |
| [`examples/pipeline.yaml`](examples/pipeline.yaml) | Runnable read → resize → tensor graph |
| [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | Linux x86_64 and macOS arm64 CI |

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
