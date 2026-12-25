# lmflow-image

In-repo C++17 LMFlow kernel plugin (`plugins/lmflow-image/`) for image preprocessing, edge-aware alpha refinement, and alpha compositing. It builds via `find_package(lmflow CONFIG REQUIRED)` and `lmflow_add_plugin()` against an installed or prebuilt LMFlow `v0.5.1+` native SDK (Core ABI v6 / Plugin ABI v3) and has no OpenCV, Eigen, or other heavy runtime dependency.

All kernels validate their options and input payloads strictly (rejecting non-finite numbers, invalid array elements, out-of-range dimensions, and overflowing byte strides) and write outputs through LMFlow's pooled graph-buffer allocator.

## Kernels

### `LetterboxResize`

Preserves the input aspect ratio while resizing a CPU `U8 [H, W, C]` image to an exact output size. The image is scaled by `min(width / input_width, height / input_height)`, sampled with bilinear interpolation, and centered in a canvas filled with `pad_value`. Any remaining odd padding pixel is placed on the right and bottom.

| Option | Type | Default | Behavior |
| --- | --- | --- | --- |
| `width` | integer | required | Positive output width. |
| `height` | integer | required | Positive output height. |
| `pad_value` | integer | `0` | Canvas fill value in the inclusive range 0–255. |
| `emit_metadata` | bool | `true` | Attach scale and padding metadata to each output packet. |

Output: contiguous `U8 [height, width, C]`. Metadata: `scale`, `scaled_width`, `scaled_height`, `pad_left`, `pad_top`, `pad_right`, `pad_bottom`. Counter: `letterbox.images_processed`.

### `ImageToTensor`

Converts a CPU `U8 [H, W, C]` image to normalized `F32` data in either NCHW or NHWC order using `(pixel - mean) / std`, forwarding upstream packet metadata.

| Option | Type | Default | Behavior |
| --- | --- | --- | --- |
| `layout` | string | `"NCHW"` | `NCHW` or `NHWC` (case-insensitive). |
| `mean` | number or number array | `0` | Finite scalar, singleton array, or one finite number per channel. |
| `std` | number or number array | `1` | Finite non-zero scalar, singleton array, or one finite non-zero number per channel. |
| `bgr_to_rgb` | bool | `false` | Swap channels 0 and 2; requires at least three channels. |

Output: contiguous `F32 [C, H, W]` or `F32 [H, W, C]`. Counter: `image_to_tensor.images_processed`.

### `GuidedFilter`

Edge-aware guided image filter (He, Sun & Tang 2013) with optional fast guided filter subsampling (He & Sun 2015). For 3-channel RGB (or 4-channel RGBA, using RGB) guides it solves the full symmetric 3×3 color covariance system $(\Sigma + \varepsilon I) a = \operatorname{cov}(I, p)$ in double precision using drift-free edge-clamped prefix-sum box filters; for 1-channel guides it solves the scalar variance equation.

- **Input 0 (`guide`)**: CPU `U8` buffer with shape `[H, W]`, `[H, W, 1]`, `[H, W, 3]`, or `[H, W, 4]`.
- **Input 1 (`mask`)**: CPU `U8` or `F32` buffer with shape `[Hm, Wm]` or `[Hm, Wm, 1]`.
- **Output 0 (`refined_mask`)**: CPU `U8` or `F32` buffer with shape `[H, W]` (2D input mask) or `[H, W, 1]` (3D input mask).

| Option | Type | Default | Behavior |
| --- | --- | --- | --- |
| `radius` | integer | `4` | Non-negative box-filter half-window radius (`0` skips filtering). |
| `eps` | number | `1e-4` | Positive finite regularization in normalized `[0, 1]` guide scale. |
| `subsample` | integer | `1` | Fast guided filter downsampling factor (`>= 1`). |
| `auto_resize_mask` | bool | `true` | Bilinearly resize mask to guide size when spatial dimensions differ. |
| `output_dtype` | string | `"auto"` | `"auto"` (preserve mask dtype), `"u8"`, or `"f32"`. |

Forwards guide and mask packet metadata. Counter: `guided_filter.images_processed`.

### `GaussianBlur`

Separable 2D Gaussian blur with edge-clamp padding for CPU `U8` or `F32` buffers (`[H, W]` or `[H, W, C]`). When `sigma` is `0`, validates the input and forwards the packet zero-copy.

| Option | Type | Default | Behavior |
| --- | --- | --- | --- |
| `sigma` | number | `0.0` | Non-negative finite standard deviation in pixels. |
| `kernel_radius` | integer | `0` | Non-negative half-kernel width (`0` uses `max(1, ceil(3 * sigma))`). |

Output: contiguous buffer matching input `ndim`, `shape`, and `dtype`. Counter: `gaussian_blur.images_processed`.

### `AlphaCompose`

Composes an alpha matte into an RGBA cutout / silhouette or an RGB solid-background composite directly into a pooled destination buffer:

- **1-input mode (`[alpha]`)**: paints `fill_color` (default solid black `[0, 0, 0]`) with the input alpha mask.
- **2-input mode (`[image, alpha]`)**: takes foreground RGB from `image` (unless overridden by `fill_color`) and combines with `alpha`. When `image` is 4-channel RGBA and `preserve_input_alpha` is `true`, existing transparency is multiplied into the final alpha.

| Option | Type | Default | Behavior |
| --- | --- | --- | --- |
| `fill_color` | `[R, G, B]` | `[0, 0, 0]` (1-input) / none (2-input) | Integer RGB channels in `[0, 255]` for solid foreground fill. |
| `background_color` | `[R, G, B]` | unset | Integer RGB background; emits `U8 [H, W, 3]` RGB composite instead of `U8 [H, W, 4]` RGBA. |
| `invert` | bool | `false` | Invert alpha (`1 - alpha`) before thresholding and compositing. |
| `threshold` | number | unset | Optional finite threshold in `[0.0, 1.0]` for hard binarization. |
| `preserve_input_alpha` | bool | `true` | Multiply existing alpha channel of 4-channel RGBA input images. |
| `premultiply` | bool | `false` | Emit premultiplied RGB in RGBA output mode. |
| `auto_resize_mask` | bool | `true` | Bilinearly resize `alpha` to match `image` in 2-input mode. |

Counter: `alpha_compose.images_processed`.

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

1. `image_kernel_test` — `lmflow::KernelRunner` and end-to-end `LMFlowGraph` tests for `LetterboxResize`, `ImageToTensor`, `GuidedFilter` (including full 3×3 RGB covariance accuracy on correlated edges, grayscale, subsampling, and auto-resize), `GaussianBlur`, `AlphaCompose` (1-input silhouette, 2-input cutout, RGBA alpha preservation, solid background compositing), metadata forwarding, `Graph::reset()` counter integrity, and strict validation.
2. `image_cli_smoke` — verifies `lmflow kernels --json --contracts` for all five kernels, runs both `examples/pipeline.yaml` and `examples/silhouette_postprocess.yaml`, and verifies decoded RGB/RGBA PNG pixels, counters, trace, and diagnostic outputs.

## Run the sample graphs

```bash
export LMFLOW_KERNEL_PATH="$PWD/build-image"

/path/to/lmflow-sdk/bin/lmflow kernels --json --contracts

# 1. LetterboxResize + ImageToTensor preprocessing graph
/path/to/lmflow-sdk/bin/lmflow run plugins/lmflow-image/examples/pipeline.yaml \
  --trace build-image/pipeline.trace.json \
  --diag-dot build-image/pipeline.diag.dot \
  -- \
  input_pattern="$PWD/plugins/lmflow-image/examples/frames/frame_%04d.png" \
  output_pattern="$PWD/build-image/output/frame_%04d.png"

# 2. GuidedFilter + GaussianBlur + AlphaCompose silhouette post-processing graph
/path/to/lmflow-sdk/bin/lmflow run plugins/lmflow-image/examples/silhouette_postprocess.yaml \
  -- \
  guide_path=/path/to/photo.png \
  mask_path=/path/to/coarse_mask.png \
  output_path=build-image/silhouette.png
```

## Project layout

| Path | Purpose |
| --- | --- |
| [`CMakeLists.txt`](CMakeLists.txt) | `find_package(lmflow)` + `lmflow_add_plugin()` + CTest wiring |
| [`plugin.yaml`](plugin.yaml) | ABI versions, kernel contracts, options, metadata, and counters |
| [`src/image_kernel.hpp`](src/image_kernel.hpp) | `LetterboxResize`, `ImageToTensor`, and shared buffer/JSON helpers |
| [`src/matting_kernels.hpp`](src/matting_kernels.hpp) | `GuidedFilter`, `GaussianBlur`, and `AlphaCompose` implementations |
| [`src/plugin.cc`](src/plugin.cc) | Plugin registration and required ABI entry points |
| [`tests/image_kernel_test.cc`](tests/image_kernel_test.cc) | `KernelRunner` and `Graph` unit/integration tests |
| [`tests/cli_smoke.py`](tests/cli_smoke.py) | CLI contract and end-to-end RGB/RGBA PNG pipeline smoke tests |
| [`examples/pipeline.yaml`](examples/pipeline.yaml) | Runnable read → resize → tensor graph |
| [`examples/silhouette_postprocess.yaml`](examples/silhouette_postprocess.yaml) | Runnable read → guided filter → feather → RGBA silhouette graph |

## License

Apache-2.0 — see the repository root [`LICENSE`](../../LICENSE).
