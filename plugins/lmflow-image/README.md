# lmflow-image

In-repo C++17 LMFlow kernel plugin (`plugins/lmflow-image/`) for image preprocessing, unletterboxing, edge-aware alpha refinement, and alpha compositing. It builds via `find_package(lmflow CONFIG REQUIRED)` and `lmflow_add_plugin()` against an installed or prebuilt LMFlow `v0.5.1+` native SDK (Core ABI v6 / Plugin ABI v3) and has no OpenCV, Eigen, or other heavy runtime dependency.

All kernels validate their options and input payloads strictly (rejecting non-finite numbers, invalid array elements, out-of-range dimensions, and overflowing byte strides) and write outputs through LMFlow's pooled graph-buffer allocator.

## Kernels

### `LetterboxResize`

Preserves the input aspect ratio while resizing a CPU `U8 [H, W, C]` image to an exact output size. The image is scaled by `min(width / input_width, height / input_height)`, sampled with bilinear interpolation, and centered in a canvas filled with `pad_value`. Any remaining odd padding pixel is placed on the right and bottom.

| Option | Type | Default | Behavior |
| --- | --- | --- | --- |
| `width` | integer | required | Positive output width. |
| `height` | integer | required | Positive output height. |
| `pad_value` | integer | `0` | Canvas fill value in the inclusive range 0–255. |
| `emit_metadata` | bool | `true` | Attach original size, scale, and padding metadata to each output packet. |

Output: contiguous `U8 [height, width, C]`. Metadata: `orig_width`, `orig_height`, `scale`, `scaled_width`, `scaled_height`, `pad_left`, `pad_top`, `pad_right`, `pad_bottom` (plus forwarded upstream metadata). Counter: `letterbox.images_processed`.

### `Unletterbox`

Inverse of `LetterboxResize`: removes letterbox padding and resizes the active crop back to the original image dimensions for 2D/3D/4D CPU `U8`, `F32`, or `I32` images, masks, and dense model tensors (including strided/downsampled feature or segmentation mask outputs whose spatial size is a fraction of the letterbox canvas).

- **1-input mode (`[letterboxed]`)**: reads geometry from forwarded `LetterboxResize` packet metadata (or explicit `width`/`height` and `pad_*` options).
- **2-input mode (`[letterboxed, reference]`)**: accepts either the original un-letterboxed image as `reference` (using its dimensions and recomputing exact centered `LetterboxResize` padding even if intermediate nodes stripped metadata) or a letterboxed packet carrying metadata.

| Option | Type | Default | Behavior |
| --- | --- | --- | --- |
| `width`, `height` | integer | unset | Optional explicit positive output dimensions (must be set together). |
| `pad_left`, `pad_top`, `pad_right`, `pad_bottom` | integer | unset | Optional non-negative static padding overrides in pixels. |
| `layout` | string | `"auto"` | `auto`, `hw`, `hwc`, `chw`, `nchw`, or `nhwc` (case-insensitive). |
| `interpolation` | string | `"auto"` | `auto` (`nearest` for `I32`, `bilinear` for `U8`/`F32`), `bilinear`, or `nearest`. |
| `strip_metadata` | bool | `true` | Strip consumed letterbox geometry metadata keys while forwarding other metadata. |

Output: contiguous buffer preserving `ndim`, `layout`, `dtype`, batch, and channels with restored spatial size `[orig_height, orig_width]`. Counter: `unletterbox.images_processed`.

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

Composes an alpha matte into an RGBA cutout / silhouette, an RGB solid-background composite, or a 3-input foreground-over-background image composite (unlocking background replacement and portrait bokeh / background blur) directly into a pooled destination buffer:

- **1-input mode (`[alpha]`)**: paints `fill_color` (default solid black `[0, 0, 0]`) with the input alpha mask.
- **2-input mode (`[image, alpha]`)**: takes foreground RGB from `image` (unless overridden by `fill_color`) and combines with `alpha`. When `image` is 4-channel RGBA and `preserve_input_alpha` is `true`, existing transparency is multiplied into the final alpha.
- **3-input mode (`[foreground, alpha, background]`)**: composites `foreground` (or `fill_color`) over `background` (`U8 [Hb, Wb]` or `[Hb, Wb, 1|3|4]`). Mismatched background dimensions are fitted according to `background_fit`. Emits `U8 [H, W, 3]` RGB for opaque backgrounds (or when `background_color` is set / `preserve_input_alpha` is `false`), or `U8 [H, W, 4]` RGBA via Porter-Duff `source-over` when `background` is 4-channel RGBA and `preserve_input_alpha` is `true`.

| Option | Type | Default | Behavior |
| --- | --- | --- | --- |
| `fill_color` | `[R, G, B]` | `[0, 0, 0]` (1-in) / none (2/3-in) | Integer RGB channels in `[0, 255]` for solid foreground fill. |
| `background_color` | `[R, G, B]` | unset | Integer RGB solid background; emits `U8 [H, W, 3]` in 1/2-in mode, and fills `contain` borders / flattens RGBA backgrounds in 3-in mode. |
| `background_fit` | string | `"cover"` | 3-input background sizing when dimensions differ: `cover` (aspect-preserving fill + center crop), `stretch`, `contain` (letterbox), or `none` (strict exact match). |
| `invert` | bool | `false` | Invert alpha (`1 - alpha`) before thresholding and compositing. |
| `threshold` | number | unset | Optional finite threshold in `[0.0, 1.0]` for hard binarization. |
| `preserve_input_alpha` | bool | `true` | Multiply existing alpha channel of 4-channel RGBA foreground images and preserve 4-channel RGBA background transparency in 3-input mode. |
| `premultiply` | bool | `false` | Emit premultiplied RGB in RGBA output mode. |
| `auto_resize_mask` | bool | `true` | Bilinearly resize `alpha` to match foreground in 2/3-input modes. |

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

1. `image_kernel_test` — `lmflow::KernelRunner` and end-to-end `LMFlowGraph` tests for `LetterboxResize`, `Unletterbox` (1-input metadata, legacy metadata fallback, static options, 2-input reference image & metadata carrier, strided downsampled outputs, 2D/3D/4D layouts, U8/F32/I32 bilinear & nearest), `ImageToTensor`, `GuidedFilter`, `GaussianBlur`, `AlphaCompose` (1-input silhouette, 2-input cutout, 3-input background replacement across `cover`/`stretch`/`contain`/`none`, 3-input background blur graph, RGBA Porter-Duff `source-over`), metadata forwarding, `Graph::reset()` counter integrity, and strict validation.
2. `image_cli_smoke` — verifies `lmflow kernels --json --contracts` for all six kernels, runs `examples/pipeline.yaml`, `examples/silhouette_postprocess.yaml`, `examples/background_blur.yaml`, `examples/background_replace.yaml`, and a `LetterboxResize -> Unletterbox` roundtrip graph, verifying decoded RGB/RGBA PNG pixels, counters, trace, and diagnostic outputs.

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

# 3. Portrait background blur (bokeh) via GaussianBlur + 3-input AlphaCompose
/path/to/lmflow-sdk/bin/lmflow run plugins/lmflow-image/examples/background_blur.yaml \
  -- \
  image_path=/path/to/photo.png \
  mask_path=/path/to/coarse_mask.png \
  output_path=build-image/bokeh.png

# 4. Background replacement via 3-input AlphaCompose (background_fit: cover)
/path/to/lmflow-sdk/bin/lmflow run plugins/lmflow-image/examples/background_replace.yaml \
  -- \
  image_path=/path/to/photo.png \
  mask_path=/path/to/coarse_mask.png \
  background_path=/path/to/new_bg.png \
  output_path=build-image/replaced.png
```

## Project layout

| Path | Purpose |
| --- | --- |
| [`CMakeLists.txt`](CMakeLists.txt) | `find_package(lmflow)` + `lmflow_add_plugin()` + CTest wiring |
| [`plugin.yaml`](plugin.yaml) | ABI versions, kernel contracts, options, metadata, and counters |
| [`src/image_kernel.hpp`](src/image_kernel.hpp) | `LetterboxResize`, `Unletterbox`, `ImageToTensor`, and shared buffer/JSON helpers |
| [`src/matting_kernels.hpp`](src/matting_kernels.hpp) | `GuidedFilter`, `GaussianBlur`, and 1/2/3-input `AlphaCompose` implementations |
| [`src/plugin.cc`](src/plugin.cc) | Plugin registration and required ABI entry points |
| [`tests/image_kernel_test.cc`](tests/image_kernel_test.cc) | `KernelRunner` and `Graph` unit/integration tests |
| [`tests/cli_smoke.py`](tests/cli_smoke.py) | CLI contract and end-to-end RGB/RGBA PNG pipeline smoke tests |
| [`examples/pipeline.yaml`](examples/pipeline.yaml) | Runnable read → resize → tensor graph |
| [`examples/silhouette_postprocess.yaml`](examples/silhouette_postprocess.yaml) | Runnable read → guided filter → feather → RGBA silhouette graph |
| [`examples/background_blur.yaml`](examples/background_blur.yaml) | Runnable portrait background blur (bokeh) graph using 3-input `AlphaCompose` |
| [`examples/background_replace.yaml`](examples/background_replace.yaml) | Runnable background replacement graph using 3-input `AlphaCompose` |

## License

Apache-2.0 — see the repository root [`LICENSE`](../../LICENSE).
