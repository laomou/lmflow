# Human silhouette with LMFlow

Convert one human photo into a transparent PNG whose visible pixels are pure
black.  The pipeline keeps the matting model's soft Alpha, refines it against
the original RGB image with a guided filter, applies a very light feather, and
then writes:

```text
RGBA = (0, 0, 0, Alpha)
```

No threshold is applied, so hair and other soft boundaries remain natural.

## Graph

```text
RGB U8 [H,W,3] ──► HumanMattingKernel ──► Alpha U8 [H,W]
       │                                      │
       └────────► MaskRefineKernel ◄───────────┘
                              │
                              ▼
                    Refined Alpha U8 [H,W]
                              │
                              ▼
                  BlackSilhouetteKernel
                              │
                              ▼
                     RGBA U8 [H,W,4]
```

The three Python kernels run on LMFlow's `DelegatingExecutor`.  The example is
SDK-driven through `lmflow.Graph.from_yaml()`; it does not require the C++
image plugin or the LMFlow CLI.

## Install

From the repository root:

```bash
python3 -m venv .venv-human-silhouette
source .venv-human-silhouette/bin/activate
pip install -r lmflow/examples/python/human_silhouette/requirements.txt

# Use the native LMFlow Python extension from this checkout.
export PYTHONPATH="$PWD/lmflow/python:$PYTHONPATH"
```

The first real run downloads the selected ONNX model automatically. With current
`rembg` versions the default cache is `~/.rembg/models/<model-name>/`; set
`U2NET_HOME` to use a shared or pre-seeded model directory.

## Run

```bash
python lmflow/examples/python/human_silhouette/run.py \
  input.jpg output.png
```

Useful options:

```bash
# Faster/lower-quality model
python lmflow/examples/python/human_silhouette/run.py \
  input.jpg output.png --model u2netp

# Keep the model's raw soft Alpha instead of rembg alpha matting
python lmflow/examples/python/human_silhouette/run.py \
  input.jpg output.png --no-alpha-matting

# Deterministic pipeline smoke test without downloading a model
python lmflow/examples/python/human_silhouette/run.py \
  input.jpg output.png --backend fake
```

Default refinement values are `guided_radius=4`, `guided_eps=0.001`, and
`feather_radius=0.5`.  Increase the feather radius only if the edge still looks
too crisp; do not replace the soft Alpha with a binary threshold.

## Test

```bash
python -m unittest discover -s lmflow/examples/python/human_silhouette -v
```

The tests use a deterministic fake matting backend and do not download a model.
