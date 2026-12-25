#!/usr/bin/env python3
"""Run the human-photo -> black-silhouette LMFlow graph."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lmflow
import numpy as np
from PIL import Image, ImageOps

# Importing this module registers the three Python kernels with LMFlow.
import human_silhouette  # noqa: F401


def _quoted(value: str) -> str:
    return json.dumps(value)


def build_config(
    *,
    backend: str,
    model: str,
    provider: str,
    alpha_matting: bool,
    foreground_threshold: int,
    background_threshold: int,
    erode_size: int,
    guided_radius: int,
    guided_eps: float,
    feather_radius: float,
) -> str:
    """Build the SDK-driven graph; Python kernels stay on the host executor."""
    return f"""
executors:
  - name: host
    type: DelegatingExecutor

nodes:
  - name: matting
    kernel: HumanMattingKernel
    executor: host
    input_ports: [image]
    output_ports: [alpha]
    options:
      backend: {_quoted(backend)}
      model: {_quoted(model)}
      provider: {_quoted(provider)}
      alpha_matting: {str(alpha_matting).lower()}
      foreground_threshold: {foreground_threshold}
      background_threshold: {background_threshold}
      erode_size: {erode_size}

  - name: refine
    kernel: MaskRefineKernel
    executor: host
    input_ports: [image, alpha]
    output_ports: [refined_alpha]
    options:
      guided_radius: {guided_radius}
      guided_eps: {guided_eps}
      feather_radius: {feather_radius}

  - name: black
    kernel: BlackSilhouetteKernel
    executor: host
    input_ports: [refined_alpha]
    output_ports: [rgba]

input_ports: [image]
output_ports: [rgba]
"""


def run_pipeline(
    input_path: str | Path,
    output_path: str | Path,
    *,
    backend: str = "rembg",
    model: str = "u2net_human_seg",
    provider: str = "CPUExecutionProvider",
    alpha_matting: bool = True,
    foreground_threshold: int = 240,
    background_threshold: int = 10,
    erode_size: int = 10,
    guided_radius: int = 4,
    guided_eps: float = 1e-3,
    feather_radius: float = 0.5,
    timeout: float = 300.0,
) -> np.ndarray:
    """Process one image and return the RGBA uint8 result."""
    with Image.open(input_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    image_u8 = np.asarray(image, dtype=np.uint8)

    config = build_config(
        backend=backend,
        model=model,
        provider=provider,
        alpha_matting=alpha_matting,
        foreground_threshold=foreground_threshold,
        background_threshold=background_threshold,
        erode_size=erode_size,
        guided_radius=guided_radius,
        guided_eps=guided_eps,
        feather_radius=feather_radius,
    )

    with lmflow.Graph.from_yaml(config) as graph:
        poller = graph.add_poller("rgba")
        graph.start()

        packet, destination = graph.new_buffer(image_u8.shape, image_u8.dtype)
        np.copyto(destination, image_u8)
        graph.input("image").send(packet, ts=0)

        output = poller.next(timeout=timeout)
        if output is None:
            detail = graph.last_error() or "no output packet"
            raise RuntimeError(f"LMFlow graph produced no output: {detail}")
        rgba = output.as_numpy().copy()

        graph.close_all_inputs()
        graph.wait_done(timeout=timeout)

    if rgba.dtype != np.uint8 or rgba.ndim != 3 or rgba.shape[2] != 4:
        raise RuntimeError(f"unexpected graph output: dtype={rgba.dtype}, shape={rgba.shape}")
    if rgba.shape[:2] != image_u8.shape[:2]:
        raise RuntimeError(
            f"output size changed: {rgba.shape[:2]} vs {image_u8.shape[:2]}"
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba).save(output_path, format="PNG")
    return rgba


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Turn a human photo into a transparent pure-black silhouette PNG."
    )
    parser.add_argument("input", help="input human photo")
    parser.add_argument("output", help="output RGBA PNG")
    parser.add_argument(
        "--backend",
        choices=("rembg", "fake"),
        default="rembg",
        help="matting backend; 'fake' is deterministic and only for tests",
    )
    parser.add_argument("--model", default="u2net_human_seg")
    parser.add_argument("--provider", default="CPUExecutionProvider")
    parser.add_argument("--no-alpha-matting", action="store_true")
    parser.add_argument("--foreground-threshold", type=int, default=240)
    parser.add_argument("--background-threshold", type=int, default=10)
    parser.add_argument("--erode-size", type=int, default=10)
    parser.add_argument("--guided-radius", type=int, default=4)
    parser.add_argument("--guided-eps", type=float, default=1e-3)
    parser.add_argument("--feather-radius", type=float, default=0.5)
    parser.add_argument("--timeout", type=float, default=300.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        rgba = run_pipeline(
            args.input,
            args.output,
            backend=args.backend,
            model=args.model,
            provider=args.provider,
            alpha_matting=not args.no_alpha_matting,
            foreground_threshold=args.foreground_threshold,
            background_threshold=args.background_threshold,
            erode_size=args.erode_size,
            guided_radius=args.guided_radius,
            guided_eps=args.guided_eps,
            feather_radius=args.feather_radius,
            timeout=args.timeout,
        )
    except Exception as exc:
        raise SystemExit(f"error: {exc}") from exc
    print(f"wrote {args.output} shape={rgba.shape} dtype={rgba.dtype}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
