#!/usr/bin/env python3
"""LMFlow kernels for turning a human photo into a black RGBA silhouette.

Pipeline:
    RGB U8 [H, W, 3] -> HumanMattingKernel -> Alpha U8 [H, W]
    RGB + Alpha -> MaskRefineKernel -> Refined Alpha U8 [H, W]
    Refined Alpha -> BlackSilhouetteKernel -> RGBA U8 [H, W, 4]

The output is a transparent PNG whose visible pixels are pure black.  Edge
softness comes from the matting model's Alpha and is preserved by the guided
filter; this module never thresholds the mask.
"""

from __future__ import annotations

from typing import Any

import cv2
import lmflow
import numpy as np
from PIL import Image


# LMFlow built-in Buffer type id (lmflow/core/src/packet.rs: type_id::BUFFER).
BUFFER_TYPE_ID = 6


def _validate_rgb(image: Any) -> np.ndarray:
    array = np.asarray(image)
    if array.dtype != np.uint8:
        raise ValueError(f"expected RGB uint8 image, got dtype={array.dtype}")
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"expected RGB shape [H, W, 3], got {array.shape}")
    return array


def _validate_alpha(alpha: Any) -> np.ndarray:
    array = np.asarray(alpha)
    if array.dtype != np.uint8:
        raise ValueError(f"expected Alpha uint8 image, got dtype={array.dtype}")
    if array.ndim != 2:
        raise ValueError(f"expected Alpha shape [H, W], got {array.shape}")
    return array


def _box_filter(image: np.ndarray, radius: int) -> np.ndarray:
    """Normalized box filter with reflected borders."""
    if radius == 0:
        return image.astype(np.float32, copy=True)
    kernel = 2 * radius + 1
    return cv2.boxFilter(
        image,
        ddepth=-1,
        ksize=(kernel, kernel),
        normalize=True,
        borderType=cv2.BORDER_REFLECT,
    )


def guided_filter(
    guide_u8: np.ndarray,
    alpha_u8: np.ndarray,
    *,
    radius: int = 4,
    eps: float = 1e-3,
) -> np.ndarray:
    """Return a guided-filtered Alpha in floating point range [0, 1].

    ``guide_u8`` is the original RGB photo and ``alpha_u8`` is the matting
    model's mask.  Both arrays stay at the original resolution.  ``eps`` is
    expressed in normalized [0, 1] units.
    """
    guide = _validate_rgb(guide_u8)
    alpha = _validate_alpha(alpha_u8)
    if guide.shape[:2] != alpha.shape:
        raise ValueError(
            f"guide and Alpha size mismatch: {guide.shape[:2]} vs {alpha.shape}"
        )
    if radius < 0:
        raise ValueError(f"radius must be >= 0, got {radius}")
    if eps <= 0:
        raise ValueError(f"eps must be > 0, got {eps}")

    guide_f = guide.astype(np.float32) / 255.0
    alpha_f = alpha.astype(np.float32) / 255.0

    mean_i = _box_filter(guide_f, radius)
    mean_p = _box_filter(alpha_f, radius)
    corr_i = _box_filter(guide_f * guide_f, radius)
    corr_ip = _box_filter(guide_f * alpha_f[..., None], radius)

    var_i = np.maximum(corr_i - mean_i * mean_i, 0.0)
    cov_ip = corr_ip - mean_i * mean_p[..., None]
    a = cov_ip / (var_i + float(eps))
    b = mean_p - np.sum(a * mean_i, axis=2)

    filtered = np.sum(_box_filter(a, radius) * guide_f, axis=2)
    filtered += _box_filter(b, radius)
    return np.clip(filtered, 0.0, 1.0).astype(np.float32, copy=False)


def refine_alpha(
    guide_u8: np.ndarray,
    alpha_u8: np.ndarray,
    *,
    guided_radius: int = 4,
    guided_eps: float = 1e-3,
    feather_radius: float = 0.5,
) -> np.ndarray:
    """Guide and lightly feather a soft matte without binarizing it."""
    if feather_radius < 0:
        raise ValueError(f"feather_radius must be >= 0, got {feather_radius}")

    refined = guided_filter(
        guide_u8,
        alpha_u8,
        radius=guided_radius,
        eps=guided_eps,
    )
    if feather_radius > 0:
        refined = cv2.GaussianBlur(
            refined,
            ksize=(0, 0),
            sigmaX=float(feather_radius),
            borderType=cv2.BORDER_REFLECT,
        )
    refined = np.clip(refined, 0.0, 1.0)
    return np.rint(refined * 255.0).astype(np.uint8)


def compose_black_silhouette(alpha_u8: np.ndarray) -> np.ndarray:
    """Compose RGBA=(0, 0, 0, Alpha) at the input resolution."""
    alpha = _validate_alpha(alpha_u8)
    rgba = np.zeros((*alpha.shape, 4), dtype=np.uint8)
    rgba[..., 3] = alpha
    return rgba


def _fake_human_alpha(shape: tuple[int, int]) -> np.ndarray:
    """Deterministic soft silhouette used by tests and --backend fake."""
    height, width = shape
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cx = width * 0.5
    cy = height * 0.52
    rx = max(width * 0.24, 1.0)
    ry = max(height * 0.43, 1.0)
    distance = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    # A narrow transition band gives the test real semi-transparent pixels.
    alpha = np.clip((1.0 - distance) * 12.0, 0.0, 1.0)
    return np.rint(alpha * 255.0).astype(np.uint8)


@lmflow.kernel("HumanMattingKernel")
class HumanMattingKernel(lmflow.Kernel):
    """Run a rembg human matting model and emit its soft Alpha mask."""

    @staticmethod
    def get_contract(c: lmflow.Contract) -> None:
        c.input_set_type(0, BUFFER_TYPE_ID)
        c.output_set_type(0, BUFFER_TYPE_ID)

    def initialize(self, cc: lmflow.Context) -> None:
        self.backend = cc.option_str("backend", "rembg")
        self.model_name = cc.option_str("model", "u2net_human_seg")
        self.provider = cc.option_str("provider", "CPUExecutionProvider")
        self.alpha_matting = cc.option_bool("alpha_matting", True)
        self.foreground_threshold = cc.option_int("foreground_threshold", 240)
        self.background_threshold = cc.option_int("background_threshold", 10)
        self.erode_size = cc.option_int("erode_size", 10)
        self._session: Any = None

        if self.backend == "rembg":
            try:
                from rembg import new_session
            except ImportError as exc:
                raise RuntimeError(
                    "HumanMattingKernel backend 'rembg' needs rembg[cpu]; "
                    "install the example requirements first"
                ) from exc
            self._session = new_session(
                self.model_name,
                providers=[self.provider],
            )
        elif self.backend != "fake":
            raise ValueError(
                f"unknown matting backend {self.backend!r}; "
                "expected 'rembg' or 'fake'"
            )

    def process(self, cc: lmflow.Context) -> None:
        image = _validate_rgb(cc.input(0).as_numpy())

        if self.backend == "fake":
            alpha = _fake_human_alpha(image.shape[:2])
        else:
            from rembg import remove

            mask_image = remove(
                Image.fromarray(image),
                session=self._session,
                only_mask=True,
                alpha_matting=self.alpha_matting,
                alpha_matting_foreground_threshold=self.foreground_threshold,
                alpha_matting_background_threshold=self.background_threshold,
                alpha_matting_erode_size=self.erode_size,
            )
            if mask_image.size != (image.shape[1], image.shape[0]):
                mask_image = mask_image.resize(
                    (image.shape[1], image.shape[0]),
                    Image.Resampling.LANCZOS,
                )
            alpha = np.asarray(mask_image, dtype=np.uint8)
            alpha = _validate_alpha(alpha)

        packet, destination = cc.new_buffer(alpha.shape, np.uint8)
        np.copyto(destination, alpha)
        cc.emit(0, packet)
        cc.counter_add("images_processed", 1)


@lmflow.kernel("MaskRefineKernel")
class MaskRefineKernel(lmflow.Kernel):
    """Refine a soft Alpha using the original RGB guide and light feathering."""

    @staticmethod
    def get_contract(c: lmflow.Contract) -> None:
        c.input_set_type(0, BUFFER_TYPE_ID)
        c.input_set_type(1, BUFFER_TYPE_ID)
        c.output_set_type(0, BUFFER_TYPE_ID)

    def initialize(self, cc: lmflow.Context) -> None:
        self.guided_radius = cc.option_int("guided_radius", 4)
        self.guided_eps = cc.option_float("guided_eps", 1e-3)
        self.feather_radius = cc.option_float("feather_radius", 0.5)

    def process(self, cc: lmflow.Context) -> None:
        image = _validate_rgb(cc.input(0).as_numpy())
        alpha = _validate_alpha(cc.input(1).as_numpy())
        refined = refine_alpha(
            image,
            alpha,
            guided_radius=self.guided_radius,
            guided_eps=self.guided_eps,
            feather_radius=self.feather_radius,
        )
        packet, destination = cc.new_buffer(refined.shape, np.uint8)
        np.copyto(destination, refined)
        cc.emit(0, packet)
        cc.counter_add("images_processed", 1)


@lmflow.kernel("BlackSilhouetteKernel")
class BlackSilhouetteKernel(lmflow.Kernel):
    """Set foreground RGB to black and keep Alpha as the transparency channel."""

    @staticmethod
    def get_contract(c: lmflow.Contract) -> None:
        c.input_set_type(0, BUFFER_TYPE_ID)
        c.output_set_type(0, BUFFER_TYPE_ID)

    def process(self, cc: lmflow.Context) -> None:
        alpha = _validate_alpha(cc.input(0).as_numpy())
        rgba = compose_black_silhouette(alpha)
        packet, destination = cc.new_buffer(rgba.shape, np.uint8)
        np.copyto(destination, rgba)
        cc.emit(0, packet)
        cc.counter_add("images_processed", 1)
