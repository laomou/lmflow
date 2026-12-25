#!/usr/bin/env python3
"""Deterministic tests for the human silhouette example (no model download)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import lmflow
import numpy as np
from PIL import Image

import human_silhouette as hs
from run import run_pipeline


class HumanSilhouetteTests(unittest.TestCase):
    def test_guided_filter_keeps_constant_alpha(self) -> None:
        rng = np.random.default_rng(7)
        guide = rng.integers(0, 256, size=(24, 31, 3), dtype=np.uint8)
        alpha = np.full((24, 31), 117, dtype=np.uint8)
        filtered = hs.guided_filter(guide, alpha, radius=3, eps=1e-3)
        self.assertLessEqual(float(np.max(np.abs(filtered * 255.0 - 117.0))), 1.0)

    def test_refine_preserves_soft_transition(self) -> None:
        guide = np.full((32, 48, 3), 180, dtype=np.uint8)
        alpha = hs._fake_human_alpha((32, 48))
        refined = hs.refine_alpha(
            guide,
            alpha,
            guided_radius=2,
            guided_eps=1e-3,
            feather_radius=0.0,
        )
        self.assertEqual(refined.shape, (32, 48))
        self.assertEqual(int(refined.min()), 0)
        self.assertEqual(int(refined.max()), 255)
        self.assertTrue(np.any((refined > 0) & (refined < 255)))

    def test_fake_matting_kernel_emits_soft_alpha(self) -> None:
        image = np.zeros((40, 36, 3), dtype=np.uint8)
        with lmflow.KernelRunner(
            "HumanMattingKernel",
            options={"backend": "fake"},
        ) as runner:
            runner.add_input(0, image, ts=3)
            runner.process(3)
            packet = runner.try_next()
            self.assertIsNotNone(packet)
            alpha = packet.as_numpy()
            self.assertEqual(alpha.shape, (40, 36))
            self.assertEqual(alpha.dtype, np.uint8)
            self.assertTrue(np.any((alpha > 0) & (alpha < 255)))
            runner.end_run()

    def test_refine_kernel_accepts_image_and_alpha(self) -> None:
        image = np.full((24, 30, 3), 128, dtype=np.uint8)
        alpha = hs._fake_human_alpha((24, 30))
        with lmflow.KernelRunner(
            "MaskRefineKernel",
            input_ports=2,
            output_ports=1,
            options={
                "guided_radius": 2,
                "guided_eps": 1e-3,
                "feather_radius": 0.0,
            },
        ) as runner:
            runner.add_input(0, image, ts=5)
            runner.add_input(1, alpha, ts=5)
            runner.process(5)
            packet = runner.try_next()
            self.assertIsNotNone(packet)
            refined = packet.as_numpy()
            self.assertEqual(refined.shape, alpha.shape)
            self.assertTrue(np.any((refined > 0) & (refined < 255)))
            runner.end_run()

    def test_black_kernel_sets_rgb_to_zero_and_keeps_alpha(self) -> None:
        alpha = np.array([[0, 32, 128, 255]], dtype=np.uint8)
        with lmflow.KernelRunner("BlackSilhouetteKernel") as runner:
            runner.add_input(0, alpha, ts=9)
            runner.process(9)
            packet = runner.try_next()
            self.assertIsNotNone(packet)
            rgba = packet.as_numpy()
            self.assertEqual(rgba.shape, (1, 4, 4))
            self.assertTrue(np.all(rgba[..., :3] == 0))
            np.testing.assert_array_equal(rgba[..., 3], alpha)
            runner.end_run()

    def test_graph_end_to_end_with_fake_backend(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.png"
            output = Path(directory) / "output.png"
            Image.fromarray(np.full((48, 40, 3), 200, dtype=np.uint8)).save(source)
            rgba = run_pipeline(
                source,
                output,
                backend="fake",
                guided_radius=2,
                feather_radius=0.0,
                timeout=30.0,
            )
            self.assertEqual(rgba.shape, (48, 40, 4))
            self.assertTrue(np.all(rgba[..., :3] == 0))
            self.assertTrue(np.any((rgba[..., 3] > 0) & (rgba[..., 3] < 255)))
            with Image.open(output) as saved:
                self.assertEqual(saved.mode, "RGBA")
                np.testing.assert_array_equal(np.asarray(saved), rgba)


if __name__ == "__main__":
    unittest.main()
