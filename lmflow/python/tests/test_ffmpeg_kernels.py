"""End-to-end tests for the optional FFmpeg audio/video kernel plugins.

Desktop wheels (Linux/macOS/Windows) load compatible FFmpeg 7.x shared
libraries from the host at import time without bundling FFmpeg binaries.
Missing or incompatible FFmpeg only skips the media codec tests; base kernels
remain usable everywhere.
"""

import glob
import os
import subprocess
import sys
import unittest

try:
    import numpy as np
except ImportError:
    np = None

import lmflow


@unittest.skipUnless(lmflow.has_ffmpeg_kernels(), "extension has no FFmpeg kernels")
@unittest.skipUnless(np is not None, "numpy is required for media tests")
class TestFfmpegKernels(unittest.TestCase):
    def test_audio_mp3_roundtrip(self):
        sample_rate = 8000
        frames = 2400
        t = np.arange(frames, dtype=np.float64) / sample_rate
        pcm = (0.25 * np.sin(2.0 * np.pi * 440.0 * t))[:, None].astype(np.float32)

        packet = lmflow.Packet.from_numpy(pcm, ts=0)
        packet.set_metadata("audio.sample_rate", sample_rate)
        packet.set_metadata("audio.channels", 1)
        packet.set_metadata("audio.sample_format", "f32")

        encoder = lmflow.KernelRunner("AudioEncode", options={"format": "mp3"})
        encoder.begin_run()
        try:
            encoder.add_input(0, packet, ts=0)
            encoder.process(0)
        finally:
            encoder.end_run()
        encoded = encoder.try_next()
        self.assertIsNotNone(encoded)
        compressed = encoded.as_bytes()
        self.assertTrue(compressed.startswith(b"ID3") or
                        (len(compressed) >= 2 and compressed[0] == 0xFF and
                         compressed[1] & 0xE0 == 0xE0))

        decoder = lmflow.KernelRunner("AudioDecode", options={"format": "mp3"})
        decoder.begin_run()
        try:
            decoder.add_input(0, compressed, ts=0)
            decoder.process(0)
        finally:
            decoder.end_run()
        decoded = []
        while True:
            output = decoder.try_next()
            if output is None:
                break
            decoded.append(output.as_numpy())

        self.assertTrue(decoded)
        result = np.concatenate(decoded, axis=0)
        self.assertEqual(result.dtype, np.float32)
        self.assertEqual(result.shape[1], 1)
        self.assertGreaterEqual(len(result), frames - 2000)
        self.assertLessEqual(len(result), frames + 2000)
        self.assertAlmostEqual(float(np.sqrt(np.mean(result ** 2))),
                               0.25 / np.sqrt(2.0), delta=0.03)

    def test_video_h264_and_h265_roundtrip(self):
        height, width, count = 24, 32, 6
        frames = [np.full((height, width, 3), frame * 30, dtype=np.uint8)
                  for frame in range(count)]

        for codec in ("h264", "h265"):
            with self.subTest(codec=codec):
                encoder = lmflow.KernelRunner("VideoEncode", options={"format": codec})
                encoder.begin_run()
                try:
                    for ts, frame in enumerate(frames):
                        packet = lmflow.Packet.from_numpy(frame, ts=ts)
                        packet.set_metadata("video.width", width)
                        packet.set_metadata("video.height", height)
                        packet.set_metadata("video.fps_num", 6)
                        packet.set_metadata("video.fps_den", 1)
                        packet.set_metadata("video.pixel_format", "rgb24")
                        encoder.add_input(0, packet, ts=ts)
                        encoder.process(ts)
                finally:
                    encoder.end_run()
                encoded = encoder.try_next()
                self.assertIsNotNone(encoded)
                compressed = encoded.as_bytes()
                self.assertGreater(len(compressed), 16)
                self.assertIn(b"ftyp", compressed[:32])

                decoder = lmflow.KernelRunner("VideoDecode", options={"format": codec})
                decoder.begin_run()
                try:
                    decoder.add_input(0, compressed, ts=0)
                    decoder.process(0)
                finally:
                    decoder.end_run()
                decoded = []
                while True:
                    output = decoder.try_next()
                    if output is None:
                        break
                    decoded.append(output.as_numpy())

                self.assertEqual(len(decoded), count)
                for frame, result in zip(frames, decoded):
                    self.assertEqual(result.dtype, np.uint8)
                    self.assertEqual(result.shape, frame.shape)
                    self.assertLess(float(np.mean(np.abs(
                        result.astype(np.int16) - frame.astype(np.int16)))), 8.0)


class TestFfmpegRuntimeContract(unittest.TestCase):
    def test_disable_env_keeps_base_package_usable(self):
        env = os.environ.copy()
        env["LMFLOW_DISABLE_FFMPEG_KERNELS"] = "1"
        script = (
            "import lmflow\n"
            "assert not lmflow.has_ffmpeg_kernels(), lmflow.has_ffmpeg_kernels()\n"
            "err = lmflow.ffmpeg_kernel_load_error()\n"
            "assert 'LMFLOW_DISABLE_FFMPEG_KERNELS' in err, err\n"
            "with lmflow.KernelRunner('ScaleKernel', 1, 1, options={'factor': 2}) as r:\n"
            "    r.initialize()\n"
            "    r.begin_run()\n"
            "    r.add_input(0, 3)\n"
            "    r.process(0)\n"
            "    out = r.try_next(0)\n"
            "    assert out is not None and out.as_int() == 6, out\n"
            "    r.end_run(lmflow.TerminationKind.NORMAL)\n"
            "    r.shutdown()\n"
        )
        res = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, f"stdout={res.stdout!r} stderr={res.stderr!r}")

    @unittest.skipUnless(sys.platform == "win32", "Windows FFmpeg DLL search-path contract")
    def test_windows_missing_ffmpeg_dlls_degrade_gracefully(self):
        pkg_dir = os.path.dirname(os.path.abspath(lmflow.__file__))
        audio_plugin = os.path.join(pkg_dir, "kernels", "lmflow_ffmpeg_audio_plugin.dll")
        if not os.path.isfile(audio_plugin):
            self.skipTest("wheel was built without optional Windows FFmpeg plugins")

        env = os.environ.copy()
        env.pop("LMFLOW_FFMPEG_LIBRARY_DIR", None)
        env.pop("LMFLOW_DISABLE_FFMPEG_KERNELS", None)
        path_entries = env.get("PATH", "").split(os.pathsep)
        filtered = []
        for entry in path_entries:
            if not entry:
                continue
            if glob.glob(os.path.join(entry, "avutil-*.dll")):
                continue
            filtered.append(entry)
        env["PATH"] = os.pathsep.join(filtered)

        script = (
            "import lmflow\n"
            "assert not lmflow.has_ffmpeg_kernels(), 'expected FFmpeg absent'\n"
            "err = lmflow.ffmpeg_kernel_load_error()\n"
            "assert 'avutil-' in err, f'unexpected error: {err}'\n"
            "with lmflow.KernelRunner('ScaleKernel', 1, 1, options={'factor': 3}) as r:\n"
            "    r.initialize()\n"
            "    r.begin_run()\n"
            "    r.add_input(0, 4)\n"
            "    r.process(0)\n"
            "    out = r.try_next(0)\n"
            "    assert out is not None and out.as_int() == 12, out\n"
            "    r.end_run(lmflow.TerminationKind.NORMAL)\n"
            "    r.shutdown()\n"
        )
        res = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, f"stdout={res.stdout!r} stderr={res.stderr!r}")


if __name__ == "__main__":
    unittest.main()
