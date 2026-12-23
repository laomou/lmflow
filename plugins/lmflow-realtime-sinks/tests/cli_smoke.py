#!/usr/bin/env python3
"""End-to-end CLI smoke test for plugins/lmflow-realtime-sinks."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 4:
        print(f"usage: {sys.argv[0]} <lmflow-cli> <plugin-dir> <example-yaml>", file=sys.stderr)
        return 2

    cli, plugin_dir, example_yaml = sys.argv[1:4]
    env = os.environ.copy()
    env["LMFLOW_KERNEL_PATH"] = plugin_dir

    contracts = subprocess.run(
        [cli, "kernels", "--contracts"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    for expected in (
        "AudioPlaybackSink",
        "AudioCaptureSource",
        "MjpegHttpSink",
        "SyntheticVideoSource",
    ):
        assert expected in contracts.stdout, f"missing kernel {expected} in:\n{contracts.stdout}"

    with tempfile.TemporaryDirectory(prefix="lmflow_rt_smoke_") as td:
        snap = Path(td) / "snapshot.jpg"
        wav = Path(td) / "out.wav"
        run = subprocess.run(
            [
                cli,
                "run",
                example_yaml,
                "--",
                "mjpeg_port=0",
                f"snapshot_path={snap}",
                f"output_wav={wav}",
                "audio_backend=wav",
                "max_frames=8",
                "max_audio_chunks=5",
                "realtime_pace=false",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert snap.is_file() and snap.stat().st_size > 200, (
            f"missing/empty JPEG snapshot: {snap}\nstdout={run.stdout}\nstderr={run.stderr}"
        )
        jpg = snap.read_bytes()
        assert jpg[:2] == b"\xff\xd8", "snapshot is not a valid JPEG (missing SOI)"
        assert wav.is_file() and wav.stat().st_size > 44, f"missing/empty WAV: {wav}"
        wav_bytes = wav.read_bytes()
        assert wav_bytes[:4] == b"RIFF" and wav_bytes[8:12] == b"WAVE", "invalid WAV header"

    print("realtime_sinks_cli_smoke: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
