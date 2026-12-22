#!/usr/bin/env python3
import binascii
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import zlib


def run(cli, plugin_dir, *args):
    env = dict(os.environ, LMFLOW_KERNEL_PATH=plugin_dir)
    completed = subprocess.run(
        [cli, *args], env=env, check=False, text=True, capture_output=True
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"command failed ({completed.returncode}): {completed.args}\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    return completed.stdout


def png_chunk(kind, data):
    return (
        struct.pack(">I", len(data))
        + kind
        + data
        + struct.pack(">I", binascii.crc32(kind + data) & 0xFFFFFFFF)
    )


def write_png(path, width, height, pixels):
    scanlines = b"".join(
        b"\x00" + pixels[y * width * 3 : (y + 1) * width * 3]
        for y in range(height)
    )
    data = (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + png_chunk(b"IDAT", zlib.compress(scanlines))
        + png_chunk(b"IEND", b"")
    )
    path.write_bytes(data)


def png_size(path):
    header = path.read_bytes()[:24]
    assert header[:8] == b"\x89PNG\r\n\x1a\n", path
    return struct.unpack(">II", header[16:24])


def main():
    cli, plugin_dir, pipeline = sys.argv[1:4]
    contracts = json.loads(run(cli, plugin_dir, "kernels", "--json", "--contracts"))
    by_name = {kernel["name"]: kernel for kernel in contracts["kernels"]}
    for name in ("LetterboxResize", "ImageToTensor"):
        contract = by_name[name]["contract"]
        assert contract["status"] == "declared", contract
        assert [port["type"] for port in contract["inputs"]] == ["Buffer"], contract
        assert [port["type"] for port in contract["outputs"]] == ["Buffer"], contract

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        first = bytes(
            value
            for y in range(2)
            for x in range(4)
            for value in (x * 40, y * 80, (x + y) * 30)
        )
        second = bytes(
            value
            for y in range(4)
            for x in range(2)
            for value in (x * 100, y * 40, (x + 2 * y) * 20)
        )
        write_png(root / "in_0000.png", 4, 2, first)
        write_png(root / "in_0001.png", 2, 4, second)
        params = [
            f"input_pattern={root / 'in_%04d.png'}",
            f"output_pattern={root / 'out_%04d.png'}",
        ]
        run(cli, plugin_dir, "check-config", pipeline, "--json", "--", *params)
        result = json.loads(
            run(
                cli,
                plugin_dir,
                "run",
                pipeline,
                "--json",
                "--trace",
                str(root / "trace.json"),
                "--diag-dot",
                str(root / "diag.dot"),
                "--",
                *params,
            )
        )
        assert result["ok"] is True, result
        for index in range(2):
            assert png_size(root / f"out_{index:04d}.png") == (4, 4)
        assert (root / "trace.json").stat().st_size > 0
        assert (root / "diag.dot").stat().st_size > 0

    print("image_cli_smoke: OK")


if __name__ == "__main__":
    main()
