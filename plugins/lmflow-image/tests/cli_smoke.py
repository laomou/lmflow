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


def paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def read_rgb_png(path):
    raw = path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n", path
    pos = 8
    width = height = 0
    idat = bytearray()
    while pos < len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        kind = raw[pos + 4 : pos + 8]
        chunk = raw[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if kind == b"IHDR":
            width, height, bit_depth, color_type = struct.unpack(">IIBB", chunk[:10])
            assert bit_depth == 8 and color_type == 2, (bit_depth, color_type)
        elif kind == b"IDAT":
            idat.extend(chunk)
        elif kind == b"IEND":
            break
    decompressed = zlib.decompress(bytes(idat))
    stride = width * 3
    bpp = 3
    out = bytearray(height * stride)
    prev = bytes(stride)
    for y in range(height):
        row_start = y * (stride + 1)
        filt = decompressed[row_start]
        src = decompressed[row_start + 1 : row_start + 1 + stride]
        recon = bytearray(stride)
        for i in range(stride):
            a = recon[i - bpp] if i >= bpp else 0
            b = prev[i]
            c = prev[i - bpp] if i >= bpp else 0
            if filt == 0:
                val = src[i]
            elif filt == 1:
                val = (src[i] + a) & 0xFF
            elif filt == 2:
                val = (src[i] + b) & 0xFF
            elif filt == 3:
                val = (src[i] + ((a + b) >> 1)) & 0xFF
            elif filt == 4:
                val = (src[i] + paeth(a, b, c)) & 0xFF
            else:
                raise AssertionError(f"unsupported PNG filter {filt}")
            recon[i] = val
        out[y * stride : (y + 1) * stride] = recon
        prev = recon
    return width, height, bytes(out)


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

        # Verify output PNG dimensions, zero padding, and exact RGB channel order (no R/B swap).
        w0, h0, px0 = read_rgb_png(root / "out_0000.png")
        assert (w0, h0) == (4, 4), (w0, h0)
        assert px0[: 4 * 3] == bytes(4 * 3), "top pad row should be 0"
        assert px0[3 * 4 * 3 :] == bytes(4 * 3), "bottom pad row should be 0"
        assert px0[4 * 3 : 3 * 4 * 3] == first, "interior RGB pixels must match input without R/B swap"

        w1, h1, px1 = read_rgb_png(root / "out_0001.png")
        assert (w1, h1) == (4, 4), (w1, h1)
        for y in range(4):
            row = px1[y * 12 : (y + 1) * 12]
            assert row[:3] == b"\x00\x00\x00" and row[9:12] == b"\x00\x00\x00", (y, row)
            assert row[3:9] == second[y * 6 : (y + 1) * 6], (y, list(row[3:9]), list(second[y * 6 : (y + 1) * 6]))

        counters = result["counters"]
        assert counters["letterbox.images_processed"] == 2, counters
        assert counters["image_to_tensor.images_processed"] == 2, counters
        assert "images_processed" not in counters, counters
        assert (root / "trace.json").stat().st_size > 0
        assert (root / "diag.dot").stat().st_size > 0

    print("image_cli_smoke: OK")


if __name__ == "__main__":
    main()
