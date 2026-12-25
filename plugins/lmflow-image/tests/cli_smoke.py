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


def write_png(path, width, height, pixels, channels=3):
    color_type = {1: 0, 3: 2, 4: 6}[channels]
    row_bytes = width * channels
    scanlines = b"".join(
        b"\x00" + pixels[y * row_bytes : (y + 1) * row_bytes]
        for y in range(height)
    )
    data = (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0))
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


def read_png(path, expected_channels=3):
    expected_color_type = {1: 0, 3: 2, 4: 6}[expected_channels]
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
            assert bit_depth == 8 and color_type == expected_color_type, (
                bit_depth,
                color_type,
                expected_color_type,
            )
        elif kind == b"IDAT":
            idat.extend(chunk)
        elif kind == b"IEND":
            break
    decompressed = zlib.decompress(bytes(idat))
    bpp = expected_channels
    stride = width * bpp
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
    cli, plugin_dir, pipeline, silhouette_pipeline = sys.argv[1:5]
    contracts = json.loads(run(cli, plugin_dir, "kernels", "--json", "--contracts"))
    by_name = {kernel["name"]: kernel for kernel in contracts["kernels"]}

    for name, expected_inputs in (
        ("LetterboxResize", ["Buffer"]),
        ("ImageToTensor", ["Buffer"]),
        ("GuidedFilter", ["Buffer", "Buffer"]),
        ("GaussianBlur", ["Buffer"]),
    ):
        contract = by_name[name]["contract"]
        assert contract["status"] == "declared", (name, contract)
        assert [port["type"] for port in contract["inputs"]] == expected_inputs, (name, contract)
        assert [port["type"] for port in contract["outputs"]] == ["Buffer"], (name, contract)

    ac_contract = by_name["AlphaCompose"]["contract"]
    assert ac_contract["status"] in ("declared", "dynamic"), ac_contract
    assert ac_contract["status"] != "error", ac_contract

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
        write_png(root / "in_0000.png", 4, 2, first, channels=3)
        write_png(root / "in_0001.png", 2, 4, second, channels=3)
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
        w0, h0, px0 = read_png(root / "out_0000.png", expected_channels=3)
        assert (w0, h0) == (4, 4), (w0, h0)
        assert px0[: 4 * 3] == bytes(4 * 3), "top pad row should be 0"
        assert px0[3 * 4 * 3 :] == bytes(4 * 3), "bottom pad row should be 0"
        assert px0[4 * 3 : 3 * 4 * 3] == first, "interior RGB pixels must match input without R/B swap"

        w1, h1, px1 = read_png(root / "out_0001.png", expected_channels=3)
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

        # Smoke-test the silhouette post-processing graph (GuidedFilter -> GaussianBlur -> AlphaCompose -> RGBA PNG).
        gw, gh = 16, 12
        guide_bytes = bytearray(gw * gh * 3)
        mask_bytes = bytearray(gw * gh)
        for y in range(gh):
            for x in range(gw):
                fg = 1 if x >= gw // 2 else 0
                idx = (y * gw + x) * 3
                guide_bytes[idx] = 230 if fg else 20
                guide_bytes[idx + 1] = 190 if fg else 30
                guide_bytes[idx + 2] = 150 if fg else 40
                mask_bytes[y * gw + x] = 255 if fg else 0
        guide_path = root / "guide.png"
        mask_path = root / "mask.png"
        out_rgba_path = root / "silhouette.png"
        write_png(guide_path, gw, gh, bytes(guide_bytes), channels=3)
        write_png(mask_path, gw, gh, bytes(mask_bytes), channels=1)

        sil_params = [
            f"guide_path={guide_path}",
            f"mask_path={mask_path}",
            f"output_path={out_rgba_path}",
        ]
        run(cli, plugin_dir, "check-config", silhouette_pipeline, "--json", "--", *sil_params)
        sil_result = json.loads(
            run(cli, plugin_dir, "run", silhouette_pipeline, "--json", "--", *sil_params)
        )
        assert sil_result["ok"] is True, sil_result
        sw, sh, rgba = read_png(out_rgba_path, expected_channels=4)
        assert (sw, sh) == (gw, gh), (sw, sh)
        # Solid black RGB everywhere; transparent on left edge, opaque on right edge.
        for y in range(gh):
            for x in range(gw):
                off = (y * gw + x) * 4
                assert rgba[off : off + 3] == b"\x00\x00\x00", (x, y, list(rgba[off : off + 4]))
        assert rgba[(6 * gw + 1) * 4 + 3] < 20
        assert rgba[(6 * gw + gw - 2) * 4 + 3] > 235

        sil_counters = sil_result["counters"]
        assert sil_counters["guided_filter.images_processed"] == 1, sil_counters
        assert sil_counters["gaussian_blur.images_processed"] == 1, sil_counters
        assert sil_counters["alpha_compose.images_processed"] == 1, sil_counters

    print("image_cli_smoke: OK")


if __name__ == "__main__":
    main()
