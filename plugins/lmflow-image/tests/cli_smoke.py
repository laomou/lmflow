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
    cli, plugin_dir, pipeline, silhouette_pipeline, bg_blur_pipeline, bg_replace_pipeline = (
        sys.argv[1:7]
    )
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
    assert ac_contract["status"] == "dynamic", ac_contract
    assert ac_contract["inputs_dynamic"] is True, ac_contract
    assert ac_contract["inputs"][0]["type"] == "Buffer", ac_contract
    assert [port["type"] for port in ac_contract["outputs"]] == ["Buffer"], ac_contract

    unlb_contract = by_name["Unletterbox"]["contract"]
    assert unlb_contract["status"] == "dynamic", unlb_contract
    assert unlb_contract["inputs_dynamic"] is True, unlb_contract
    assert [port["type"] for port in unlb_contract["inputs"]] == ["Buffer", "Buffer"], unlb_contract
    assert unlb_contract["inputs"][0]["optional"] is False, unlb_contract
    assert unlb_contract["inputs"][1]["optional"] is True, unlb_contract
    assert [port["type"] for port in unlb_contract["outputs"]] == ["Buffer"], unlb_contract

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

        # 2. Smoke-test silhouette post-processing graph (GuidedFilter -> GaussianBlur -> AlphaCompose -> RGBA PNG).
        gw, gh = 16, 12
        guide_bytes = bytearray(gw * gh * 3)
        mask_bytes = bytearray(gw * gh)
        for y in range(gh):
            for x in range(gw):
                fg = 1 if x >= gw // 2 else 0
                idx = (y * gw + x) * 3
                if fg:
                    guide_bytes[idx] = 230
                    guide_bytes[idx + 1] = 190
                    guide_bytes[idx + 2] = 150
                else:
                    # High-contrast checkerboard on the background side so bokeh blur is measurable.
                    c = 220 if (x + y) % 2 == 0 else 20
                    guide_bytes[idx] = c
                    guide_bytes[idx + 1] = c // 2
                    guide_bytes[idx + 2] = 40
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

        # 3. Smoke-test portrait background blur (bokeh) graph using 3-input AlphaCompose.
        bokeh_out = root / "bokeh.png"
        bokeh_params = [
            f"image_path={guide_path}",
            f"mask_path={mask_path}",
            f"output_path={bokeh_out}",
        ]
        run(cli, plugin_dir, "check-config", bg_blur_pipeline, "--json", "--", *bokeh_params)
        bokeh_result = json.loads(
            run(cli, plugin_dir, "run", bg_blur_pipeline, "--json", "--", *bokeh_params)
        )
        assert bokeh_result["ok"] is True, bokeh_result
        bw, bh, bokeh_rgb = read_png(bokeh_out, expected_channels=3)
        assert (bw, bh) == (gw, gh), (bw, bh)
        # Foreground right side remains sharp near (230, 190, 150).
        fg_off = (6 * gw + gw - 2) * 3
        assert abs(bokeh_rgb[fg_off] - 230) <= 5, list(bokeh_rgb[fg_off : fg_off + 3])
        # Background left checkerboard pixel (0,0) was R=220; Gaussian blur smooths it strongly.
        bg_off = (6 * gw + 0) * 3
        assert 60 < bokeh_rgb[bg_off] < 180, list(bokeh_rgb[bg_off : bg_off + 3])
        bokeh_counters = bokeh_result["counters"]
        assert bokeh_counters["gaussian_blur.images_processed"] == 2, bokeh_counters
        assert bokeh_counters["alpha_compose.images_processed"] == 1, bokeh_counters

        # 4. Smoke-test background replacement graph with wider background image (background_fit: cover).
        bg_w, bg_h = 32, 12
        bg_bytes = bytearray(bg_w * bg_h * 3)
        for y in range(bg_h):
            for x in range(bg_w):
                idx = (y * bg_w + x) * 3
                # Center 16 columns [8..23] are bright blue (10, 40, 240); outer columns are red.
                if 8 <= x < 24:
                    bg_bytes[idx : idx + 3] = bytes((10, 40, 240))
                else:
                    bg_bytes[idx : idx + 3] = bytes((240, 10, 10))
        bg_path = root / "bg_wide.png"
        replaced_out = root / "replaced.png"
        write_png(bg_path, bg_w, bg_h, bytes(bg_bytes), channels=3)
        rep_params = [
            f"image_path={guide_path}",
            f"mask_path={mask_path}",
            f"background_path={bg_path}",
            f"output_path={replaced_out}",
        ]
        run(cli, plugin_dir, "check-config", bg_replace_pipeline, "--json", "--", *rep_params)
        rep_result = json.loads(
            run(cli, plugin_dir, "run", bg_replace_pipeline, "--json", "--", *rep_params)
        )
        assert rep_result["ok"] is True, rep_result
        rw, rh, rep_rgb = read_png(replaced_out, expected_channels=3)
        assert (rw, rh) == (gw, gh), (rw, rh)
        # Left background pixel comes from center-cropped blue region of bg_wide.png, NOT outer red.
        left_off = (6 * gw + 1) * 3
        assert rep_rgb[left_off] < 40 and rep_rgb[left_off + 2] > 210, list(
            rep_rgb[left_off : left_off + 3]
        )
        # Right foreground pixel preserves foreground color.
        right_off = (6 * gw + gw - 2) * 3
        assert abs(rep_rgb[right_off] - 230) <= 5, list(rep_rgb[right_off : right_off + 3])
        assert rep_result["counters"]["alpha_compose.images_processed"] == 1

        # 5. Smoke-test LetterboxResize -> Unletterbox bit-exact CLI roundtrip.
        rt_in = root / "rt_in.png"
        rt_out = root / "rt_out.png"
        rt_yaml = root / "roundtrip.yaml"
        rt_w, rt_h = 6, 4
        rt_px = bytes(
            val
            for y in range(rt_h)
            for x in range(rt_w)
            for val in (x * 40, y * 60, (x * 15 + y * 25) % 256)
        )
        write_png(rt_in, rt_w, rt_h, rt_px, channels=3)
        rt_yaml.write_text(
            f"""stats: full
nodes:
  - name: read
    kernel: ImageRead
    output_ports: [raw]
    options:
      path: "{rt_in}"
      color_order: rgb
  - name: lb
    kernel: LetterboxResize
    input_ports: [raw]
    output_ports: [lb_img]
    options:
      width: 6
      height: 8
      pad_value: 114
  - name: unlb
    kernel: Unletterbox
    input_ports: [lb_img]
    output_ports: [restored]
  - name: write
    kernel: ImageWrite
    input_ports: [restored]
    output_ports: [done]
    options:
      path: "{rt_out}"
      color_order: rgb
  - name: sink
    kernel: SinkKernel
    input_ports: [done]
"""
        )
        rt_result = json.loads(run(cli, plugin_dir, "run", str(rt_yaml), "--json"))
        assert rt_result["ok"] is True, rt_result
        uw, uh, upx = read_png(rt_out, expected_channels=3)
        assert (uw, uh) == (rt_w, rt_h), (uw, uh)
        assert upx == rt_px, "LetterboxResize(scale=1) -> Unletterbox must roundtrip bit-exact"
        assert rt_result["counters"]["letterbox.images_processed"] == 1
        assert rt_result["counters"]["unletterbox.images_processed"] == 1

    print("image_cli_smoke: OK")


if __name__ == "__main__":
    main()
