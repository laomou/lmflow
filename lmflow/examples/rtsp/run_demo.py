#!/usr/bin/env python3
"""One-command out-of-the-box launcher & CI smoke runner for LMFlow RTSP demos.

Starts the bundled zero-dependency H.264 mock RTSP camera (unless --rtsp-url is
provided), locates installed plugins, validates the pipeline, and launches
`lmflow run --ui ... --ui-control`.

Examples:
  # Check which plugins/modes are ready on this machine
  python3 lmflow/examples/rtsp/run_demo.py --check

  # Launch live RTSP -> H.264 Decode -> Browser MJPEG preview (auto mock camera)
  python3 lmflow/examples/rtsp/run_demo.py --mode preview

  # Launch zero-FFmpeg pure-socket RTSP ingest
  python3 lmflow/examples/rtsp/run_demo.py --mode ingest

  # Connect to a real IP camera
  python3 lmflow/examples/rtsp/run_demo.py --mode preview --rtsp-url rtsp://user:pass@192.168.1.50:554/stream1

  # Record 45 frames to .lmrec and deterministically replay them
  python3 lmflow/examples/rtsp/run_demo.py --mode record-replay --max-frames 45

  # Bounded deterministic self-test (verifies live control plane + outputs)
  python3 lmflow/examples/rtsp/run_demo.py --mode ingest --smoke
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import List, Optional, Set, Tuple

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parents[2]


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def discover_lmflow(explicit: str) -> str:
    if explicit:
        return explicit
    env = os.environ.get("LMFLOW_BIN", "")
    if env and os.path.isfile(env):
        return env
    found = shutil.which("lmflow")
    if found:
        return found
    for cand in (
        REPO_ROOT / "build" / "bin" / "lmflow",
        REPO_ROOT / "lmflow" / "cli" / "target" / "release" / "lmflow",
        REPO_ROOT / "lmflow" / "cli" / "target" / "debug" / "lmflow",
    ):
        if cand.is_file():
            return str(cand)
    raise SystemExit(
        "Could not find `lmflow` CLI binary. Install LMFlow or pass --lmflow /path/to/lmflow."
    )


def discover_plugin_paths(lmflow_bin: str, extra: List[str]) -> str:
    dirs: List[str] = []
    for item in extra:
        if item and os.path.isdir(item):
            dirs.append(os.path.abspath(item))
    existing = os.environ.get("LMFLOW_KERNEL_PATH", "")
    if existing:
        for entry in existing.split(os.pathsep):
            if entry and os.path.isdir(entry):
                dirs.append(os.path.abspath(entry))

    bin_dir = Path(lmflow_bin).resolve().parent
    candidates = [
        bin_dir / "kernels",
        bin_dir.parent / "lib" / "lmflow" / "plugins",
        Path.home() / ".lmflow" / "plugins",
        REPO_ROOT / "build" / "bin" / "kernels",
    ]
    for plugin_name in ("lmflow-rtsp", "lmflow-realtime-sinks", "lmflow-record"):
        candidates.append(REPO_ROOT / "plugins" / plugin_name / "build")
        candidates.append(REPO_ROOT / "plugins" / plugin_name / "build" / "bin")
        candidates.append(Path(f"/tmp/ex-plugin-{plugin_name}"))
        candidates.append(Path(f"/tmp/ex-plugin-{plugin_name}") / "bin")

    for c in candidates:
        if c.is_dir():
            dirs.append(str(c.resolve()))

    seen: Set[str] = set()
    uniq: List[str] = []
    for d in dirs:
        if d not in seen:
            seen.add(d)
            uniq.append(d)
    return os.pathsep.join(uniq)


def list_registered_kernels(lmflow_bin: str, kernel_path: str) -> Set[str]:
    env = os.environ.copy()
    if kernel_path:
        env["LMFLOW_KERNEL_PATH"] = kernel_path
    proc = subprocess.run(
        [lmflow_bin, "kernels"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    names: Set[str] = set()
    for line in proc.stdout.splitlines():
        parts = line.strip().split()
        if parts and parts[0][0].isupper():
            names.add(parts[0])
    return names


def wait_for_port_file(port_file: Path, timeout_s: float = 10.0) -> int:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if port_file.is_file():
            txt = port_file.read_text(encoding="utf-8").strip()
            if txt.isdigit():
                return int(txt)
        time.sleep(0.05)
    raise RuntimeError(f"Timed out waiting for mock RTSP server port file: {port_file}")


def http_json(url: str, method: str = "GET", body: Optional[dict] = None, timeout: float = 3.0) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_for_ui(ui_url: str, proc: subprocess.Popen, timeout_s: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout_s
    last_err: Optional[Exception] = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=2)
            raise RuntimeError(
                f"lmflow exited early (code {proc.returncode}) before UI became ready\n"
                f"stdout: {out}\nstderr: {err}"
            )
        try:
            return http_json(f"{ui_url}/api/snapshot", timeout=1.0)
        except Exception as exc:
            last_err = exc
            time.sleep(0.05)
    raise RuntimeError(f"Timed out waiting for LMFlow UI at {ui_url}: {last_err}")


def require_kernels(available: Set[str], required: List[str], mode: str) -> None:
    missing = [k for k in required if k not in available]
    if not missing:
        return
    hints = []
    if "RtspSource" in missing:
        hints.append("  - Build plugins/lmflow-rtsp (cmake -S plugins/lmflow-rtsp -B build-rtsp && cmake --build build-rtsp)")
    if "VideoDecode" in missing:
        hints.append("  - Build LMFlow with FFmpeg plugins (-DLMFLOW_BUILD_FFMPEG_PLUGINS=ON)")
    if "MjpegHttpSink" in missing:
        hints.append("  - Build plugins/lmflow-realtime-sinks")
    if "PacketRecorder" in missing or "PacketReplayer" in missing:
        hints.append("  - Build plugins/lmflow-record")
    hint_str = "\n".join(hints)
    raise SystemExit(
        f"Mode '{mode}' requires missing kernel(s): {', '.join(missing)}\n"
        f"Provide plugin directories via --plugin-dir or LMFLOW_KERNEL_PATH:\n{hint_str}"
    )


def print_check(lmflow_bin: str, kernel_path: str, kernels: Set[str]) -> int:
    print(f"lmflow CLI: {lmflow_bin}")
    print(f"LMFLOW_KERNEL_PATH: {kernel_path or '(empty)'}")
    modes = [
        ("ingest", ["RtspSource", "SinkKernel"]),
        ("preview", ["RtspSource", "VideoDecode", "MjpegHttpSink"]),
        ("record-replay", ["RtspSource", "PacketRecorder", "PacketReplayer"]),
    ]
    print("")
    for name, req in modes:
        missing = [k for k in req if k not in kernels]
        status = "READY" if not missing else f"MISSING: {', '.join(missing)}"
        print(f"  - {name:14s}: {status}")
    return 0


def start_mock_rtsp(
    port: int,
    port_file: Path,
    fps: float,
    max_frames: int,
    input_media: str,
    static_only: bool,
) -> Tuple[subprocess.Popen, str]:
    cmd = [
        sys.executable,
        str(DEMO_DIR / "mock_rtsp_server.py"),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--path",
        "/cam",
        "--fps",
        str(fps),
        "--max-frames",
        str(max_frames),
        "--port-file",
        str(port_file),
    ]
    if input_media:
        cmd += ["--input", input_media]
    if static_only:
        cmd.append("--static-only")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    bound_port = wait_for_port_file(port_file, timeout_s=15.0)
    return proc, f"rtsp://127.0.0.1:{bound_port}/cam"


def run_smoke(args: argparse.Namespace, lmflow_bin: str, kernel_path: str, kernels: Set[str]) -> int:
    env = os.environ.copy()
    if kernel_path:
        env["LMFLOW_KERNEL_PATH"] = kernel_path

    mode = args.mode
    if mode == "auto":
        mode = "preview" if {"RtspSource", "VideoDecode", "MjpegHttpSink"}.issubset(kernels) else "ingest"

    if mode == "ingest":
        require_kernels(kernels, ["RtspSource", "SinkKernel"], mode)
    elif mode == "preview":
        require_kernels(kernels, ["RtspSource", "VideoDecode", "MjpegHttpSink"], mode)
    elif mode == "record-replay":
        require_kernels(kernels, ["RtspSource", "PacketRecorder", "PacketReplayer"], mode)

    with tempfile.TemporaryDirectory(prefix="lmflow_rtsp_smoke_") as tmpdir:
        tmp = Path(tmpdir)
        mock_proc: Optional[subprocess.Popen] = None
        try:
            if args.rtsp_url:
                rtsp_url = args.rtsp_url
            else:
                mock_proc, rtsp_url = start_mock_rtsp(
                    port=0,
                    port_file=tmp / "rtsp.port",
                    fps=15.0,
                    max_frames=0,
                    input_media=args.input,
                    static_only=args.static_only,
                )

            ui_port = find_free_port()
            ui_addr = f"127.0.0.1:{ui_port}"
            ui_url = f"http://{ui_addr}"

            if mode == "ingest":
                cmd = [
                    lmflow_bin,
                    "run",
                    str(DEMO_DIR / "rtsp_ingest.yaml"),
                    "--ui",
                    ui_addr,
                    "--ui-control",
                    "--json",
                    "--",
                    f"rtsp_url={rtsp_url}",
                    "max_frames=25",
                ]
                proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                snap = wait_for_ui(ui_url, proc)
                assert "nodes" in snap, f"unexpected snapshot: {snap}"
                ctl = subprocess.run(
                    [
                        sys.executable,
                        str(DEMO_DIR / "live_control.py"),
                        "--ui", ui_url,
                        "--wait-ms", "1500",
                        "camera",
                        "--reconnect-delay-ms", "250",
                        "--max-frames", "15",
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=10,
                )
                if ctl.returncode != 0:
                    proc.terminate()
                    raise RuntimeError(f"live_control.py failed: {ctl.stdout}\n{ctl.stderr}")
                res = json.loads(ctl.stdout)
                assert res.get("ok") is True, f"live options update failed: {res}"
                assert int(res.get("version", 0)) >= 1, f"camera options did not apply: {res}"
                out, err = proc.communicate(timeout=20)
                if proc.returncode != 0:
                    raise RuntimeError(f"ingest smoke failed (exit {proc.returncode}):\n{out}\n{err}")
                print(f"[smoke] rtsp ingest + live control PASS (camera options v{res.get('version')}, status={res.get('status')})")
                return 0

            if mode == "preview":
                mjpeg_port = find_free_port()
                snapshot_jpg = tmp / "rtsp_preview.jpg"
                cmd = [
                    lmflow_bin,
                    "run",
                    str(DEMO_DIR / "rtsp_decode_preview.yaml"),
                    "--ui",
                    ui_addr,
                    "--ui-control",
                    "--json",
                    "--",
                    f"rtsp_url={rtsp_url}",
                    "max_frames=25",
                    f"mjpeg_port={mjpeg_port}",
                    f"snapshot_path={snapshot_jpg}",
                ]
                proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                snap = wait_for_ui(ui_url, proc)
                assert "nodes" in snap, f"unexpected snapshot: {snap}"
                cam_res = http_json(
                    f"{ui_url}/api/nodes/camera/options",
                    method="POST",
                    body={"options": {"reconnect_delay_ms": 300}, "mode": "merge", "wait_ms": 1500},
                )
                prev_res = http_json(
                    f"{ui_url}/api/nodes/preview/options",
                    method="POST",
                    body={"options": {"quality": 70, "max_fps": 12.0}, "mode": "merge", "wait_ms": 1500},
                )
                assert cam_res.get("ok") is True, f"camera live update failed: {cam_res}"
                assert prev_res.get("ok") is True, f"preview live update failed: {prev_res}"
                assert int(cam_res.get("version", 0)) >= 1, f"camera options did not apply: {cam_res}"
                assert int(prev_res.get("version", 0)) >= 1, f"preview options did not apply: {prev_res}"
                out, err = proc.communicate(timeout=25)
                if proc.returncode != 0:
                    raise RuntimeError(f"preview smoke failed (exit {proc.returncode}):\n{out}\n{err}")
                if not snapshot_jpg.is_file() or snapshot_jpg.stat().st_size < 100:
                    raise RuntimeError(f"Expected non-empty JPEG snapshot at {snapshot_jpg}")
                hdr = snapshot_jpg.read_bytes()[:2]
                if hdr != b"\xff\xd8":
                    raise RuntimeError(f"Invalid JPEG header in {snapshot_jpg}: {hdr!r}")
                print(
                    f"[smoke] rtsp decode+preview PASS "
                    f"(snapshot={snapshot_jpg.stat().st_size}B JPEG, "
                    f"camera v{cam_res.get('version')}, preview v{prev_res.get('version')})"
                )
                return 0

            # record-replay mode
            rec_path = tmp / "capture.lmrec"
            rec_cmd = [
                lmflow_bin,
                "run",
                str(DEMO_DIR / "rtsp_record.yaml"),
                "--json",
                "--",
                f"rtsp_url={rtsp_url}",
                "max_frames=12",
                f"record_path={rec_path}",
            ]
            r1 = subprocess.run(rec_cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=20)
            if r1.returncode != 0:
                raise RuntimeError(f"record failed (exit {r1.returncode}):\n{r1.stdout}\n{r1.stderr}")
            if not rec_path.is_file() or rec_path.stat().st_size < 64:
                raise RuntimeError(f"Expected non-empty .lmrec file at {rec_path}")

            if {"VideoDecode", "MjpegHttpSink"}.issubset(kernels):
                mjpeg_port = find_free_port()
                replay_jpg = tmp / "replay.jpg"
                rep_cmd = [
                    lmflow_bin,
                    "run",
                    str(DEMO_DIR / "rtsp_replay_preview.yaml"),
                    "--json",
                    "--",
                    f"record_path={rec_path}",
                    "pace=full_speed",
                    f"mjpeg_port={mjpeg_port}",
                    f"snapshot_path={replay_jpg}",
                ]
                r2 = subprocess.run(rep_cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=20)
                if r2.returncode != 0:
                    raise RuntimeError(f"replay preview failed (exit {r2.returncode}):\n{r2.stdout}\n{r2.stderr}")
                if not replay_jpg.is_file() or replay_jpg.read_bytes()[:2] != b"\xff\xd8":
                    raise RuntimeError(f"Expected valid JPEG snapshot from replay at {replay_jpg}")
                print(
                    f"[smoke] rtsp record+replay+decode PASS "
                    f"(lmrec={rec_path.stat().st_size}B, replay_jpg={replay_jpg.stat().st_size}B)"
                )
            else:
                replay_yaml = tmp / "replay_sink.yaml"
                replay_yaml.write_text(
                    "nodes:\n"
                    "  - name: player\n"
                    "    kernel: PacketReplayer\n"
                    "    output_ports: [camera_h264]\n"
                    "    options:\n"
                    f"      path: {json.dumps(str(rec_path))}\n"
                    "      pace: full_speed\n"
                    "      verify_crc: true\n"
                    "  - name: sink\n"
                    "    kernel: SinkKernel\n"
                    "    input_ports: [camera_h264]\n",
                    encoding="utf-8",
                )
                r2 = subprocess.run(
                    [lmflow_bin, "run", str(replay_yaml), "--json"],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=20,
                )
                if r2.returncode != 0:
                    raise RuntimeError(f"replay sink failed (exit {r2.returncode}):\n{r2.stdout}\n{r2.stderr}")
                print(f"[smoke] rtsp record+replay (zero-FFmpeg) PASS (lmrec={rec_path.stat().st_size}B)")
            return 0
        finally:
            if mock_proc is not None:
                mock_proc.terminate()
                try:
                    mock_proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    mock_proc.kill()


def run_interactive(args: argparse.Namespace, lmflow_bin: str, kernel_path: str, kernels: Set[str]) -> int:
    env = os.environ.copy()
    if kernel_path:
        env["LMFLOW_KERNEL_PATH"] = kernel_path

    mode = args.mode
    if mode == "auto":
        mode = "preview" if {"RtspSource", "VideoDecode", "MjpegHttpSink"}.issubset(kernels) else "ingest"

    if mode == "ingest":
        require_kernels(kernels, ["RtspSource", "SinkKernel"], mode)
    elif mode == "preview":
        require_kernels(kernels, ["RtspSource", "VideoDecode", "MjpegHttpSink"], mode)
    elif mode == "record-replay":
        require_kernels(kernels, ["RtspSource", "PacketRecorder", "PacketReplayer"], mode)

    with tempfile.TemporaryDirectory(prefix="lmflow_rtsp_demo_") as tmpdir:
        tmp = Path(tmpdir)
        mock_proc: Optional[subprocess.Popen] = None
        try:
            if args.rtsp_url:
                rtsp_url = args.rtsp_url
            else:
                mock_proc, rtsp_url = start_mock_rtsp(
                    port=args.rtsp_port,
                    port_file=tmp / "rtsp.port",
                    fps=args.fps,
                    max_frames=0,
                    input_media=args.input,
                    static_only=args.static_only,
                )
                print(f"[rtsp-demo] started local mock camera at {rtsp_url}", flush=True)

            print(f"[rtsp-demo] Web Inspector + Live Control: http://{args.ui}/", flush=True)
            if mode == "preview":
                print(f"[rtsp-demo] Live Browser MJPEG Preview:  http://127.0.0.1:{args.mjpeg_port}/", flush=True)
                print(
                    f"[rtsp-demo] Try live tuning: python3 lmflow/examples/rtsp/live_control.py "
                    f"--ui http://{args.ui} preview --quality 50 --max-fps 8",
                    flush=True,
                )
                cmd = [
                    lmflow_bin,
                    "run",
                    str(DEMO_DIR / "rtsp_decode_preview.yaml"),
                    "--ui",
                    args.ui,
                    "--ui-control",
                    "--",
                    f"rtsp_url={rtsp_url}",
                    f"max_frames={args.max_frames}",
                    f"mjpeg_port={args.mjpeg_port}",
                    f"snapshot_path={args.snapshot_path}",
                ]
                return subprocess.call(cmd, env=env)

            if mode == "ingest":
                print(
                    f"[rtsp-demo] Try live tuning: python3 lmflow/examples/rtsp/live_control.py "
                    f"--ui http://{args.ui} camera --reconnect-delay-ms 300",
                    flush=True,
                )
                cmd = [
                    lmflow_bin,
                    "run",
                    str(DEMO_DIR / "rtsp_ingest.yaml"),
                    "--ui",
                    args.ui,
                    "--ui-control",
                    "--",
                    f"rtsp_url={rtsp_url}",
                    f"max_frames={args.max_frames}",
                ]
                return subprocess.call(cmd, env=env)

            rec_path = Path(args.record_path or (tmp / "rtsp_capture.lmrec"))
            max_frames = args.max_frames if args.max_frames > 0 else 45
            print(f"[rtsp-demo] Recording {max_frames} frames to {rec_path} ...", flush=True)
            rc = subprocess.call(
                [
                    lmflow_bin,
                    "run",
                    str(DEMO_DIR / "rtsp_record.yaml"),
                    "--",
                    f"rtsp_url={rtsp_url}",
                    f"max_frames={max_frames}",
                    f"record_path={rec_path}",
                ],
                env=env,
            )
            if rc != 0:
                return rc
            print(f"[rtsp-demo] Replaying {rec_path} ...", flush=True)
            if {"VideoDecode", "MjpegHttpSink"}.issubset(kernels):
                return subprocess.call(
                    [
                        lmflow_bin,
                        "run",
                        str(DEMO_DIR / "rtsp_replay_preview.yaml"),
                        "--ui",
                        args.ui,
                        "--ui-control",
                            "--",
                        f"record_path={rec_path}",
                        "pace=realtime",
                        f"mjpeg_port={args.mjpeg_port}",
                        f"snapshot_path={args.snapshot_path}",
                    ],
                    env=env,
                )
            print(
                f"[rtsp-demo] Recorded {rec_path} ({rec_path.stat().st_size} bytes). "
                "Install FFmpeg VideoDecode + MjpegHttpSink for visual replay."
            )
            return 0
        finally:
            if mock_proc is not None:
                mock_proc.terminate()
                try:
                    mock_proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    mock_proc.kill()


def main() -> int:
    ap = argparse.ArgumentParser(description="Out-of-the-box launcher & smoke test for LMFlow RTSP scenarios.")
    ap.add_argument("--mode", choices=("auto", "ingest", "preview", "record-replay"), default="auto")
    ap.add_argument("--lmflow", default="", help="Path to lmflow CLI binary")
    ap.add_argument("--plugin-dir", action="append", default=[], help="Extra plugin directory (repeatable)")
    ap.add_argument("--rtsp-url", default="", help="Use an external RTSP URL instead of spawning mock_rtsp_server.py")
    ap.add_argument("--rtsp-port", type=int, default=8554, help="Port for bundled mock RTSP server (default: 8554)")
    ap.add_argument("--input", default="", help="Optional .h264/.mp4 file fed into mock_rtsp_server.py")
    ap.add_argument("--static-only", action="store_true", help="Force built-in zero-dep SMPTE keyframe in mock server")
    ap.add_argument("--fps", type=float, default=15.0, help="Mock RTSP frame rate (default: 15.0)")
    ap.add_argument("--max-frames", type=int, default=0, help="Frame limit (0 = continuous until Ctrl+C)")
    ap.add_argument("--ui", default="127.0.0.1:8080", help="Web Inspector + control plane bind address")
    ap.add_argument("--mjpeg-port", type=int, default=8081, help="Browser MJPEG preview port (default: 8081)")
    ap.add_argument("--snapshot-path", default="", help="Optional JPEG snapshot output path")
    ap.add_argument("--record-path", default="", help="Output .lmrec path for record-replay mode")
    ap.add_argument("--check", action="store_true", help="Check available kernels and mode readiness")
    ap.add_argument("--smoke", action="store_true", help="Run bounded deterministic self-test and exit")
    args = ap.parse_args()

    lmflow_bin = discover_lmflow(args.lmflow)
    kernel_path = discover_plugin_paths(lmflow_bin, args.plugin_dir)
    kernels = list_registered_kernels(lmflow_bin, kernel_path)

    if args.check:
        return print_check(lmflow_bin, kernel_path, kernels)
    if args.smoke:
        return run_smoke(args, lmflow_bin, kernel_path, kernels)
    return run_interactive(args, lmflow_bin, kernel_path, kernels)


if __name__ == "__main__":
    raise SystemExit(main())
