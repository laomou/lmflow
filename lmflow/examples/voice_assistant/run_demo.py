#!/usr/bin/env python3
"""One-command out-of-the-box launcher, preflight doctor & smoke runner for LMFlow Voice Assistant.

Supports 3 progressive tiers:
  1. quickstart  — Zero model downloads, zero external plugins (in-repo lmflow-realtime-sinks only).
                   Runs live MJPEG browser preview + audio loop + Web Inspector + live barge-in.
  2. offline-tts — Zero model downloads; adds lmflow-tts (builtin synth backend) for clause-streaming TTS.
  3. full        — Full See + Hear + Think + Speak (RtspSource + VideoDecode + Whisper + SmolVLM2 + Piper TTS).
                   Automatically spawns the bundled mock RTSP camera when --rtsp-url is omitted.

Examples:
  python3 lmflow/examples/voice_assistant/run_demo.py --check
  python3 lmflow/examples/voice_assistant/run_demo.py --mode quickstart
  python3 lmflow/examples/voice_assistant/run_demo.py --mode quickstart --smoke
  python3 lmflow/examples/voice_assistant/run_demo.py --mode offline-tts
  python3 lmflow/examples/voice_assistant/run_demo.py --mode full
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
RTSP_DIR = REPO_ROOT / "lmflow" / "examples" / "rtsp"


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
    for plugin_name in ("lmflow-realtime-sinks", "lmflow-rtsp", "lmflow-record"):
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


def wait_for_port_file(port_file: Path, timeout_s: float = 15.0) -> int:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if port_file.is_file():
            txt = port_file.read_text(encoding="utf-8").strip()
            if txt.isdigit():
                return int(txt)
        time.sleep(0.05)
    raise RuntimeError(f"Timed out waiting for mock RTSP server port file: {port_file}")


def model_paths(model_dir: Path) -> dict:
    piper = model_dir / "vits-piper-en_US-lessac-medium"
    return {
        "whisper_model": model_dir / "ggml-base.en.bin",
        "vlm_model": model_dir / "SmolVLM2-500M-Video-Instruct-Q8_0.gguf",
        "vlm_mmproj": model_dir / "mmproj-SmolVLM2-500M-Video-Instruct-f16.gguf",
        "tts_model": piper / "en_US-lessac-medium.onnx",
        "tts_tokens": piper / "tokens.txt",
        "tts_data_dir": piper / "espeak-ng-data",
    }


def print_check(lmflow_bin: str, kernel_path: str, kernels: Set[str], model_dir: Path) -> int:
    print(f"lmflow CLI: {lmflow_bin}")
    print(f"LMFLOW_KERNEL_PATH: {kernel_path or '(empty)'}")
    print(f"Model directory: {model_dir}")
    print("")

    tiers = [
        ("quickstart (Tier 1, zero models)", ["SyntheticVideoSource", "MjpegHttpSink", "AudioCaptureSource", "AudioPlaybackSink"]),
        ("offline-tts (Tier 2, zero models)", ["SyntheticVideoSource", "MjpegHttpSink", "TextStreamSource", "TtsSynthesize", "AudioPlaybackSink"]),
        ("full (Tier 3, VLM+ASR+TTS+RTSP)", ["RtspSource", "VideoDecode", "MjpegHttpSink", "AudioCaptureSource", "AudioVadGate", "WhisperTranscribe", "LlamaGenerate", "TtsSynthesize", "AudioPlaybackSink"]),
    ]
    for label, req in tiers:
        missing = [k for k in req if k not in kernels]
        status = "READY" if not missing else f"MISSING KERNELS: {', '.join(missing)}"
        print(f"  - {label:36s}: {status}")

    print("")
    print("Full-tier model weights:")
    for name, path in model_paths(model_dir).items():
        present = path.is_dir() if name == "tts_data_dir" else (path.is_file() and path.stat().st_size > 0)
        mark = "OK" if present else "MISSING"
        print(f"  - {name:14s}: {mark:7s} ({path})")
    return 0


def require_kernels(available: Set[str], required: List[str], mode: str) -> None:
    missing = [k for k in required if k not in available]
    if not missing:
        return
    raise SystemExit(
        f"Mode '{mode}' requires missing kernel(s): {', '.join(missing)}\n"
        "Run with --check to see readiness, or pass --plugin-dir / LMFLOW_KERNEL_PATH."
    )


def run_smoke(args: argparse.Namespace, lmflow_bin: str, kernel_path: str, kernels: Set[str]) -> int:
    env = os.environ.copy()
    if kernel_path:
        env["LMFLOW_KERNEL_PATH"] = kernel_path

    require_kernels(
        kernels,
        ["SyntheticVideoSource", "MjpegHttpSink", "AudioCaptureSource", "AudioPlaybackSink"],
        "quickstart",
    )

    with tempfile.TemporaryDirectory(prefix="lmflow_va_smoke_") as tmpdir:
        tmp = Path(tmpdir)
        ui_port = find_free_port()
        mjpeg_port = find_free_port()
        ui_addr = f"127.0.0.1:{ui_port}"
        ui_url = f"http://{ui_addr}"
        snapshot_jpg = tmp / "va_preview.jpg"
        output_wav = tmp / "va_out.wav"

        cmd = [
            lmflow_bin,
            "run",
            str(DEMO_DIR / "voice_assistant_quickstart.yaml"),
            "--ui",
            ui_addr,
            "--ui-control",
            "--json",
            "--",
            f"mjpeg_port={mjpeg_port}",
            f"snapshot_path={snapshot_jpg}",
            "mic_backend=synthetic",
            "mic_wav=",
            "audio_backend=wav",
            f"output_wav={output_wav}",
            "max_frames=30",
            "max_audio_chunks=30",
            "realtime_pace=true",
        ]
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        snap = wait_for_ui(ui_url, proc)
        node_names = {n.get("name") for n in snap.get("nodes", [])}
        assert {"camera", "preview", "mic", "speaker"}.issubset(node_names), f"missing nodes: {node_names}"

        # 1. Exercise live barge_in.sh TWICE to verify auto-increment (0 -> 1 -> 2).
        for step in (1, 2):
            barge = subprocess.run(
                ["bash", str(DEMO_DIR / "barge_in.sh"), ui_url],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=10,
            )
            if barge.returncode != 0:
                proc.terminate()
                raise RuntimeError(f"barge_in.sh #{step} failed (code {barge.returncode}):\n{barge.stdout}\n{barge.stderr}")

        # 2. Verify live preview & mic option updates apply with zero restart.
        prev_res = http_json(
            f"{ui_url}/api/nodes/preview/options",
            method="POST",
            body={"options": {"quality": 65, "max_fps": 12.0}, "mode": "merge", "wait_ms": 1500},
        )
        mic_res = http_json(
            f"{ui_url}/api/nodes/mic/options",
            method="POST",
            body={"options": {"gain": 0.75}, "mode": "merge", "wait_ms": 1500},
        )
        spk_state = http_json(f"{ui_url}/api/nodes/speaker/options")
        spk_opts = spk_state.get("options") or {}
        assert prev_res.get("ok") is True and int(prev_res.get("version", 0)) >= 1, f"preview update failed: {prev_res}"
        assert mic_res.get("ok") is True and int(mic_res.get("version", 0)) >= 1, f"mic update failed: {mic_res}"
        assert int(spk_opts.get("cancel_generation", 0)) == 2, f"barge-in did not increment cancel_generation to 2: {spk_state}"

        out, err = proc.communicate(timeout=25)
        if proc.returncode != 0:
            raise RuntimeError(f"voice_assistant quickstart smoke failed (code {proc.returncode}):\n{out}\n{err}")

        if not snapshot_jpg.is_file() or snapshot_jpg.read_bytes()[:2] != b"\xff\xd8":
            raise RuntimeError(f"Expected valid JPEG snapshot at {snapshot_jpg}")
        if not output_wav.is_file():
            raise RuntimeError(f"Expected output WAV at {output_wav}")
        wav_hdr = output_wav.read_bytes()[:12]
        if wav_hdr[:4] != b"RIFF" or wav_hdr[8:12] != b"WAVE":
            raise RuntimeError(f"Invalid WAV header in {output_wav}: {wav_hdr!r}")

        print(
            f"[smoke] voice_assistant quickstart + barge-in PASS "
            f"(jpg={snapshot_jpg.stat().st_size}B, wav={output_wav.stat().st_size}B, "
            f"speaker cancel_gen={spk_opts.get('cancel_generation')}, "
            f"preview v{prev_res.get('version')}, mic v{mic_res.get('version')})"
        )
        return 0


def run_interactive(args: argparse.Namespace, lmflow_bin: str, kernel_path: str, kernels: Set[str]) -> int:
    env = os.environ.copy()
    if kernel_path:
        env["LMFLOW_KERNEL_PATH"] = kernel_path

    if args.mode == "quickstart":
        require_kernels(
            kernels,
            ["SyntheticVideoSource", "MjpegHttpSink", "AudioCaptureSource", "AudioPlaybackSink"],
            "quickstart",
        )
        print(f"[voice-assistant] Tier-1 Quickstart (zero models, zero external plugins)", flush=True)
        print(f"[voice-assistant] Web Inspector & Live Control: http://{args.ui}/", flush=True)
        print(f"[voice-assistant] Live Browser MJPEG Preview:  http://127.0.0.1:{args.mjpeg_port}/", flush=True)
        print(f"[voice-assistant] Trigger live barge-in: ./lmflow/examples/voice_assistant/barge_in.sh http://{args.ui}", flush=True)
        cmd = [
            lmflow_bin,
            "run",
            str(DEMO_DIR / "voice_assistant_quickstart.yaml"),
            "--ui",
            args.ui,
            "--ui-control",
            "--",
            f"mjpeg_port={args.mjpeg_port}",
            f"snapshot_path={args.snapshot_path}",
            f"mic_backend={args.mic_backend}",
            f"mic_wav={args.mic_wav}",
            f"audio_backend={args.audio_backend}",
            f"output_wav={args.output_wav}",
            f"max_frames={args.max_frames}",
            f"max_audio_chunks={args.max_audio_chunks}",
            "realtime_pace=true",
        ]
        return subprocess.call(cmd, env=env)

    if args.mode == "offline-tts":
        require_kernels(
            kernels,
            ["SyntheticVideoSource", "MjpegHttpSink", "TextStreamSource", "TtsSynthesize", "AudioPlaybackSink"],
            "offline-tts",
        )
        print(f"[voice-assistant] Tier-2 Offline TTS (zero model downloads)", flush=True)
        print(f"[voice-assistant] Web Inspector & Live Control: http://{args.ui}/", flush=True)
        print(f"[voice-assistant] Live Browser MJPEG Preview:  http://127.0.0.1:{args.mjpeg_port}/", flush=True)
        cmd = [
            lmflow_bin,
            "run",
            str(DEMO_DIR / "voice_assistant_offline.yaml"),
            "--ui",
            args.ui,
            "--ui-control",
            "--",
            f"mjpeg_port={args.mjpeg_port}",
            f"snapshot_path={args.snapshot_path}",
            f"output_wav={args.output_wav}",
            f"audio_backend={args.audio_backend}",
            f"max_frames={args.max_frames if args.max_frames > 0 else 450}",
            "realtime_pace=true",
            "token_interval_ms=40",
            f"prompt_text={args.prompt_text}",
        ]
        return subprocess.call(cmd, env=env)

    # Tier 3: full multimodal assistant
    require_kernels(
        kernels,
        ["RtspSource", "VideoDecode", "MjpegHttpSink", "AudioCaptureSource", "AudioVadGate", "WhisperTranscribe", "LlamaGenerate", "TtsSynthesize", "AudioPlaybackSink"],
        "full",
    )
    models = model_paths(Path(args.model_dir))
    missing_models = [
        f"{k}={p}" for k, p in models.items()
        if not (p.is_dir() if k == "tts_data_dir" else (p.is_file() and p.stat().st_size > 0))
    ]
    if missing_models:
        raise SystemExit(
            "Missing model weights for full mode:\n  " + "\n  ".join(missing_models) +
            "\nRun: ./lmflow/examples/voice_assistant/setup_models.sh"
        )

    mock_proc: Optional[subprocess.Popen] = None
    with tempfile.TemporaryDirectory(prefix="lmflow_va_full_") as tmpdir:
        try:
            if args.rtsp_url:
                rtsp_url = args.rtsp_url
            else:
                port_file = Path(tmpdir) / "rtsp.port"
                mock_proc = subprocess.Popen(
                    [
                        sys.executable,
                        str(RTSP_DIR / "mock_rtsp_server.py"),
                        "--host", "127.0.0.1",
                        "--port", "0",
                        "--path", "/cam",
                        "--fps", "15",
                        "--port-file", str(port_file),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                bound_port = wait_for_port_file(port_file)
                rtsp_url = f"rtsp://127.0.0.1:{bound_port}/cam"
                print(f"[voice-assistant] auto-started local mock RTSP camera at {rtsp_url}", flush=True)

            print(f"[voice-assistant] Tier-3 Full See + Hear + Think + Speak", flush=True)
            print(f"[voice-assistant] Web Inspector & Live Control: http://{args.ui}/", flush=True)
            print(f"[voice-assistant] Live Browser MJPEG Preview:  http://127.0.0.1:{args.mjpeg_port}/", flush=True)
            cmd = [
                lmflow_bin,
                "run",
                str(DEMO_DIR / "voice_assistant.yaml"),
                "--ui",
                args.ui,
                "--ui-control",
                "--",
                f"rtsp_url={rtsp_url}",
                f"mjpeg_port={args.mjpeg_port}",
                f"mic_backend={args.mic_backend}",
                f"mic_wav={args.mic_wav}",
                f"audio_backend={args.audio_backend}",
                f"whisper_model={models['whisper_model']}",
                f"vlm_model={models['vlm_model']}",
                f"vlm_mmproj={models['vlm_mmproj']}",
                "tts_backend=sherpa_onnx",
                f"tts_model={models['tts_model']}",
                f"tts_tokens={models['tts_tokens']}",
                f"tts_data_dir={models['tts_data_dir']}",
            ]
            return subprocess.call(cmd, env=env)
        finally:
            if mock_proc is not None:
                mock_proc.terminate()
                try:
                    mock_proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    mock_proc.kill()


def main() -> int:
    ap = argparse.ArgumentParser(description="Out-of-the-box launcher & doctor for LMFlow Voice Assistant.")
    ap.add_argument("--mode", choices=("quickstart", "offline-tts", "full"), default="quickstart")
    ap.add_argument("--lmflow", default="", help="Path to lmflow CLI binary")
    ap.add_argument("--plugin-dir", action="append", default=[], help="Extra plugin directory (repeatable)")
    ap.add_argument("--model-dir", default="models/voice_assistant", help="Model weights directory for full mode")
    ap.add_argument("--rtsp-url", default="", help="External RTSP URL for full mode (omit to auto-start mock camera)")
    ap.add_argument("--ui", default="127.0.0.1:8080", help="Web Inspector + control plane bind address")
    ap.add_argument("--mjpeg-port", type=int, default=8081, help="Browser MJPEG preview port (default: 8081)")
    ap.add_argument("--snapshot-path", default="", help="Optional JPEG snapshot path")
    ap.add_argument("--mic-backend", choices=("synthetic", "wav", "native"), default="synthetic")
    ap.add_argument("--mic-wav", default="", help="Input WAV path when --mic-backend=wav")
    ap.add_argument("--audio-backend", choices=("auto", "native", "pulse", "alsa", "coreaudio", "wav", "null"), default="auto")
    ap.add_argument("--output-wav", default="", help="Optional WAV recording output path")
    ap.add_argument("--max-frames", type=int, default=300, help="Frame limit for quickstart/offline-tts (0=infinite)")
    ap.add_argument("--max-audio-chunks", type=int, default=300, help="Audio chunk limit for quickstart (0=infinite)")
    ap.add_argument("--prompt-text", default="Hello from LMFlow! Open port 8080 and trigger live barge-in while I speak.")
    ap.add_argument("--check", action="store_true", help="Print readiness for all 3 Voice Assistant tiers")
    ap.add_argument("--smoke", action="store_true", help="Run deterministic quickstart + live barge-in self-test")
    args = ap.parse_args()

    lmflow_bin = discover_lmflow(args.lmflow)
    kernel_path = discover_plugin_paths(lmflow_bin, args.plugin_dir)
    kernels = list_registered_kernels(lmflow_bin, kernel_path)

    if args.check:
        return print_check(lmflow_bin, kernel_path, kernels, Path(args.model_dir))
    if args.smoke:
        return run_smoke(args, lmflow_bin, kernel_path, kernels)
    return run_interactive(args, lmflow_bin, kernel_path, kernels)


if __name__ == "__main__":
    raise SystemExit(main())
