#!/usr/bin/env python3
"""Zero-dependency CLI for LMFlow's live HTTP control plane (--ui-control).

Examples:
  # Show live graph topology & counters
  python3 lmflow/examples/rtsp/live_control.py status

  # Inspect or tune RtspSource live options (no stream restart)
  python3 lmflow/examples/rtsp/live_control.py get camera
  python3 lmflow/examples/rtsp/live_control.py camera --reconnect-delay-ms 250 --max-retries 20

  # Tune MjpegHttpSink live quality / FPS / pause
  python3 lmflow/examples/rtsp/live_control.py preview --quality 60 --max-fps 10
  python3 lmflow/examples/rtsp/live_control.py preview --paused true

  # Arbitrary node merge/replace patch
  python3 lmflow/examples/rtsp/live_control.py set preview '{"quality": 90, "paused": false}'
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional


def _headers(token: str, has_body: bool = False) -> Dict[str, str]:
    h: Dict[str, str] = {}
    if has_body:
        h["Content-Type"] = "application/json"
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def http_json(url: str, method: str = "GET", body: Optional[Dict[str, Any]] = None, token: str = "") -> Dict[str, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers=_headers(token, body is not None))
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"HTTP {exc.code} from {method} {url}: {detail}")
    except urllib.error.URLError as exc:
        raise SystemExit(f"Failed to connect to {url}: {exc.reason}")


def parse_bool(val: str) -> bool:
    low = val.strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"invalid boolean: {val}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Live control client for LMFlow RTSP demos.")
    ap.add_argument("--ui", default="http://127.0.0.1:8080", help="LMFlow --ui base URL (default: http://127.0.0.1:8080)")
    ap.add_argument(
        "--token",
        default=os.environ.get("LMFLOW_UI_CONTROL_TOKEN", ""),
        help="Optional Bearer token matching --ui-control-token (or LMFLOW_UI_CONTROL_TOKEN)",
    )
    ap.add_argument("--wait-ms", type=int, default=500, help="Wait up to N ms for live options to apply (default: 500)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Fetch GET /api/snapshot summary")

    p_get = sub.add_parser("get", help="Fetch GET /api/nodes/<node>/options")
    p_get.add_argument("node", help="Node name (e.g. camera, preview)")

    p_set = sub.add_parser("set", help="Send POST /api/nodes/<node>/options with JSON object")
    p_set.add_argument("node", help="Node name")
    p_set.add_argument("json_options", help="JSON object of options to apply")
    p_set.add_argument("--mode", choices=("merge", "replace"), default="merge")

    p_cam = sub.add_parser("camera", help="Tune live RtspSource options on node 'camera'")
    p_cam.add_argument("--node", default="camera")
    p_cam.add_argument("--reconnect-delay-ms", type=int)
    p_cam.add_argument("--max-retries", type=int)
    p_cam.add_argument("--io-timeout-ms", type=int)
    p_cam.add_argument("--poll-interval-ms", type=int)
    p_cam.add_argument("--max-frames", type=int)
    p_cam.add_argument("--depacketize", type=parse_bool)

    p_prev = sub.add_parser("preview", help="Tune live MjpegHttpSink options on node 'preview'")
    p_prev.add_argument("--node", default="preview")
    p_prev.add_argument("--quality", type=int)
    p_prev.add_argument("--max-fps", type=float)
    p_prev.add_argument("--paused", type=parse_bool)

    args = ap.parse_args()
    base = args.ui.rstrip("/")

    if args.cmd == "status":
        snap = http_json(f"{base}/api/snapshot", token=args.token)
        print(json.dumps(snap, indent=2))
        return 0

    if args.cmd == "get":
        node_q = urllib.parse.quote(args.node, safe="")
        res = http_json(f"{base}/api/nodes/{node_q}/options", token=args.token)
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "set":
        opts = json.loads(args.json_options)
        if not isinstance(opts, dict):
            raise SystemExit("json_options must be a JSON object")
        node_q = urllib.parse.quote(args.node, safe="")
        res = http_json(
            f"{base}/api/nodes/{node_q}/options",
            method="POST",
            body={"options": opts, "mode": args.mode, "wait_ms": args.wait_ms},
            token=args.token,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "camera":
        opts: Dict[str, Any] = {}
        mapping = {
            "reconnect_delay_ms": args.reconnect_delay_ms,
            "max_retries": args.max_retries,
            "io_timeout_ms": args.io_timeout_ms,
            "poll_interval_ms": args.poll_interval_ms,
            "max_frames": args.max_frames,
            "depacketize": args.depacketize,
        }
        for k, v in mapping.items():
            if v is not None:
                opts[k] = v
        if not opts:
            raise SystemExit("Specify at least one option (see: live_control.py camera --help)")
        node_q = urllib.parse.quote(args.node, safe="")
        res = http_json(
            f"{base}/api/nodes/{node_q}/options",
            method="POST",
            body={"options": opts, "mode": "merge", "wait_ms": args.wait_ms},
            token=args.token,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "preview":
        opts = {}
        if args.quality is not None:
            opts["quality"] = args.quality
        if args.max_fps is not None:
            opts["max_fps"] = args.max_fps
        if args.paused is not None:
            opts["paused"] = args.paused
        if not opts:
            raise SystemExit("Specify at least one option (see: live_control.py preview --help)")
        node_q = urllib.parse.quote(args.node, safe="")
        res = http_json(
            f"{base}/api/nodes/{node_q}/options",
            method="POST",
            body={"options": opts, "mode": "merge", "wait_ms": args.wait_ms},
            token=args.token,
        )
        print(json.dumps(res, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
