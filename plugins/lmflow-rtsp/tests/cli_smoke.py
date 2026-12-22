#!/usr/bin/env python3
"""End-to-end CLI smoke test for plugins/lmflow-rtsp."""

import base64
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time


def build_rtp_packet(payload: bytes, rtp_ts: int, seq: int, pt: int = 96, marker: bool = True) -> bytes:
    header = struct.pack(
        "!BBHII",
        0x80,
        (0x80 if marker else 0x00) | (pt & 0x7F),
        seq & 0xFFFF,
        rtp_ts & 0xFFFFFFFF,
        0xCAFEBABE,
    )
    return header + payload


class MockTcpRtspServer:
    """Minimal RFC 2326 RTSP 1.0 TCP-interleaved server with a mid-stream drop."""

    def __init__(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self.port = self._sock.getsockname()[1]
        self._sock.listen(4)
        self._sock.settimeout(0.05)
        self._stop = threading.Event()
        self.connections = 0
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._sock.close()

    def _read_request(self, conn: socket.socket) -> str:
        buf = b""
        conn.settimeout(1.5)
        while b"\r\n\r\n" not in buf and not self._stop.is_set():
            try:
                chunk = conn.recv(4096)
            except socket.timeout:
                continue
            if not chunk:
                return ""
            buf += chunk
        return buf.decode("latin-1", errors="replace")

    def _handle_client(self, conn: socket.socket, conn_idx: int) -> None:
        session_id = f"CLI{conn_idx + 1}"
        sps = base64.b64encode(b"\x67\x42\x00\x1e").decode("ascii")
        pps = base64.b64encode(b"\x68\xce\x3c\x80").decode("ascii")
        try:
            while not self._stop.is_set():
                req = self._read_request(conn)
                if not req:
                    break
                lines = req.split("\r\n")
                parts = lines[0].split()
                if len(parts) < 2:
                    break
                method, uri = parts[0], parts[1]
                cseq = "1"
                for line in lines[1:]:
                    if line.lower().startswith("cseq:"):
                        cseq = line.split(":", 1)[1].strip()
                if method == "OPTIONS":
                    conn.sendall(
                        f"RTSP/1.0 200 OK\r\nCSeq: {cseq}\r\nPublic: OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN\r\n\r\n".encode()
                    )
                elif method == "DESCRIBE":
                    sdp = (
                        "v=0\r\n"
                        "o=- 0 0 IN IP4 127.0.0.1\r\n"
                        "s=LMFlow CLI Smoke\r\n"
                        "t=0 0\r\n"
                        "m=video 0 RTP/AVP 96\r\n"
                        "a=rtpmap:96 H264/90000\r\n"
                        f"a=fmtp:96 packetization-mode=1; sprop-parameter-sets={sps},{pps}\r\n"
                        "a=control:track0\r\n"
                    )
                    conn.sendall(
                        (
                            f"RTSP/1.0 200 OK\r\nCSeq: {cseq}\r\nContent-Base: {uri}/\r\n"
                            f"Content-Type: application/sdp\r\nContent-Length: {len(sdp)}\r\n\r\n{sdp}"
                        ).encode()
                    )
                elif method == "SETUP":
                    conn.sendall(
                        (
                            f"RTSP/1.0 200 OK\r\nCSeq: {cseq}\r\n"
                            f"Transport: RTP/AVP/TCP;unicast;interleaved=0-1\r\n"
                            f"Session: {session_id};timeout=30\r\n\r\n"
                        ).encode()
                    )
                elif method == "PLAY":
                    conn.sendall(
                        f"RTSP/1.0 200 OK\r\nCSeq: {cseq}\r\nSession: {session_id}\r\n\r\n".encode()
                    )
                    if conn_idx == 0:
                        # Emit 2 frames, then drop TCP to prove live CLI reconnect.
                        batch = [(0xFFFFF800, 1, b"\x65\xaa"), (0x00000400, 2, b"\x41\xbb")]
                    else:
                        batch = [
                            (500 + i * 3000, 10 + i, bytes([0x65 if i == 0 else 0x41, i]))
                            for i in range(4)
                        ]
                    for rtp_ts, seq, nal in batch:
                        rtp = build_rtp_packet(nal, rtp_ts, seq)
                        conn.sendall(struct.pack("!BBH", ord("$"), 0, len(rtp)) + rtp)
                    if conn_idx == 0:
                        time.sleep(0.02)
                        break
                    # Wait briefly for TEARDOWN.
                    self._read_request(conn)
                    break
                elif method == "TEARDOWN":
                    conn.sendall(f"RTSP/1.0 200 OK\r\nCSeq: {cseq}\r\nSession: {session_id}\r\n\r\n".encode())
                    break
        finally:
            conn.close()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            idx = self.connections
            self.connections += 1
            self._handle_client(conn, idx)


def run_cli(cli: str, args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        [cli, *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"CLI failed ({proc.returncode}): {[cli, *args]}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def main() -> int:
    if len(sys.argv) != 4:
        print("usage: cli_smoke.py <lmflow-cli> <plugin-dir> <pipeline.yaml>", file=sys.stderr)
        return 2
    cli, plugin_dir, pipeline_yaml = sys.argv[1], sys.argv[2], sys.argv[3]
    env = os.environ.copy()
    env["LMFLOW_KERNEL_PATH"] = plugin_dir

    # 1. Verify kernel discovery and static contract probing.
    kernels_proc = run_cli(cli, ["kernels", "--json", "--contracts"], env)
    kernels_payload = json.loads(kernels_proc.stdout)
    rtsp_entry = next((k for k in kernels_payload["kernels"] if k["name"] == "RtspSource"), None)
    assert rtsp_entry is not None, f"RtspSource not discovered: {kernels_payload}"
    contract = rtsp_entry["contract"]
    assert contract["inputs"] == [], f"unexpected inputs: {contract}"
    assert len(contract["outputs"]) == 1, f"unexpected outputs: {contract}"
    assert contract["outputs"][0]["type"] == "Bytes", f"unexpected output type: {contract}"

    # 2. Verify check-config and live end-to-end run with reconnect + --trace + --diag-dot.
    server = MockTcpRtspServer()
    server.start()
    try:
        rtsp_url = f"rtsp://127.0.0.1:{server.port}/live"
        run_cli(
            cli,
            [
                "check-config",
                pipeline_yaml,
                "--",
                f"rtsp_url={rtsp_url}",
                "transport=tcp",
                "max_frames=6",
            ],
            env,
        )

        with tempfile.TemporaryDirectory(prefix="lmflow-rtsp-smoke-") as tmp:
            trace_path = os.path.join(tmp, "rtsp.trace.json")
            dot_path = os.path.join(tmp, "rtsp.diag.dot")
            run_proc = run_cli(
                cli,
                [
                    "run",
                    pipeline_yaml,
                    "--json",
                    "--trace",
                    trace_path,
                    "--diag-dot",
                    dot_path,
                    "--",
                    f"rtsp_url={rtsp_url}",
                    "transport=tcp",
                    "max_frames=6",
                ],
                env,
            )
            result = json.loads(run_proc.stdout)
            assert result["ok"] is True, result
            counters = result.get("counters", {})
            assert counters.get("rtsp.frames") == 6, counters
            assert counters.get("rtsp.reconnects", 0) >= 1, counters
            assert counters.get("rtsp.bytes", 0) > 0, counters
            assert server.connections >= 2, f"expected reconnect, got {server.connections} connections"

            # Verify trace JSON & diagnostic DOT graph.
            with open(trace_path, "r", encoding="utf-8") as f:
                trace = json.load(f)
            assert isinstance(trace, dict) and "traceEvents" in trace, trace
            assert len(trace["traceEvents"]) > 0, "expected non-empty trace events"

            with open(dot_path, "r", encoding="utf-8") as f:
                dot = f.read()
            assert "rtsp_in" in dot and "latest_sink" in dot, dot
    finally:
        server.stop()

    print("rtsp_cli_smoke: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
