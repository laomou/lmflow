#!/usr/bin/env python3
"""Zero-dependency RFC 2326 / RFC 3550 / RFC 6184 H.264 RTSP test server.

Designed as an out-of-the-box local camera source for LMFlow RTSP and Voice
Assistant demos. Works with zero external dependencies (ships an embedded
160x90 Constrained Baseline H.264 SMPTE color-bars keyframe) and automatically
generates an animated test-pattern clip when `ffmpeg` is available on PATH.

Examples:
  # Serve an animated H.264 stream on rtsp://127.0.0.1:8554/cam
  python3 lmflow/examples/rtsp/mock_rtsp_server.py --port 8554

  # Serve a custom Annex-B .h264 file or .mp4 clip in a loop
  python3 lmflow/examples/rtsp/mock_rtsp_server.py --input clip.mp4 --port 8554

  # Finite deterministic run for CI smoke tests (ephemeral port written to file)
  python3 lmflow/examples/rtsp/mock_rtsp_server.py --port 0 --port-file /tmp/rtsp.port --max-frames 30
"""

from __future__ import annotations

import argparse
import base64
import os
import shutil
import signal
import socket
import struct
import subprocess
import threading
import time
from typing import List, Optional, Tuple

# Valid 160x90 Constrained Baseline H.264 Annex-B SMPTE color-bars frame
# (NAL units: SPS=7, PPS=8, IDR=5; zero SEI; 469 bytes). Decodes cleanly with
# FFmpeg / VideoToolbox / MediaCodec even when no ffmpeg CLI is installed.
BUILTIN_H264_ANNEXB_B64 = (
    "AAAAAWdCwB7aCjfkwFqBAQKgAAADACAAAAMDweLF1AAAAAFozgRLIAAAAAFliIQL8mKAAIhk"
    "RBEDhfiAAGALEVEQRigG0RigACEnHAAEWyOAAIncRBEDhfiAAGALEVEQRim0RigACEDHAAEW"
    "yOAAI50RBEDhfiAAGALEVEQRim0RigACEbHAAEWyOAAInddPT09PT09PT09dPT09PT09PT0/"
    "/8fgtBRigAE8QBIirB4ZkHhmdNMXg8+Ai4PDMg8MzppnW0U4DkyOWEUhAACYZbbeDkAzIOQD"
    "Mi8AQpNoRX4Ai7YgTODkAzIgEydZUinAcSMpYS0IAASDrFsW8HEAjIOIBGRWA4kZHmgI3Ftv"
    "BxAIyDoRkWi/nbb8UyAOAATDFlSwgEqMsHQjIOhGdtsVEgOthSwgQdDBR4TJ4TPTT+P/hwWC"
    "HwPBmQHHnkzXNBMvlgeRc2EAw/8FnisUghOJJkp+lsSEyeTN+AYB/wVi94gqCxcZwmc8Jmv8"
    "Ax/8FnTh6xECZCVjaUq43rwDAP+CowpiAJJdi3weGZHhmfwDh/wWd6AEW+PDM+RBEIBUCIQD"
    "AP9EUMimZgoU1MwUxCDlmYKvTMFYpiC8p5njWNDS0tKKAAIBuA=="
)


def parse_annexb_nals(data: bytes) -> List[bytes]:
    """Split an Annex-B H.264 bitstream into raw NAL unit byte slices."""
    nals: List[bytes] = []
    n = len(data)
    i = 0
    while i < n:
        if i + 4 <= n and data[i : i + 4] == b"\x00\x00\x00\x01":
            sc = 4
        elif i + 3 <= n and data[i : i + 3] == b"\x00\x00\x01":
            sc = 3
        else:
            i += 1
            continue
        start = i + sc
        j = start
        while j < n:
            if j + 4 <= n and data[j : j + 4] == b"\x00\x00\x00\x01":
                break
            if j + 3 <= n and data[j : j + 3] == b"\x00\x00\x01":
                break
            j += 1
        nal = data[start:j]
        if nal:
            nals.append(nal)
        i = j
    return nals


def group_access_units(nals: List[bytes]) -> Tuple[Optional[bytes], Optional[bytes], List[List[bytes]]]:
    """Group NAL units into per-frame access units and extract first SPS/PPS."""
    sps: Optional[bytes] = None
    pps: Optional[bytes] = None
    aus: List[List[bytes]] = []
    pending_non_vcl: List[bytes] = []

    for nal in nals:
        nal_type = nal[0] & 0x1F
        if nal_type == 7 and sps is None:
            sps = nal
        elif nal_type == 8 and pps is None:
            pps = nal
        if nal_type in (6, 9):
            continue
        if nal_type in (7, 8):
            pending_non_vcl.append(nal)
        elif nal_type in (1, 5):
            au = pending_non_vcl + [nal]
            pending_non_vcl = []
            aus.append(au)

    if not aus:
        raise ValueError("H.264 stream contains no VCL (IDR/non-IDR) frames")
    return sps, pps, aus


def synthesize_animated_h264(width: int, height: int, fps: float, seconds: float) -> Optional[bytes]:
    """Use ffmpeg (if installed) to generate a short looping H.264 clip."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    gop = max(1, int(round(fps)))
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size={width}x{height}:rate={fps:.2f}:duration={seconds:.2f}",
        "-c:v",
        "libx264",
        "-profile:v",
        "baseline",
        "-level",
        "3.1",
        "-pix_fmt",
        "yuv420p",
        "-g",
        str(gop),
        "-keyint_min",
        str(gop),
        "-x264-params",
        "cabac=0:ref=1:bframes=0:scenecut=0:repeat-headers=1:crf=28:info=0",
        "-bsf:v",
        "h264_mp4toannexb",
        "-f",
        "h264",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15, check=False)
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def transcode_input_to_h264(path: str) -> bytes:
    """Load an Annex-B .h264 file directly or convert media via ffmpeg."""
    lower = path.lower()
    if lower.endswith((".h264", ".264")):
        with open(path, "rb") as fh:
            return fh.read()
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(f"Reading non-raw H.264 file '{path}' requires ffmpeg on PATH")
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        path,
        "-an",
        "-c:v",
        "libx264",
        "-profile:v",
        "baseline",
        "-pix_fmt",
        "yuv420p",
        "-x264-params",
        "cabac=0:ref=1:bframes=0:repeat-headers=1:crf=26:info=0",
        "-bsf:v",
        "h264_mp4toannexb",
        "-f",
        "h264",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(f"ffmpeg failed to extract H.264 from {path}: {proc.stderr.decode(errors='replace')}")
    return proc.stdout


def packetize_h264_au(
    au: List[bytes],
    seq: int,
    rtp_ts: int,
    ssrc: int = 0x4C4D464C,
    payload_type: int = 96,
    mtu: int = 1200,
) -> Tuple[List[bytes], int]:
    """RFC 6184 RTP packetizer supporting Single NAL and FU-A fragmentation."""
    raw_payloads: List[bytes] = []
    for nal in au:
        if len(nal) <= mtu:
            raw_payloads.append(nal)
        else:
            nal_hdr = nal[0]
            f_nri = nal_hdr & 0xE0
            nal_type = nal_hdr & 0x1F
            fu_indicator = f_nri | 28  # FU-A
            offset = 1
            chunk_max = mtu - 2
            while offset < len(nal):
                end = min(len(nal), offset + chunk_max)
                is_start = offset == 1
                is_end = end >= len(nal)
                fu_header = nal_type | (0x80 if is_start else 0x00) | (0x40 if is_end else 0x00)
                raw_payloads.append(bytes([fu_indicator, fu_header]) + nal[offset:end])
                offset = end

    packets: List[bytes] = []
    total = len(raw_payloads)
    for idx, payload in enumerate(raw_payloads):
        marker = 1 if idx == total - 1 else 0
        header = struct.pack(
            "!BBHII",
            0x80,
            (marker << 7) | (payload_type & 0x7F),
            seq & 0xFFFF,
            rtp_ts & 0xFFFFFFFF,
            ssrc & 0xFFFFFFFF,
        )
        packets.append(header + payload)
        seq = (seq + 1) & 0xFFFF
    return packets, seq


class MockRtspServer:
    def __init__(
        self,
        host: str,
        port: int,
        stream_path: str,
        aus: List[List[bytes]],
        sps: Optional[bytes],
        pps: Optional[bytes],
        fps: float,
        max_frames: int,
        username: str = "",
        password: str = "",
    ) -> None:
        self.host = host
        self.requested_port = port
        self.stream_path = stream_path if stream_path.startswith("/") else "/" + stream_path
        self.aus = aus
        self.sps = sps
        self.pps = pps
        self.fps = max(1.0, fps)
        self.max_frames = max_frames
        self.username = username
        self.password = password
        self._stop = threading.Event()
        self._sock: Optional[socket.socket] = None
        self.bound_port: int = 0
        self._threads: List[threading.Thread] = []

    def _sprop_param(self) -> str:
        parts = []
        if self.sps:
            parts.append(base64.b64encode(self.sps).decode("ascii"))
        if self.pps:
            parts.append(base64.b64encode(self.pps).decode("ascii"))
        return ",".join(parts)

    def _build_sdp(self) -> str:
        fmtp = "a=fmtp:96 packetization-mode=1"
        sprop = self._sprop_param()
        if sprop:
            fmtp += f"; sprop-parameter-sets={sprop}"
        lines = [
            "v=0",
            f"o=- 0 0 IN IP4 {self.host}",
            "s=LMFlow Mock RTSP Camera",
            f"c=IN IP4 {self.host}",
            "t=0 0",
            "m=video 0 RTP/AVP 96",
            "a=rtpmap:96 H264/90000",
            fmtp,
            "a=control:trackID=0",
            "",
        ]
        return "\r\n".join(lines)

    def _check_auth(self, headers: dict) -> bool:
        if not self.username:
            return True
        auth = headers.get("authorization", "")
        expected = "Basic " + base64.b64encode(f"{self.username}:{self.password}".encode("utf-8")).decode("ascii")
        return auth.strip() == expected

    def start(self) -> int:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.host, self.requested_port))
        srv.listen(8)
        srv.settimeout(0.25)
        self._sock = srv
        self.bound_port = srv.getsockname()[1]
        return self.bound_port

    def stop(self) -> None:
        self._stop.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        for t in self._threads:
            t.join(timeout=1.5)

    def serve_forever(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            t = threading.Thread(target=self._handle_client, args=(conn,), daemon=True)
            t.start()
            self._threads.append(t)

    @staticmethod
    def _recv_rtsp_request(conn: socket.socket, stop: threading.Event) -> Optional[Tuple[str, str, dict]]:
        buf = bytearray()
        conn.settimeout(0.25)
        while not stop.is_set():
            try:
                chunk = conn.recv(4096)
            except socket.timeout:
                continue
            except OSError:
                return None
            if not chunk:
                return None
            buf.extend(chunk)
            idx = buf.find(b"\r\n\r\n")
            if idx != -1:
                raw = bytes(buf[:idx]).decode("latin-1", errors="replace")
                lines = raw.split("\r\n")
                if not lines:
                    return None
                req_parts = lines[0].split()
                if len(req_parts) < 2:
                    return None
                method, uri = req_parts[0], req_parts[1]
                headers = {}
                for line in lines[1:]:
                    if ":" in line:
                        k, v = line.split(":", 1)
                        headers[k.strip().lower()] = v.strip()
                return method, uri, headers
        return None

    def _handle_client(self, conn: socket.socket) -> None:
        session_id = "LMFLOW01"
        playing = False
        rtp_channel = 0
        seq = 1
        rtp_ts = 0
        frame_step = max(1, int(round(90000.0 / self.fps)))
        frame_interval = 1.0 / self.fps
        frames_sent = 0
        next_frame_at = time.monotonic()

        try:
            while not self._stop.is_set():
                if not playing:
                    req = self._recv_rtsp_request(conn, self._stop)
                    if req is None:
                        break
                    method, _uri, headers = req
                    cseq = headers.get("cseq", "1")
                    if not self._check_auth(headers):
                        resp = (
                            f"RTSP/1.0 401 Unauthorized\r\n"
                            f"CSeq: {cseq}\r\n"
                            'WWW-Authenticate: Basic realm="lmflow"\r\n\r\n'
                        )
                        conn.sendall(resp.encode("ascii"))
                        continue

                    if method == "OPTIONS":
                        resp = (
                            f"RTSP/1.0 200 OK\r\n"
                            f"CSeq: {cseq}\r\n"
                            "Public: OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN\r\n\r\n"
                        )
                        conn.sendall(resp.encode("ascii"))
                    elif method == "DESCRIBE":
                        sdp = self._build_sdp()
                        sdp_bytes = sdp.encode("ascii")
                        resp = (
                            f"RTSP/1.0 200 OK\r\n"
                            f"CSeq: {cseq}\r\n"
                            "Content-Type: application/sdp\r\n"
                            f"Content-Length: {len(sdp_bytes)}\r\n\r\n"
                        ).encode("ascii") + sdp_bytes
                        conn.sendall(resp)
                    elif method == "SETUP":
                        transport = headers.get("transport", "RTP/AVP/TCP;unicast;interleaved=0-1")
                        if "interleaved=" in transport:
                            try:
                                seg = transport.split("interleaved=", 1)[1].split(";", 1)[0]
                                rtp_channel = int(seg.split("-", 1)[0])
                            except ValueError:
                                rtp_channel = 0
                        resp = (
                            f"RTSP/1.0 200 OK\r\n"
                            f"CSeq: {cseq}\r\n"
                            f"Transport: RTP/AVP/TCP;unicast;interleaved={rtp_channel}-{rtp_channel + 1}\r\n"
                            f"Session: {session_id}\r\n\r\n"
                        )
                        conn.sendall(resp.encode("ascii"))
                    elif method == "PLAY":
                        resp = (
                            f"RTSP/1.0 200 OK\r\n"
                            f"CSeq: {cseq}\r\n"
                            f"Session: {session_id}\r\n"
                            "Range: npt=0.000-\r\n\r\n"
                        )
                        conn.sendall(resp.encode("ascii"))
                        playing = True
                        next_frame_at = time.monotonic()
                    elif method == "TEARDOWN":
                        resp = f"RTSP/1.0 200 OK\r\nCSeq: {cseq}\r\nSession: {session_id}\r\n\r\n"
                        conn.sendall(resp.encode("ascii"))
                        break
                    else:
                        resp = f"RTSP/1.0 501 Not Implemented\r\nCSeq: {cseq}\r\n\r\n"
                        conn.sendall(resp.encode("ascii"))
                else:
                    if self.max_frames > 0 and frames_sent >= self.max_frames:
                        break
                    now = time.monotonic()
                    if now < next_frame_at:
                        time.sleep(min(0.02, next_frame_at - now))
                        continue
                    au = self.aus[frames_sent % len(self.aus)]
                    packets, seq = packetize_h264_au(au, seq=seq, rtp_ts=rtp_ts)
                    for pkt in packets:
                        interleaved = struct.pack("!BBH", 0x24, rtp_channel & 0xFF, len(pkt)) + pkt
                        conn.sendall(interleaved)
                    frames_sent += 1
                    rtp_ts = (rtp_ts + frame_step) & 0xFFFFFFFF
                    next_frame_at += frame_interval
        except OSError:
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-dependency RFC 2326/6184 H.264 RTSP test server for LMFlow.")
    ap.add_argument("--host", default="127.0.0.1", help="Bind IP address (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8554, help="TCP port (0 for ephemeral, default: 8554)")
    ap.add_argument("--path", default="/cam", help="RTSP stream path (default: /cam)")
    ap.add_argument("--fps", type=float, default=15.0, help="Stream frame rate (default: 15.0)")
    ap.add_argument("--width", type=int, default=320, help="Animated test pattern width when ffmpeg is available")
    ap.add_argument("--height", type=int, default=180, help="Animated test pattern height when ffmpeg is available")
    ap.add_argument("--clip-seconds", type=float, default=2.0, help="Loop duration for generated animated H.264 clip")
    ap.add_argument("--max-frames", type=int, default=0, help="Frames per client session (0 = infinite loop)")
    ap.add_argument("--input", default="", help="Optional .h264 or media file to stream in a loop")
    ap.add_argument("--static-only", action="store_true", help="Always use built-in zero-dep 160x90 SMPTE keyframe")
    ap.add_argument("--username", default="", help="Optional HTTP Basic auth username")
    ap.add_argument("--password", default="", help="Optional HTTP Basic auth password")
    ap.add_argument("--port-file", default="", help="Write bound TCP port atomically to this file once ready")
    args = ap.parse_args()

    source_desc = "built-in 160x90 SMPTE H.264 keyframe"
    if args.input:
        annexb = transcode_input_to_h264(args.input)
        source_desc = f"file:{args.input}"
    elif not args.static_only:
        generated = synthesize_animated_h264(args.width, args.height, args.fps, args.clip_seconds)
        if generated:
            annexb = generated
            source_desc = f"ffmpeg animated testsrc2 ({args.width}x{args.height}@{args.fps:.1f}fps)"
        else:
            annexb = base64.b64decode(BUILTIN_H264_ANNEXB_B64)
    else:
        annexb = base64.b64decode(BUILTIN_H264_ANNEXB_B64)

    nals = parse_annexb_nals(annexb)
    sps, pps, aus = group_access_units(nals)

    server = MockRtspServer(
        host=args.host,
        port=args.port,
        stream_path=args.path,
        aus=aus,
        sps=sps,
        pps=pps,
        fps=args.fps,
        max_frames=args.max_frames,
        username=args.username,
        password=args.password,
    )
    bound_port = server.start()

    if args.port_file:
        tmp = f"{args.port_file}.tmp.{os.getpid()}"
        os.makedirs(os.path.dirname(os.path.abspath(args.port_file)), exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(f"{bound_port}\n")
        os.replace(tmp, args.port_file)

    url = f"rtsp://{args.host}:{bound_port}{server.stream_path}"
    print(f"[mock-rtsp] listening on {url} ({len(aus)} unique H.264 access unit(s), {source_desc})", flush=True)

    def _on_signal(_signum: int, _frame: object) -> None:
        server.stop()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    try:
        server.serve_forever()
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
