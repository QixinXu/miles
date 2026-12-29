#!/usr/bin/env python3
"""Container-side drop-in `PROGRAMBENCH_DOCKER_EXECUTABLE` client for `pbdocker_proxy_server.py`.

Connects to the host-mounted UNIX domain socket (`PBDOCKER_PROXY_SOCK`, default
`/scratch/$USER/pbdocker_proxy/pbdocker.sock`), forwards argv + binary stdin (when `-i`
is present) to host `pbdocker`, and streams binary stdout/stderr and exit code back.
"""
from __future__ import annotations

import json
import os
import socket
import struct
import sys
import threading

MSG_REQ = 1
MSG_STDIN_DATA = 2
MSG_STDIN_EOF = 3
MSG_STDOUT_DATA = 4
MSG_STDERR_DATA = 5
MSG_EXIT = 6

HDR = struct.Struct("!BI")
CHUNK_SIZE = 65536


def recv_exact(sock: socket.socket, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def recv_frame(sock: socket.socket) -> tuple[int, bytes] | None:
    raw_hdr = recv_exact(sock, HDR.size)
    if raw_hdr is None:
        return None
    mtype, length = HDR.unpack(raw_hdr)
    if length == 0:
        return mtype, b""
    payload = recv_exact(sock, length)
    if payload is None:
        return None
    return mtype, payload


def send_frame(sock: socket.socket, mtype: int, payload: bytes = b"") -> None:
    sock.sendall(HDR.pack(mtype, len(payload)) + payload)


def _needs_stdin(argv: list[str]) -> bool:
    if not argv or argv[0] != "exec":
        return False
    for a in argv[1:]:
        if a in ("-i", "--interactive", "-it", "-ti"):
            return True
        if not a.startswith("-"):
            break
    return False


def main() -> int:
    user = os.environ.get("USER") or "user"
    sock_path = os.environ.get("PBDOCKER_PROXY_SOCK") or f"/scratch/{user}/pbdocker_proxy/pbdocker.sock"
    argv = sys.argv[1:]

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.connect(sock_path)
    except OSError as exc:
        sys.stderr.write(f"pbdocker_proxy_client: cannot connect to {sock_path}: {exc}\n")
        return 125

    fwd_env = {
        k: os.environ[k]
        for k in (
            "PBDOCKER_ROOT",
            "PBDOCKER_APPTAINER",
            "PBDOCKER_APPTAINER_TMPDIR",
            "PBDOCKER_APPTAINER_CACHEDIR",
            "HF_TOKEN",
            "USER",
        )
        if os.environ.get(k)
    }
    req_bytes = json.dumps({"argv": argv, "env": fwd_env, "cwd": os.getcwd()}).encode("utf-8")
    send_frame(sock, MSG_REQ, req_bytes)

    def pump_stdin() -> None:
        try:
            if _needs_stdin(argv) and not sys.stdin.isatty():
                while True:
                    chunk = sys.stdin.buffer.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    send_frame(sock, MSG_STDIN_DATA, chunk)
            send_frame(sock, MSG_STDIN_EOF, b"")
        except OSError:
            pass

    t_in = threading.Thread(target=pump_stdin, daemon=True)
    t_in.start()

    rc = 1
    try:
        while True:
            frame = recv_frame(sock)
            if frame is None:
                break
            mtype, data = frame
            if mtype == MSG_STDOUT_DATA:
                sys.stdout.buffer.write(data)
                sys.stdout.buffer.flush()
            elif mtype == MSG_STDERR_DATA:
                sys.stderr.buffer.write(data)
                sys.stderr.buffer.flush()
            elif mtype == MSG_EXIT:
                rc = struct.unpack("!i", data)[0]
                break
    finally:
        sock.close()
    return rc


if __name__ == "__main__":
    sys.exit(main())
