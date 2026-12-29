#!/usr/bin/env python3
"""Host-side UNIX domain socket proxy for `examples/programbench/pbdocker`.

Why: On HPC nodes without Docker (e.g., Babel), Miles runs inside `miles_dev.sif`
(Apptainer) and cannot nest `apptainer instance start`. This lightweight stdlib-only
server runs on the compute node HOST OS, listens on a local UNIX socket mounted into
`miles_dev.sif` via `--bind /scratch`, and executes host-side `pbdocker` with full
binary stdin/stdout/stderr streaming and clean child process-group teardown on disconnect.

Wire protocol (big-endian `!BI` header: 1-byte type + 4-byte length):
  C -> S: 0x01 REQ (JSON: argv, env, cwd)
          0x02 STDIN_DATA (raw bytes)
          0x03 STDIN_EOF (empty)
  S -> C: 0x04 STDOUT_DATA (raw bytes)
          0x05 STDERR_DATA (raw bytes)
          0x06 EXIT (4-byte signed int returncode)
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import socketserver
import struct
import subprocess
import sys
import threading
from pathlib import Path

MSG_REQ = 1
MSG_STDIN_DATA = 2
MSG_STDIN_EOF = 3
MSG_STDOUT_DATA = 4
MSG_STDERR_DATA = 5
MSG_EXIT = 6

HDR = struct.Struct("!BI")
CHUNK_SIZE = 65536

# Only forward safe, non-container-polluting env vars from container clients to host pbdocker.
SAFE_ENV_KEYS = frozenset({
    "PBDOCKER_ROOT",
    "PBDOCKER_APPTAINER",
    "PBDOCKER_APPTAINER_TMPDIR",
    "PBDOCKER_APPTAINER_CACHEDIR",
    "HF_TOKEN",
    "USER",
})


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


def send_frame(sock: socket.socket, lock: threading.Lock, mtype: int, payload: bytes = b"") -> bool:
    frame = HDR.pack(mtype, len(payload)) + payload
    with lock:
        try:
            sock.sendall(frame)
            return True
        except OSError:
            return False


class PBDockerProxyServer(socketserver.ThreadingUnixStreamServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128

    def __init__(self, sock_path: str, pbdocker_bin: str):
        self.pbdocker_bin = pbdocker_bin
        super().__init__(sock_path, PBDockerProxyHandler)


class PBDockerProxyHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        sock: socket.socket = self.request
        send_lock = threading.Lock()
        first = recv_frame(sock)
        if first is None or first[0] != MSG_REQ:
            return
        try:
            req = json.loads(first[1].decode("utf-8"))
        except Exception as exc:
            send_frame(sock, send_lock, MSG_STDERR_DATA, f"pbdocker_proxy: invalid REQ: {exc}\n".encode())
            send_frame(sock, send_lock, MSG_EXIT, struct.pack("!i", 1))
            return

        argv = [str(a) for a in (req.get("argv") or [])]
        req_env = req.get("env") or {}
        cwd = req.get("cwd") or None
        if cwd and not os.path.isdir(cwd):
            cwd = None

        env = dict(os.environ)
        for k in (
            "SSL_CERT_FILE",
            "SSL_CERT_DIR",
            "CURL_CA_BUNDLE",
            "REQUESTS_CA_BUNDLE",
            "NODE_EXTRA_CA_CERTS",
            "GIT_SSL_CAINFO",
            "PIP_CERT",
            "XDG_RUNTIME_DIR",
            "DBUS_SESSION_BUS_ADDRESS",
            "PYTHONPATH",
        ):
            env.pop(k, None)
        for k, v in req_env.items():
            if k in SAFE_ENV_KEYS and isinstance(v, str) and v:
                env[k] = v

        cmd = [self.server.pbdocker_bin, *argv]
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                cwd=cwd,
                start_new_session=True,
            )
        except Exception as exc:
            send_frame(sock, send_lock, MSG_STDERR_DATA, f"pbdocker_proxy: spawn failed: {exc}\n".encode())
            send_frame(sock, send_lock, MSG_EXIT, struct.pack("!i", 127))
            return

        aborted = threading.Event()

        def kill_proc_group() -> None:
            aborted.set()
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

        def pump_stdin() -> None:
            assert proc.stdin is not None
            try:
                while True:
                    frame = recv_frame(sock)
                    if frame is None:
                        # Client died abruptly (e.g. timeout SIGKILL); abort host child.
                        if proc.poll() is None:
                            kill_proc_group()
                        break
                    mtype, data = frame
                    if mtype == MSG_STDIN_DATA:
                        if data:
                            try:
                                proc.stdin.write(data)
                                proc.stdin.flush()
                            except BrokenPipeError:
                                pass
                    elif mtype == MSG_STDIN_EOF:
                        break
            except OSError:
                if proc.poll() is None:
                    kill_proc_group()
            finally:
                try:
                    proc.stdin.close()
                except Exception:
                    pass

        def pump_out(stream, mtype: int) -> None:
            try:
                while True:
                    data = stream.read(CHUNK_SIZE)
                    if not data:
                        break
                    if not send_frame(sock, send_lock, mtype, data):
                        kill_proc_group()
                        break
            except Exception:
                pass
            finally:
                try:
                    stream.close()
                except Exception:
                    pass

        t_in = threading.Thread(target=pump_stdin, daemon=True)
        t_out = threading.Thread(target=pump_out, args=(proc.stdout, MSG_STDOUT_DATA), daemon=True)
        t_err = threading.Thread(target=pump_out, args=(proc.stderr, MSG_STDERR_DATA), daemon=True)
        t_in.start()
        t_out.start()
        t_err.start()

        rc = proc.wait()
        t_out.join(timeout=30)
        t_err.join(timeout=30)
        if not aborted.is_set():
            send_frame(sock, send_lock, MSG_EXIT, struct.pack("!i", rc))
        try:
            sock.shutdown(socket.SHUT_WR)
        except OSError:
            pass
        t_in.join(timeout=2)


def main() -> int:
    user = os.environ.get("USER") or "user"
    default_sock = os.environ.get("PBDOCKER_PROXY_SOCK", f"/scratch/{user}/pbdocker_proxy/pbdocker.sock")
    default_bin = str(Path(__file__).resolve().parent / "pbdocker")

    ap = argparse.ArgumentParser(description="Host-side UNIX socket proxy for pbdocker")
    ap.add_argument("--socket", default=default_sock, help="UNIX socket path")
    ap.add_argument("--pbdocker", default=default_bin, help="Path to host pbdocker executable")
    args = ap.parse_args()

    sock_path = Path(args.socket)
    sock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(sock_path.parent, 0o700)
    except OSError:
        pass
    if sock_path.exists():
        sock_path.unlink()

    srv = PBDockerProxyServer(str(sock_path), args.pbdocker)
    os.chmod(sock_path, 0o600)

    def _handle_sig(signum, _frame):
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    print(f"[pbdocker_proxy] listening on {sock_path} -> {args.pbdocker} (pid={os.getpid()})", flush=True)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
        sock_path.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
