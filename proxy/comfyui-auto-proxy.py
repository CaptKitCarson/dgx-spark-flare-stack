#!/usr/bin/env python3
"""Auto-waking HTTP + WebSocket reverse proxy for ComfyUI on the second DGX Spark.

Runs on spark-secondary (the ComfyUI / video machine) and listens on
COMFY_LISTEN_HOST:COMFY_LISTEN_PORT (default 0.0.0.0:8188), forwarding to ComfyUI
on 127.0.0.1:COMFY_BACKEND_PORT (default 8187).

- In TP2 steady state both Sparks run tensor-parallel Flare and ComfyUI is stopped,
  so the GPU has full memory headroom for the LLM.
- When a client (CLI, UI, or browser) hits :8188 while :8187 is down, this proxy
  triggers `sparks-mode.sh tp1-fast` on spark-primary over SSH, which stops Flare
  TP2 (~15s), starts ComfyUI on :8187 (~15s), and boots Flare TP1 asynchronously.
  The incoming request is held (~30s) and then forwarded transparently.
- After COMFY_IDLE_RETURN_MIN minutes (default 30) with an empty ComfyUI queue, zero
  open WebSockets, zero HTTP traffic, an idle LLM (LLM_QUIET_S quiet window via
  FLARE_STATS_URL), and no active video-window lease, the idle thread unloads
  ComfyUI models and asks spark-primary to switch the pair back to TP2
  (`sparks-mode.sh can-auto-tp2`, then `sparks-mode.sh tp2`).
- Read-only status/queue probes (/_proxy/status, /_proxy/queue, /system_stats) and
  configured passive monitoring IPs (COMFY_PASSIVE_IPS) never wake ComfyUI and never
  reset the idle timer.
- Stdlib only (socket/select/threading/http.client).

Environment:
  SPARK_PRIMARY_HOST     host that runs sparks-mode.sh and the Flare proxy (default spark-primary)
  STACK_SCRIPTS_DIR      directory holding sparks-mode.sh (default $HOME/dgx-spark-flare-stack/scripts)
  FLARE_STATS_URL        Flare proxy stats endpoint (default http://spark-primary:8000/_proxy/stats)
  COMFY_LISTEN_HOST      listen address (default 0.0.0.0)
  COMFY_LISTEN_PORT      listen port (default 8188)
  COMFY_BACKEND_PORT     ComfyUI port (default 8187)
  COMFY_PASSIVE_IPS      comma-separated monitoring IPs that never wake ComfyUI (default empty)
  COMFY_IDLE_RETURN_MIN  idle minutes before auto-return to TP2 (default 30)
  LLM_QUIET_S            LLM quiet window in seconds before auto-return (default 90)
  COMFY_WAKE_TIMEOUT_S   wake timeout in seconds (default 180)
"""
from __future__ import annotations

import http.client
import json
import os
import select
import shlex
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _env(name, default=""):
    return os.environ.get(name, default).strip()


LISTEN_HOST = _env("COMFY_LISTEN_HOST", "0.0.0.0")
LISTEN_PORT = int(_env("COMFY_LISTEN_PORT", "8188"))
BACKEND_HOST = "127.0.0.1"
BACKEND_PORT = int(_env("COMFY_BACKEND_PORT", "8187"))
SPARK_PRIMARY_HOST = _env("SPARK_PRIMARY_HOST", "spark-primary")
STACK_SCRIPTS_DIR = _env("STACK_SCRIPTS_DIR", os.path.expanduser("~/dgx-spark-flare-stack/scripts"))
SPARKS_MODE = os.path.join(STACK_SCRIPTS_DIR, "sparks-mode.sh")
PRIMARY_SSH = ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", SPARK_PRIMARY_HOST]
IDLE_RETURN_MIN = int(_env("COMFY_IDLE_RETURN_MIN", "30"))
FLARE_STATS_URL = _env("FLARE_STATS_URL", "http://spark-primary:8000/_proxy/stats")
LLM_QUIET_S = int(_env("LLM_QUIET_S", "90"))
WAKE_TIMEOUT_S = int(_env("COMFY_WAKE_TIMEOUT_S", "180"))
# Passive read-only status/probe endpoints must NEVER wake ComfyUI or reset the idle
# timer (e.g. a monitoring dashboard polling /system_stats from a fixed IP every few seconds).
PASSIVE_GET_PATHS = {"/system_stats", "/queue", "/prompt", "/favicon.ico"}
PASSIVE_POST_PATHS = {"/free", "/interrupt"}
# Monitoring hosts that hold passive /ws connections or poll read-only endpoints: never
# wake ComfyUI on GET/WS from these IPs and never let their passive connections block idle return.
PASSIVE_CLIENT_IPS = {ip.strip() for ip in _env("COMFY_PASSIVE_IPS").split(",") if ip.strip()}
HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade",
}

_state_lock = threading.Lock()
_wake_lock = threading.Lock()
_last_active = time.monotonic()
_active_ws = 0
_active_http = 0
_waking = False


def log(*parts: object) -> None:
    print(time.strftime("%F %T"), *parts, file=sys.stderr, flush=True)


def touch_activity() -> None:
    global _last_active
    with _state_lock:
        _last_active = time.monotonic()


def backend_up(timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(f"http://{BACKEND_HOST}:{BACKEND_PORT}/system_stats", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def backend_queue_empty() -> bool:
    try:
        with urllib.request.urlopen(f"http://{BACKEND_HOST}:{BACKEND_PORT}/queue", timeout=3.0) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
            return not data.get("queue_running") and not data.get("queue_pending")
    except Exception:
        return False


def ensure_awake(client_ip: str, path: str) -> bool:
    """If the ComfyUI backend is down, trigger the TP2 -> TP1 fast-wake on spark-primary
    and wait until :8187 is up."""
    global _waking
    if backend_up(timeout=1.5):
        return True
    with _wake_lock:
        if backend_up(timeout=1.5):
            return True
        _waking = True
        try:
            reason = f"ComfyUI {client_ip} ({path[:40]})"
            log("WAKE start:", reason)
            t0 = time.monotonic()
            # Fast TP2 -> TP1 switch on spark-primary: stops Flare TP2, starts ComfyUI
            # on :8187, boots Flare TP1 asynchronously.
            cmd = PRIMARY_SSH + [f"bash {shlex.quote(SPARKS_MODE)} tp1-fast {shlex.quote(reason)}"]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=WAKE_TIMEOUT_S)
            if proc.returncode != 0:
                log("WAKE spark-primary failed rc=%s out=%s err=%s" % (proc.returncode, proc.stdout[-300:], proc.stderr[-300:]))
            deadline = t0 + WAKE_TIMEOUT_S
            while time.monotonic() < deadline:
                if backend_up(timeout=2.0):
                    touch_activity()
                    log("WAKE ready after %.1fs" % (time.monotonic() - t0))
                    return True
                time.sleep(2.0)
            log("WAKE timed out after %.1fs" % (time.monotonic() - t0))
            return False
        except Exception as exc:
            log("WAKE error:", exc)
            return False
        finally:
            _waking = False


def flare_llm_busy() -> tuple[bool, str]:
    """Return (True, reason) if the Flare proxy on spark-primary has in-flight requests
    or completed one within the LLM_QUIET_S quiet window."""
    try:
        with urllib.request.urlopen(FLARE_STATS_URL, timeout=3.0) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        in_flight = data.get("in_flight") or []
        if in_flight:
            who = ", ".join(sorted({str(x.get("ip") or "client") for x in in_flight}))
            return True, f"{len(in_flight)} LLM req(s) in flight ({who})"
        recent = data.get("recent") or []
        if recent and LLM_QUIET_S > 0:
            last_ts = float(recent[-1].get("ts") or 0.0)
            age = time.time() - last_ts
            if 0.0 <= age < LLM_QUIET_S:
                who = str(recent[-1].get("ip") or "client")
                return True, f"recent LLM turn {age:.0f}s ago by {who} (<{LLM_QUIET_S}s quiet window)"
    except Exception:
        pass
    return False, ""


def idle_return_loop() -> None:
    """Return the Sparks from TP1 -> TP2 after IDLE_RETURN_MIN minutes of ComfyUI inactivity."""
    while True:
        time.sleep(60)
        try:
            with _state_lock:
                idle_s = time.monotonic() - _last_active
                busy = _active_ws > 0 or _active_http > 0 or _waking
            if busy or idle_s < IDLE_RETURN_MIN * 60:
                continue
            if not backend_up(timeout=2.0):
                continue
            if not backend_queue_empty():
                touch_activity()
                continue
            llm_busy, why = flare_llm_busy()
            if llm_busy:
                log("IDLE deferred: LLM busy (%s)" % why)
                touch_activity()
                continue
            # Ask spark-primary whether auto-return is allowed (not pinned, no video-window
            # lease, no maintenance flag, TP2 exists).
            check = subprocess.run(
                PRIMARY_SSH + ["bash", shlex.quote(SPARKS_MODE), "can-auto-tp2"],
                capture_output=True, text=True, timeout=15,
            )
            if check.returncode != 0 or check.stdout.strip() != "YES":
                continue
            # Double-check activity did not arrive during the SSH check.
            with _state_lock:
                if (time.monotonic() - _last_active) < IDLE_RETURN_MIN * 60 or _active_ws > 0 or _active_http > 0:
                    continue
            if not backend_queue_empty():
                touch_activity()
                continue
            log("IDLE %.0fm reached -> returning to TP2" % (idle_s / 60.0))
            try:
                req = urllib.request.Request(
                    f"http://{BACKEND_HOST}:{BACKEND_PORT}/free",
                    data=b'{"unload_models":true,"free_memory":true}',
                    headers={"Content-Type": "application/json"},
                )
                urllib.request.urlopen(req, timeout=10).read()
            except Exception:
                pass
            subprocess.run(
                PRIMARY_SSH + [f"bash {shlex.quote(SPARKS_MODE)} tp2 {shlex.quote(f'ComfyUI idle {IDLE_RETURN_MIN}m')}"],
                capture_output=True, text=True, timeout=900,
            )
        except Exception as exc:
            log("IDLE loop error:", exc)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args: object) -> None:
        pass

    def _send_json(self, status: int, payload: dict, extra_headers: dict[str, str] | None = None) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _proxy_status(self) -> None:
        """Non-waking status endpoint (also served as /_proxy/health)."""
        with _state_lock:
            idle_s = int(time.monotonic() - _last_active)
            ws = _active_ws
            http = _active_http
            waking = _waking
        self._send_json(200, {
            "proxy": "ok",
            "backend_up": backend_up(timeout=1.0),
            "waking": waking,
            "active_ws": ws,
            "active_http": http,
            "idle_seconds": idle_s,
            "idle_return_min": IDLE_RETURN_MIN,
            "llm_quiet_s": LLM_QUIET_S,
            "spark_primary": SPARK_PRIMARY_HOST,
            "sparks_mode": SPARKS_MODE,
        })

    def _tunnel_websocket(self) -> None:
        global _active_ws
        client_ip = self.client_address[0]
        passive_client = client_ip in PASSIVE_CLIENT_IPS
        if passive_client:
            if not backend_up(timeout=1.0):
                self._send_json(503, {"status": "standby", "mode": "tp2"}, {"Retry-After": "30"})
                return
        else:
            if not ensure_awake(client_ip, self.path):
                self._send_json(503, {"error": "ComfyUI wake failed or timed out"}, {"Retry-After": "15"})
                return
            with _state_lock:
                _active_ws += 1
        upstream = socket.create_connection((BACKEND_HOST, BACKEND_PORT), timeout=30)
        try:
            upstream.settimeout(None)
            req_lines = [f"{self.command} {self.path} {self.request_version}"]
            for k, v in self.headers.items():
                if k.lower() == "host":
                    req_lines.append(f"Host: {BACKEND_HOST}:{BACKEND_PORT}")
                else:
                    req_lines.append(f"{k}: {v}")
            req_bytes = ("\r\n".join(req_lines) + "\r\n\r\n").encode("latin-1")
            upstream.sendall(req_bytes)
            client_sock = self.connection
            socks = [client_sock, upstream]
            while True:
                readable, _, errored = select.select(socks, [], socks, 60.0)
                if errored:
                    break
                if not readable:
                    continue
                for s in readable:
                    data = s.recv(65536)
                    if not data:
                        return
                    if not passive_client:
                        touch_activity()
                    dst = upstream if s is client_sock else client_sock
                    dst.sendall(data)
        except OSError:
            pass
        finally:
            try:
                upstream.close()
            except OSError:
                pass
            if not passive_client:
                with _state_lock:
                    _active_ws -= 1
                touch_activity()

    def _forward(self) -> None:
        global _active_http
        if (self.headers.get("Upgrade") or "").lower() == "websocket":
            self._tunnel_websocket()
            return
        # Status / queue endpoints for local scripts and monitors (never wake ComfyUI
        # or touch the idle timer).
        if self.path in ("/_proxy/status", "/_proxy/health"):
            self._proxy_status()
            return
        if self.path == "/_proxy/queue":
            if not backend_up(timeout=1.0):
                self._send_json(200, {"queue_running": [], "queue_pending": []})
                return
            try:
                with urllib.request.urlopen(f"http://{BACKEND_HOST}:{BACKEND_PORT}/queue", timeout=3.0) as r:
                    data = r.read()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except Exception:
                self._send_json(200, {"queue_running": [], "queue_pending": []})
            return

        base_path = self.path.split("?", 1)[0]
        client_ip = self.client_address[0]
        is_passive = (
            (self.command in ("GET", "HEAD") and base_path in PASSIVE_GET_PATHS)
            or (self.command in ("GET", "HEAD") and client_ip in PASSIVE_CLIENT_IPS)
            or (self.command == "HEAD" and base_path == "/")
            or (self.command == "POST" and base_path in PASSIVE_POST_PATHS)
        )
        if is_passive:
            if not backend_up(timeout=1.0):
                if self.command == "GET" and base_path == "/queue":
                    self._send_json(200, {"queue_running": [], "queue_pending": []})
                elif self.command == "GET" and base_path == "/prompt":
                    self._send_json(200, {"exec_info": {"queue_remaining": 0}})
                elif self.command == "POST" and base_path in PASSIVE_POST_PATHS:
                    self._send_json(200, {})
                else:
                    status_str = "waking" if _waking else "standby"
                    self._send_json(
                        503,
                        {
                            "status": status_str,
                            "mode": "tp2",
                            "message": "ComfyUI asleep in TP2 mode; send POST /prompt, POST /upload/*, GET /object_info, or WS /ws to auto-wake",
                        },
                        {"Retry-After": "15" if _waking else "30"},
                    )
                return
            # Backend is already awake: proxy passive probes WITHOUT touching _last_active.
            try:
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length > 0 else None
                headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP and k.lower() != "host"}
                headers["Host"] = f"{BACKEND_HOST}:{BACKEND_PORT}"
                if body is not None:
                    headers["Content-Length"] = str(len(body))
                conn = http.client.HTTPConnection(BACKEND_HOST, BACKEND_PORT, timeout=30)
                try:
                    conn.request(self.command, self.path, body=body, headers=headers)
                    resp = conn.getresponse()
                    data = resp.read()
                    self.send_response(resp.status, resp.reason)
                    for k, v in resp.getheaders():
                        if k.lower() not in HOP and k.lower() != "content-length":
                            self.send_header(k, v)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    if self.command != "HEAD":
                        self.wfile.write(data)
                finally:
                    conn.close()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                try:
                    self._send_json(502, {"error": str(exc)[:300]})
                except OSError:
                    pass
            return

        touch_activity()
        with _state_lock:
            _active_http += 1
        try:
            if not ensure_awake(self.client_address[0], self.path):
                self._send_json(503, {"error": "ComfyUI wake failed or timed out"}, {"Retry-After": "15"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length > 0 else None
            headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP and k.lower() != "host"}
            headers["Host"] = f"{BACKEND_HOST}:{BACKEND_PORT}"
            if body is not None:
                headers["Content-Length"] = str(len(body))
            conn = http.client.HTTPConnection(BACKEND_HOST, BACKEND_PORT, timeout=600)
            try:
                conn.request(self.command, self.path, body=body, headers=headers)
                resp = conn.getresponse()
                data = resp.read()
                self.send_response(resp.status, resp.reason)
                for k, v in resp.getheaders():
                    if k.lower() not in HOP and k.lower() != "content-length":
                        self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            finally:
                conn.close()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            log("FORWARD error:", self.command, self.path, exc)
            try:
                self._send_json(502, {"error": str(exc)[:300]})
            except OSError:
                pass
        finally:
            with _state_lock:
                _active_http -= 1
            touch_activity()

    do_GET = do_POST = do_PUT = do_DELETE = do_HEAD = do_OPTIONS = _forward


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64


if __name__ == "__main__":
    threading.Thread(target=idle_return_loop, daemon=True).start()
    log(f"listening on {LISTEN_HOST}:{LISTEN_PORT} -> {BACKEND_HOST}:{BACKEND_PORT} "
        f"(idle_return={IDLE_RETURN_MIN}m, primary={SPARK_PRIMARY_HOST}, mode_script={SPARKS_MODE})")
    Server((LISTEN_HOST, LISTEN_PORT), Handler).serve_forever()