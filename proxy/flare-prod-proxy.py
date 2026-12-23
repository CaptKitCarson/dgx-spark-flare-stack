#!/usr/bin/env python3
"""Production front for a Flare TP2 inference server on a 2x DGX Spark stack.

Listens on PROXY_HOST:PROXY_PORT (default 0.0.0.0:8000) and forwards OpenAI- and
Anthropic-style traffic to the Flare engine on FLARE_UPSTREAM_URL (default
http://127.0.0.1:8002).

Flare differs from a stock OpenAI-compatible server in ways consumers would hit.
This proxy closes those gaps:
- Flare serves one model name; clients use several. All known aliases map to the
  backend model, and responses are rewritten to report FLARE_CANONICAL_MODEL.
- Flare's Qwen recipe rejects effort "high" (xhigh, medium, low only), so "high"
  is normalized to xhigh. A request with no effort gets xhigh.
- Flare rejects `strict: true` tool schemas; the flag is dropped.
- Steering aliases (qwen4-35b-a3b-warmind) pin WARMIND steering_scale to 1.0.
  Auto aliases (qwen4-35b-a3b-auto, warmind-auto) route to the optional WARMIND
  gateway on WARMIND_UPSTREAM_URL; if no gateway is configured they fall back to
  the Flare engine with steering pinned to 1.0.
- Extra legacy client aliases can be supplied via EXTRA_MODEL_ALIASES.

Operational endpoints:
- /health           liveness probe (status, uptime, in-flight count)
- /_proxy/stats     TTFT percentiles (p50/p90/p95), prefix-cache hit rate,
                    token totals, and active requests
- /_proxy/drain     stop accepting new inference requests (POST or GET;
                    ?resume=1 clears the flag). SIGTERM/SIGINT drain in-flight
                    requests and then exit.

Environment:
  PROXY_HOST               listen address (default 0.0.0.0)
  PROXY_PORT               listen port (default 8000)
  FLARE_UPSTREAM_URL       Flare engine URL (default http://127.0.0.1:8002)
  WARMIND_UPSTREAM_URL     optional WARMIND gateway URL (default
                           http://127.0.0.1:4000; set empty to disable)
  FLARE_CANONICAL_MODEL    model name reported to clients (default qwen4-35b-a3b)
  FLARE_BACKEND_MODEL      model name the Flare engine serves (default Qwen4-35B-A3B)
  EXTRA_MODEL_ALIASES      comma-separated legacy client aliases
  MAX_MODEL_LEN            advertised context window (default 1048576)
  STACK_LOG_DIR            optional directory for the log file and state snapshot

Stdlib only. No auth, intended for a private LAN.
"""
import collections
import http.client
import json
import os
import re
import signal
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _env(name, default=""):
    return os.environ.get(name, default).strip()


PROXY_HOST = _env("PROXY_HOST", "0.0.0.0")
PROXY_PORT = int(_env("PROXY_PORT", "8000"))
FLARE_UPSTREAM_URL = _env("FLARE_UPSTREAM_URL", "http://127.0.0.1:8002")
WARMIND_UPSTREAM_URL = _env("WARMIND_UPSTREAM_URL", "http://127.0.0.1:4000")
CANONICAL = _env("FLARE_CANONICAL_MODEL", "qwen4-35b-a3b")
BACKEND_MODEL = _env("FLARE_BACKEND_MODEL", "Qwen4-35B-A3B")
EXTRA_MODEL_ALIASES = [a.strip() for a in _env("EXTRA_MODEL_ALIASES").split(",") if a.strip()]
STACK_LOG_DIR = _env("STACK_LOG_DIR")
MAX_MODEL_LEN = int(_env("MAX_MODEL_LEN", "1048576"))


def _split_target(url):
    parts = urllib.parse.urlsplit(url if "://" in url else "http://" + url)
    host = parts.hostname or "127.0.0.1"
    port = parts.port or (443 if parts.scheme == "https" else 80)
    return (host, port)


BACKEND = _split_target(FLARE_UPSTREAM_URL)
AUTO_BACKEND = _split_target(WARMIND_UPSTREAM_URL) if WARMIND_UPSTREAM_URL else None

# Names the Flare engine may report in the "model" field of its responses.
BACKEND_NAMES = tuple(dict.fromkeys(
    name.encode("utf-8") for name in (BACKEND_MODEL, CANONICAL, "Qwen4-35B-A3B")
))

WARMIND_ALIAS = "warmind-auto"
QWEN_CANONICAL = "qwen4-35b-a3b"
QWEN_ALIASES = (
    QWEN_CANONICAL,
    QWEN_CANONICAL + "-warmind",
    QWEN_CANONICAL + "-auto",
    WARMIND_ALIAS,
)
NEMOCHONK_ALIASES = (
    "nemochonk-nano-95b",
    "NemoChonk-Nano-95B-A7B-Preview",
    "mistral-5-nano",
)
STEERED_ALIASES = {CANONICAL + "-warmind", QWEN_CANONICAL + "-warmind"}
AUTO_ALIASES = {CANONICAL + "-auto", WARMIND_ALIAS, QWEN_CANONICAL + "-auto"}
ALIASES = list(dict.fromkeys(
    [CANONICAL, CANONICAL + "-warmind", CANONICAL + "-auto", WARMIND_ALIAS]
    + list(QWEN_ALIASES) + list(NEMOCHONK_ALIASES) + EXTRA_MODEL_ALIASES
))

DEFAULT_EFFORT = "xhigh"
CAPS_REFRESH_S = 15
_CAPS_CACHE = None
_CAPS_AT = 0.0
_CAPS_LOCK = threading.Lock()
HOP = {"connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade", "proxy-authenticate",
       "proxy-authorization", "host", "content-length"}
INFER_ROUTES = {"/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages"}

DRAINING = threading.Event()
DRAIN_TIMEOUT_S = int(_env("PROXY_DRAIN_TIMEOUT_S", "300"))
LOG_PATH = os.path.join(STACK_LOG_DIR, "flare-prod-proxy.log") if STACK_LOG_DIR else None
STATE_PATH = os.path.join(STACK_LOG_DIR, "flare-proxy-state.json") if STACK_LOG_DIR else None


class Telemetry:
    """Lightweight in-memory tracker for warm-turn TTFT and prefix-cache hit rate."""

    def __init__(self, window=200):
        self._lock = threading.Lock()
        self.started_at = time.time()
        self.requests = 0
        self.usage_requests = 0
        self.warm_requests = 0
        self.prompt_tokens = 0
        self.cached_tokens = 0
        self.completion_tokens = 0
        self.recent = collections.deque(maxlen=window)
        self.in_flight = {}
        self._seq = 0

    @staticmethod
    def parse_client(ua):
        u = (ua or "").lower()
        if not u:
            return "unknown"
        if "claude" in u or "anthropic" in u:
            return "Claude / Worker"
        if "openai" in u:
            return "OpenAI SDK"
        if "opencode" in u:
            return "OpenCode"
        if "curl" in u:
            return "curl"
        if "python" in u or "httpx" in u or "urllib" in u:
            return "Python"
        if "node" in u or "undici" in u:
            return "Node.js"
        return (ua or "unknown").split("/")[0][:24]

    def begin(self, ip, route, model, stream, ua="", meta=None):
        with self._lock:
            self._seq += 1
            rid = self._seq
            self.in_flight[rid] = {
                "id": rid,
                "ip": ip,
                "client": self.parse_client(ua),
                "route": route,
                "model": model or "-",
                "stream": bool(stream),
                "started_at": time.time(),
                "meta": meta or {},
            }
            return rid

    def end(self, rid):
        if rid is None:
            return
        with self._lock:
            self.in_flight.pop(rid, None)

    def in_flight_count(self):
        with self._lock:
            return len(self.in_flight)

    @staticmethod
    def parse_usage(obj):
        if not isinstance(obj, dict):
            return None
        u = obj.get("usage")
        if not isinstance(u, dict):
            # Anthropic message_start / message_delta nesting
            msg = obj.get("message")
            if isinstance(msg, dict) and isinstance(msg.get("usage"), dict):
                u = msg["usage"]
            else:
                return None
        prompt = u.get("prompt_tokens")
        if prompt is None:
            prompt = u.get("input_tokens")
        comp = u.get("completion_tokens")
        if comp is None:
            comp = u.get("output_tokens")
        cached = None
        for key in ("prompt_tokens_details", "input_tokens_details"):
            det = u.get(key)
            if isinstance(det, dict) and det.get("cached_tokens") is not None:
                cached = det["cached_tokens"]
                break
        if cached is None and u.get("cache_read_input_tokens") is not None:
            cached = u["cache_read_input_tokens"]
            if prompt is not None:
                prompt = int(prompt) + int(cached)
        if prompt is None and comp is None:
            return None
        return (int(prompt or 0), int(cached or 0), int(comp or 0))

    def record(self, ip, route, model, status, stream, ttft_ms, total_ms, usage, ua=""):
        prompt, cached, comp = usage if usage else (None, None, None)
        hit_pct = round(100.0 * cached / prompt, 1) if (prompt and cached is not None) else None
        is_warm = bool(prompt and cached is not None and cached > 0)
        entry = {
            "ts": round(time.time(), 1), "ip": ip, "client": self.parse_client(ua), "route": route,
            "model": model, "status": status, "stream": stream,
            "ttft_ms": round(ttft_ms, 1), "total_ms": round(total_ms, 1),
            "prompt_tokens": prompt, "cached_tokens": cached, "completion_tokens": comp, "hit_pct": hit_pct,
        }
        with self._lock:
            self.requests += 1
            if usage:
                self.usage_requests += 1
                self.prompt_tokens += prompt
                self.cached_tokens += cached
                self.completion_tokens += comp
                if is_warm:
                    self.warm_requests += 1
            self.recent.append(entry)
        log("TELEM", "ip=" + ip, route, "model=" + str(model), "status=" + str(status),
            "stream=" + str(int(stream)), "ttft_ms=" + str(entry["ttft_ms"]), "total_ms=" + str(entry["total_ms"]),
            "prompt=" + str(prompt if prompt is not None else "-"),
            "cached=" + str(cached if cached is not None else "-"),
            "hit_pct=" + str(hit_pct if hit_pct is not None else "-"),
            "comp=" + str(comp if comp is not None else "-"))

    @staticmethod
    def _pct(vals, p):
        if not vals:
            return None
        s = sorted(vals)
        idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
        return round(s[idx], 1)

    def snapshot(self):
        with self._lock:
            rec = list(self.recent)
            all_ttft = [r["ttft_ms"] for r in rec if r["status"] == 200]
            warm_ttft = [r["ttft_ms"] for r in rec if r["status"] == 200 and r["cached_tokens"]]
            cold_ttft = [r["ttft_ms"] for r in rec if r["status"] == 200 and r["prompt_tokens"] and not r["cached_tokens"]]
            hit_pct = round(100.0 * self.cached_tokens / self.prompt_tokens, 2) if self.prompt_tokens else None
            return {
                "uptime_s": round(time.time() - self.started_at, 1),
                "requests": self.requests,
                "usage_requests": self.usage_requests,
                "warm_requests": self.warm_requests,
                "prompt_tokens_total": self.prompt_tokens,
                "cached_tokens_total": self.cached_tokens,
                "completion_tokens_total": self.completion_tokens,
                "prefix_cache_hit_pct": hit_pct,
                "ttft_ms_p50": self._pct(all_ttft, 50),
                "ttft_ms_p90": self._pct(all_ttft, 90),
                "ttft_ms_p95": self._pct(all_ttft, 95),
                "warm_ttft_ms_p50": self._pct(warm_ttft, 50),
                "warm_ttft_ms_p95": self._pct(warm_ttft, 95),
                "cold_ttft_ms_p50": self._pct(cold_ttft, 50),
                "in_flight": [
                    {**v, "elapsed_s": round(max(0.0, time.time() - v["started_at"]), 1)}
                    for v in sorted(self.in_flight.values(), key=lambda x: x["started_at"])
                ],
                "in_flight_count": len(self.in_flight),
                "recent": rec[-20:],
            }


TELEM = Telemetry()


def log(*parts):
    line = time.strftime("%F %T") + " " + " ".join(str(p) for p in parts)
    print(line, file=sys.stderr, flush=True)
    if LOG_PATH:
        try:
            with open(LOG_PATH, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError:
            pass


def write_state():
    if not STATE_PATH:
        return
    try:
        with open(STATE_PATH, "w", encoding="utf-8") as fh:
            json.dump(TELEM.snapshot(), fh, indent=2)
    except OSError:
        pass


MODEL_FIELD_RE = re.compile(
    rb'("model"\s*:\s*")(?:' + b"|".join(re.escape(n) for n in BACKEND_NAMES) + rb')(")'
)


def rename(data, auto_model=None, requested_model=None):
    # Only rewrite JSON "model" fields, never generated prose or URLs in response text.
    if auto_model:
        if auto_model == WARMIND_ALIAS:
            return data
        return re.sub(rb'("model"\s*:\s*")' + WARMIND_ALIAS.encode() + rb'(")', rb'\1' + auto_model.encode() + rb'\2', data)
    req = re.sub(r"\[1m\]$", "", (requested_model or "").strip(), flags=re.IGNORECASE)
    target_name = req if req else CANONICAL
    return MODEL_FIELD_RE.sub(rb'\1' + target_name.encode() + rb'\2', data)


def effort(value, is_mistral5=False):
    if value == "high" and not is_mistral5:
        return "xhigh"
    return value


def _fallback_caps():
    root = (BACKEND_MODEL + " " + CANONICAL).lower()
    return {
        "steering": False,
        "is_mistral5": "nemochonk" in root or "mistral" in root,
        "max_model_len": MAX_MODEL_LEN,
        "root": "",
        "flare": {},
    }


def _parse_backend_caps(payload):
    caps = _fallback_caps()
    caps["steering"] = False
    caps["is_mistral5"] = False
    models = payload.get("data", []) if isinstance(payload, dict) else []
    if not isinstance(models, list):
        return caps
    reported_max_len = None
    for model in models:
        if not isinstance(model, dict):
            continue
        raw_root = str(model.get("root") or "")
        root = raw_root.lower()
        if raw_root and not caps["root"]:
            caps["root"] = raw_root
        if "nemochonk" in root or "mistral" in root:
            caps["is_mistral5"] = True
        flare = model.get("flare")
        if isinstance(flare, dict):
            if not caps["flare"]:
                caps["flare"] = flare
            parameters = flare.get("core_parameters") or []
            if isinstance(parameters, dict):
                parameters = [{"name": name} for name in parameters]
            if isinstance(parameters, list):
                for parameter in parameters:
                    if isinstance(parameter, dict) and parameter.get("name") == "steering_scale":
                        caps["steering"] = True
        try:
            max_len = int(model.get("max_model_len") or 0)
        except (TypeError, ValueError):
            max_len = 0
        if max_len > 0 and reported_max_len is None:
            reported_max_len = max_len
    if reported_max_len is not None:
        caps["max_model_len"] = reported_max_len
    return caps


def _fetch_backend_caps():
    conn = None
    try:
        conn = http.client.HTTPConnection(*BACKEND, timeout=2)
        conn.request("GET", "/v1/models")
        response = conn.getresponse()
        if response.status != 200:
            return None
        payload = json.loads(response.read().decode("utf-8"))
        return _parse_backend_caps(payload)
    except (OSError, http.client.HTTPException, ValueError, TypeError):
        return None
    finally:
        if conn is not None:
            conn.close()


def backend_caps():
    """Return cached capabilities, refreshing the Flare model list every 15 seconds."""
    global _CAPS_CACHE, _CAPS_AT
    now = time.monotonic()
    with _CAPS_LOCK:
        if _CAPS_CACHE is not None and now - _CAPS_AT < CAPS_REFRESH_S:
            return dict(_CAPS_CACHE)
        fetched = _fetch_backend_caps()
        if fetched is not None:
            _CAPS_CACHE = fetched
        elif _CAPS_CACHE is None:
            _CAPS_CACHE = _fallback_caps()
        _CAPS_AT = time.monotonic()
        return dict(_CAPS_CACHE)


def no_draft_reasons(body):
    """Request features that make Flare decode at speculative width 1 (no MTP drafts, much slower):
    custom stop strings and grammar-constrained output (JSON mode / json_schema, forced tool choice)."""
    reasons = []
    for key in ("stop", "stop_sequences"):
        if body.get(key):
            reasons.append("%s=%s" % (key, json.dumps(body[key])[:80]))
    fmt = body.get("response_format")
    if isinstance(fmt, dict) and fmt.get("type") not in (None, "text"):
        reasons.append("response_format=" + str(fmt.get("type")))
    text = body.get("text")
    if isinstance(text, dict) and isinstance(text.get("format"), dict) and text["format"].get("type") not in (None, "text"):
        reasons.append("text.format=" + str(text["format"].get("type")))
    for key in ("guided_json", "guided_regex", "guided_grammar", "structured_outputs"):
        if body.get(key):
            reasons.append(key)
    return reasons


def _pin_steering(body):
    cp = body.setdefault("core_parameters", {})
    if isinstance(cp, dict) and "steering_scale" not in cp:
        cp["steering_scale"] = 1.0


def _strip_steering(body):
    core_parameters = body.get("core_parameters")
    if isinstance(core_parameters, dict):
        core_parameters.pop("steering_scale", None)
        if not core_parameters:
            body.pop("core_parameters", None)


def _sanitize_tool_references(value):
    if isinstance(value, list):
        return [_sanitize_tool_references(item) for item in value]
    if not isinstance(value, dict):
        return value
    if value.get("type") == "tool_reference" and "tool_name" in value:
        name = value["tool_name"]
        return {"type": "text", "text": f"[tool_reference: {name}]"}
    return {key: _sanitize_tool_references(item) for key, item in value.items()}


def _sanitize_messages(body):
    messages = body.get("messages")
    if not isinstance(messages, list):
        return
    for message in messages:
        if isinstance(message, dict) and "content" in message:
            message["content"] = _sanitize_tool_references(message["content"])


def rewrite(path, body):
    """Return (target_backend, auto_model, body) with production behaviour applied."""
    req_model = body.get("model")
    if not isinstance(req_model, str):
        req_model = ""
    req_model = re.sub(r"\[1m\]$", "", req_model, flags=re.IGNORECASE)
    caps = backend_caps()
    is_mistral5 = caps["is_mistral5"]
    default_effort = "high" if is_mistral5 else DEFAULT_EFFORT
    target = BACKEND
    auto_model = None
    if not caps["steering"]:
        # Stock cores reject steering_scale and do not need the optional gateway.
        _strip_steering(body)
        if req_model in ALIASES:
            body["model"] = BACKEND_MODEL
    elif req_model in AUTO_ALIASES:
        if AUTO_BACKEND:
            target = AUTO_BACKEND
            auto_model = req_model
            body["model"] = WARMIND_ALIAS
        else:
            # No WARMIND gateway configured: fall back to Flare with steering pinned.
            _pin_steering(body)
            if req_model in ALIASES:
                body["model"] = BACKEND_MODEL
    else:
        if req_model in STEERED_ALIASES:
            _pin_steering(body)
        if req_model in ALIASES:
            body["model"] = BACKEND_MODEL
    for tool in body.get("tools") or []:
        if isinstance(tool, dict):
            tool.pop("strict", None)
            if isinstance(tool.get("function"), dict):
                tool["function"].pop("strict", None)
    route = path.split("?")[0]
    if route == "/v1/responses":
        reasoning = body.setdefault("reasoning", {})
        if isinstance(reasoning, dict):
            reasoning["effort"] = effort(reasoning.get("effort") or default_effort, is_mistral5)
    elif route == "/v1/messages":
        _sanitize_messages(body)
        config = body.setdefault("output_config", {})
        if isinstance(config, dict):
            config["effort"] = effort(config.get("effort") or default_effort, is_mistral5)
    elif route in ("/v1/chat/completions", "/v1/completions"):
        kwargs = body.get("chat_template_kwargs")
        thinking_off = (body.get("enable_thinking") is False
                        or (isinstance(kwargs, dict) and kwargs.get("enable_thinking") is False))
        nested = isinstance(kwargs, dict) and "reasoning_effort" in kwargs
        if thinking_off:
            body.pop("reasoning_effort", None)
            if isinstance(kwargs, dict):
                kwargs.pop("reasoning_effort", None)
        elif nested:
            kwargs["reasoning_effort"] = effort(kwargs["reasoning_effort"], is_mistral5)
        elif route == "/v1/chat/completions":
            body["reasoning_effort"] = effort(body.get("reasoning_effort") or default_effort, is_mistral5)
    return target, auto_model, body


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def send_json(self, status, payload, extra_headers=None):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def forward(self):
        path = self.path
        route = path.split("?")[0]
        if route == "/health":
            self.send_json(200, {
                "status": "draining" if DRAINING.is_set() else "ok",
                "uptime_s": round(time.time() - TELEM.started_at, 1),
                "in_flight_count": TELEM.in_flight_count(),
                "flare_upstream": FLARE_UPSTREAM_URL,
                "warmind_upstream": WARMIND_UPSTREAM_URL or None,
                "model": CANONICAL,
            })
            return
        if route == "/_proxy/drain":
            query = path.split("?", 1)[1] if "?" in path else ""
            if "resume=1" in query:
                DRAINING.clear()
            else:
                DRAINING.set()
            log("DRAIN", "draining=" + str(DRAINING.is_set()))
            self.send_json(200, {"draining": DRAINING.is_set()})
            return
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        if self.command == "GET" and route == "/v1/models":
            now = int(time.time())
            caps = backend_caps()
            max_model_len = caps["max_model_len"]
            flare_meta = caps.get("flare") or {}
            root_name = caps.get("root") or CANONICAL
            if caps["is_mistral5"]:
                advertised = ["nemochonk-nano-95b"]
                if caps["steering"]:
                    advertised.append("nemochonk-nano-95b-warmind")
            else:
                advertised = [CANONICAL]
                if caps["steering"]:
                    advertised.extend([a for a in (f"{CANONICAL}-warmind", WARMIND_ALIAS) if a not in advertised])
            items = []
            for name in advertised:
                entry = {
                    "id": name,
                    "object": "model",
                    "created": now,
                    "owned_by": "local",
                    "root": root_name,
                    "parent": None,
                    "max_model_len": max_model_len,
                }
                if flare_meta:
                    entry["flare"] = flare_meta
                items.append(entry)
            self.send_json(200, {"object": "list", "data": items})
            return
        if self.command == "GET" and route == "/_proxy/stats":
            self.send_json(200, TELEM.snapshot())
            return
        if route.startswith("/api/"):
            # Ollama's native API is not served; clients should use /v1.
            self.send_json(404, {"error": {"type": "not_found", "message": "Ollama API not served; use /v1"}})
            return
        if self.command == "POST" and route in INFER_ROUTES and DRAINING.is_set():
            self.send_json(503, {"error": {"type": "server_error", "message": "proxy is draining"}},
                           {"Retry-After": "5"})
            return
        requested = ""
        target = BACKEND
        auto_model = None
        if raw and "json" in (self.headers.get("Content-Type") or "").lower():
            try:
                body = json.loads(raw)
                if isinstance(body, dict):
                    requested = str(body.get("model", ""))
                    reasons = no_draft_reasons(body)
                    if reasons:
                        log("NO_DRAFT", self.client_address[0], route, "model=" + requested,
                            "ua=" + (self.headers.get("User-Agent") or "-")[:60], "; ".join(reasons))
                    target, auto_model, body = rewrite(path, body)
                    raw = json.dumps(body).encode()
            except ValueError:
                pass
        track = (self.command == "POST" and route in INFER_ROUTES)
        ua = self.headers.get("User-Agent") or ""
        req_meta = {}
        if track and raw:
            try:
                _b = json.loads(raw)
                if isinstance(_b, dict):
                    msgs = _b.get("messages") or _b.get("input")
                    req_meta["turns"] = len(msgs) if isinstance(msgs, list) else 1
                    req_meta["tools"] = bool(_b.get("tools"))
                    req_meta["thinking"] = _b.get("enable_thinking", True)
                    req_meta["effort"] = _b.get("reasoning_effort") or (_b.get("output_config") or {}).get("effort") or DEFAULT_EFFORT
                    req_meta["vision"] = (b"image_url" in raw or b'"image"' in raw)
                    req_meta["stream_req"] = bool(_b.get("stream"))
            except Exception:
                pass
        flight_id = TELEM.begin(self.client_address[0], route, requested or "-", req_meta.get("stream_req", False), ua, req_meta) if track else None
        t_start = time.perf_counter()
        conn = http.client.HTTPConnection(*target, timeout=3600)
        try:
            headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
            headers["Content-Length"] = str(len(raw))
            try:
                conn.request(self.command, path, raw, headers)
                upstream = conn.getresponse()
            except OSError as error:
                log("BACKEND_DOWN", self.command, path, error)
                self.send_json(503, {"error": {"type": "server_error", "message": "model server unavailable"}})
                return
            content_type = upstream.getheader("Content-Type") or ""
            kept = [(k, v) for k, v in upstream.getheaders() if k.lower() not in HOP]
            if "event-stream" in content_type:
                self.send_response(upstream.status)
                for key, value in kept:
                    self.send_header(key, value)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                t_first = None
                usage = None
                while True:
                    line = upstream.readline()
                    if not line:
                        break
                    if track:
                        if t_first is None and line.startswith(b"data:") and not line.startswith(b"data: [DONE]"):
                            t_first = time.perf_counter()
                        if b'"usage"' in line and line.startswith(b"data:"):
                            try:
                                parsed = Telemetry.parse_usage(json.loads(line[5:].strip()))
                                if parsed:
                                    usage = parsed
                            except ValueError:
                                pass
                    line = rename(line, auto_model, requested)
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(line), line))
                    if line in (b"\n", b"\r\n"):
                        self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                if track:
                    t_end = time.perf_counter()
                    TELEM.record(self.client_address[0], route, requested or "-", upstream.status, True,
                                 ((t_first or t_end) - t_start) * 1000.0, (t_end - t_start) * 1000.0, usage, ua)
                return
            raw_resp = upstream.read()
            t_end = time.perf_counter()
            data = rename(raw_resp, auto_model, requested)
            if track:
                usage = None
                if upstream.status == 200 and raw_resp:
                    try:
                        usage = Telemetry.parse_usage(json.loads(raw_resp))
                    except ValueError:
                        pass
                TELEM.record(self.client_address[0], route, requested or "-", upstream.status, False,
                             (t_end - t_start) * 1000.0, (t_end - t_start) * 1000.0, usage, ua)
            if upstream.status >= 400:
                log("HTTP", upstream.status, self.command, path, "model=" + requested,
                    data[:400].decode("utf-8", "replace"))
            self.send_response(upstream.status)
            for key, value in kept:
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass  # client went away; closing the backend connection cancels the request
        finally:
            TELEM.end(flight_id)
            conn.close()

    do_GET = do_POST = do_DELETE = do_PUT = do_OPTIONS = forward


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 128


SERVER = None


def _drain_and_stop():
    deadline = time.time() + DRAIN_TIMEOUT_S
    while time.time() < deadline and TELEM.in_flight_count() > 0:
        time.sleep(0.5)
    write_state()
    if SERVER is not None:
        SERVER.shutdown()


def _handle_signal(signum, _frame):
    if not DRAINING.is_set():
        log("SIGNAL", signum, "draining: waiting for in-flight requests")
        DRAINING.set()
        threading.Thread(target=_drain_and_stop, daemon=True).start()
    else:
        # Second signal: stop now.
        if SERVER is not None:
            threading.Thread(target=SERVER.shutdown, daemon=True).start()


if __name__ == "__main__":
    if STACK_LOG_DIR:
        try:
            os.makedirs(STACK_LOG_DIR, exist_ok=True)
        except OSError:
            pass
    SERVER = Server((PROXY_HOST, PROXY_PORT), Handler)
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)
    log("listening on", "%s:%d" % (PROXY_HOST, PROXY_PORT), "-> flare", FLARE_UPSTREAM_URL,
        "-> warmind", WARMIND_UPSTREAM_URL or "(disabled)")
    SERVER.serve_forever()
    write_state()
    log("stopped")