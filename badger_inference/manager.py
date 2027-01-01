"""Local model switching. Only this process's children are eligible for eviction."""

import http.client
import json
import os
import secrets
import signal
import subprocess
import tempfile
import threading
import time
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socketserver import TCPServer

from .config import HOME, resolve_alias
from .responses import PATH as RESPONSES
from .vscode import token

ROOT = Path(__file__).resolve().parents[1]
CHAT = "/v1/chat/completions"
HOST = "127.0.0.1"
DEEPSEEK = "mlx-community-DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp"


def launch(alias, options):
    """Only local settings can choose launch flags. Clients select a bound profile."""
    args = options.get("args", [])
    env = options.get("env", {})
    if (not isinstance(args, list) or not all(isinstance(a, str) for a in args)
            or "--vscode" in args or any(a.startswith("--splash") for a in args) or not isinstance(env, dict)
            or not all(k.startswith("BADGER_") and isinstance(v, str) for k, v in env.items())):
        raise ValueError(f"Invalid manager settings for {alias}")
    cmd = [str(ROOT / "badger"), "serve", alias]
    if options.get("deepseek_vscode"):
        if alias != DEEPSEEK:
            raise ValueError("DeepSeek launcher requires the V4.1 Flash profile")
        cmd = [str(ROOT / "examples/serve_deepseek_vscode.zsh")]
    return cmd + args, env


class LoopbackServer(ThreadingHTTPServer):
    def server_bind(self):
        # The manager always binds a numeric loopback address. Avoid reverse DNS
        # during startup, which can block for seconds per profile on offline hosts.
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address


class Manager:
    def __init__(self, commands, idle):
        self.commands = commands
        self.idle = idle
        self.lock = threading.Lock()
        self.closing = threading.Event()
        self.proc = self.alias = self.port = None
        self.last = time.monotonic()

    def shutdown(self):
        self.closing.set()
        self.stop()

    def stop(self):
        with self.lock:
            self._stop_locked()

    def _stop_locked(self):
        proc = self.proc
        if proc is None:
            return
        print("Unloading", self.alias, flush=True)
        self.port = None
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=10)
        # Reap any surviving native worker from the same private process group.
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        self.proc = self.alias = None

    def tick(self):
        if self.lock.acquire(blocking=False):
            try:
                if self.proc and (self.proc.poll() is not None or
                                  (self.idle and time.monotonic() - self.last >= self.idle)):
                    self._stop_locked()
            finally:
                self.lock.release()

    def load(self, alias, pulse):
        if self.alias == alias and self.proc.poll() is None and self.port:
            return
        cmd, extra = self.commands[alias]
        self._stop_locked()
        print("Loading", alias, flush=True)
        self.key = secrets.token_hex(32)
        with tempfile.TemporaryDirectory() as folder:
            ready = Path(folder) / "ready.json"
            env = dict(os.environ, **extra)
            env.update(BADGER_MANAGER_READY=str(ready), BADGER_MANAGER_KEY=self.key)
            self.proc = subprocess.Popen(cmd, cwd=ROOT, env=env, start_new_session=True,
                                         stdin=subprocess.DEVNULL)
            self.alias = alias
            deadline = time.monotonic() + 300
            try:
                while not ready.exists():
                    if self.proc.poll() is not None:
                        raise RuntimeError(f"Could not load {alias}. Check the Badger manager log.")
                    if time.monotonic() >= deadline or self.closing.wait(.2):
                        raise RuntimeError(f"Loading {alias} stopped or timed out")
                    pulse()
                state = json.loads(ready.read_text())
                if state["pid"] != self.proc.pid or state["model"] != alias:
                    raise RuntimeError("Unexpected Badger worker identity")
                self.port = state["port"]
            except BaseException:
                self._stop_locked()
                raise


class Handler(BaseHTTPRequestHandler):
    timeout = 30

    def reply(self, status, obj):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def authorized(self):
        key = self.server.key
        return any(secrets.compare_digest(self.headers.get(h, "").encode(), expected)
                   for h, expected in (("Authorization", b"Bearer " + key),
                                       ("X-Badger-Key", key), ("api-key", key), ("x-api-key", key)))

    def do_GET(self):
        m = self.server.manager
        alias = self.server.alias
        if self.path in ("/health", "/ready"):
            return self.reply(200, dict(ready=True, loaded=m.alias == alias and bool(m.port)))
        if self.path == "/v1/models":
            return self.reply(200, dict(object="list", data=[dict(id=alias, object="model",
                                                                  owned_by="local")]))
        if self.path != "/metrics":
            return self.send_error(404)
        if not self.authorized():
            return self.send_error(401)
        with m.lock:
            if m.alias != alias or not m.port:
                return self.send_error(503)
            self.forward(m, None)

    def do_POST(self):
        if self.path not in (CHAT, CHAT + "/count_tokens", RESPONSES):
            return self.send_error(404)
        if not self.authorized():
            return self.send_error(401)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 2**20:
                raise ValueError("Invalid request length")
            raw = self.rfile.read(size)
            body = json.loads(raw)
            if not isinstance(body, dict) or resolve_alias(body.get("model"), (self.server.alias,)) != self.server.alias:
                raise ValueError("Unknown model on this port")
            if body["model"] != self.server.alias:
                body["model"] = self.server.alias
                raw = json.dumps(body, ensure_ascii=False).encode()
            if self.path == RESPONSES:
                if not isinstance(body.get("input"), (str, list)):
                    raise ValueError("Expected Responses input")
            elif not isinstance(body.get("messages"), list) or not body["messages"]:
                raise ValueError("Expected chat messages")
        except (ValueError, RecursionError) as exc:
            return self.reply(400, dict(error=dict(message=str(exc))))

        m = self.server.manager
        streaming = self.path in (CHAT, RESPONSES) and body.get("stream") is True
        self.started = False
        last = time.monotonic()

        def pulse():
            nonlocal last
            if streaming and time.monotonic() - last >= 5:
                if not self.started:
                    self.begin(200, "text/event-stream")
                self.wfile.write(b": waiting for Badger\n\n")
                last = time.monotonic()

        try:
            while not m.lock.acquire(timeout=1):
                if m.closing.is_set():
                    raise RuntimeError("Manager stopping")
                pulse()
            try:
                if m.closing.is_set():
                    raise RuntimeError("Manager stopping")
                m.load(self.server.alias, pulse)
                self.forward(m, raw)
            finally:
                m.last = time.monotonic()
                m.lock.release()
        except (BrokenPipeError, ConnectionResetError):
            return
        except (OSError, RuntimeError, http.client.HTTPException, subprocess.SubprocessError) as exc:
            error = dict(error=dict(message=str(exc)))
            if self.started and streaming:
                self.wfile.write(b"data: " + json.dumps(error).encode() + b"\n\n")
            elif not self.started:
                self.reply(503, error)

    def begin(self, status, mime):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.started = True

    def forward(self, manager, body):
        conn = http.client.HTTPConnection(HOST, manager.port, timeout=1800)
        try:
            conn.request(self.command, self.path, body, {"Authorization": "Bearer " + manager.key,
                                                         "Content-Type": "application/json"})
            response = conn.getresponse()
            if getattr(self, "started", False):
                if response.status != 200:
                    self.wfile.write(b"data: " + response.read() + b"\n\n")
                    return
            else:
                self.begin(response.status, response.getheader("Content-Type", "application/json"))
            while chunk := response.read1(65536):
                self.wfile.write(chunk)
        finally:
            conn.close()


def serve(profiles, idle_minutes):
    if idle_minutes < 0 or not profiles:
        raise ValueError("Configure models and a nonnegative idle timeout")
    path = HOME / "manager.json"
    settings = json.loads(path.read_text()) if path.exists() else {}
    manager = Manager({a: launch(a, settings.get(a, {})) for a in profiles}, idle_minutes * 60)
    with ExitStack() as stack:
        servers = []
        for alias, profile in profiles.items():
            server = stack.enter_context(LoopbackServer((HOST, profile["port"]), Handler))
            server.alias, server.manager, server.key = alias, manager, token(alias).encode()
            servers.append(server)
        signal.signal(signal.SIGTERM, lambda *_: manager.closing.set())
        for server in servers:
            threading.Thread(target=server.serve_forever, daemon=True).start()
        print("Badger manager ready", len(servers), "profiles, idle minutes", idle_minutes)
        try:
            while not manager.closing.wait(1):
                manager.tick()
        except KeyboardInterrupt:
            pass
        finally:
            manager.shutdown()
