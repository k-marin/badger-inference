"""Exercise the real manager ports and child lifecycle without checkpoints."""

import http.client
import json
import sys
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

from badger_inference.manager import CHAT, HOST, Handler, LoopbackServer, Manager, launch

CHILD = """
import http.server, os, json, socketserver, sys
from pathlib import Path
alias=sys.argv[1]
class Echo(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        assert self.headers["Authorization"] == "Bearer " + os.environ["BADGER_MANAGER_KEY"]
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert data["model"] == alias
        self.send_response(200)
        stream=data.get("stream")
        self.send_header("Content-Type","text/event-stream" if stream else "application/json")
        self.end_headers()
        self.wfile.write(b"data: [DONE]\\n\\n" if stream else json.dumps(data).encode())
s=socketserver.TCPServer(("127.0.0.1",0),Echo)
ready=Path(os.environ["BADGER_MANAGER_READY"])
tmp=ready.with_suffix(".tmp")
tmp.write_text(json.dumps(dict(port=s.server_address[1],model=alias,pid=os.getpid())))
tmp.replace(ready)
try: s.serve_forever()
except KeyboardInterrupt: pass
"""


class Switching(unittest.TestCase):
    def setUp(self):
        self.manager = Manager({a: ([sys.executable, "-c", CHILD, a], {}) for a in "ab"}, 60)
        self.addCleanup(self.manager.shutdown)
        self.ports = {}
        for alias in "ab":
            s = self.enterContext(LoopbackServer((HOST, 0), Handler))
            s.manager, s.alias, s.key = self.manager, alias, alias.encode()
            self.ports[alias] = s.server_port
            threading.Thread(target=s.serve_forever, args=(.01,), daemon=True).start()
            self.addCleanup(s.shutdown)

    def request(self, alias, key=None, model=None, path=CHAT, stream=False):
        c = http.client.HTTPConnection(HOST, self.ports[alias], timeout=5)
        try:
            headers = {"X-Badger-Key": key or alias}
            if path == "/ready":
                c.request("GET", path)
            else:
                data = dict(model=model or alias, messages=[dict(role="user", content="hi")],
                            stream=stream)
                if path == "/v1/responses":
                    data.pop("messages")
                    data["input"] = "hi"
                c.request("POST", path, json.dumps(data), headers)
            response = c.getresponse()
            return response.status, response.read()
        finally:
            c.close()

    def test_stateless_responses_forwarding(self):
        path = "/v1/responses"
        self.assertEqual(self.request("a", key="b", path=path)[0], 401)
        self.assertIsNone(self.manager.proc)
        status, body = self.request("a", path=path)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["input"], "hi")

    def test_switch_reuse_and_idle(self):
        self.assertEqual(self.request("a", key="b")[0], 401)
        self.assertEqual(self.request("a", model="b")[0], 400)
        self.assertIsNone(self.manager.proc)
        self.assertEqual(self.request("a", stream=True), (200, b"data: [DONE]\n\n"))
        first = self.manager.proc
        self.assertEqual(self.request("b", path="/ready")[0], 200)
        self.assertEqual(self.request("a", path=CHAT + "/count_tokens")[0], 200)
        self.assertIs(first, self.manager.proc)
        self.assertEqual(json.loads(self.request("b")[1])["model"], "b")
        self.assertIsNotNone(first.poll())
        with self.manager.lock:
            self.manager.last = time.monotonic() - 61
            self.manager.tick()
            self.assertEqual(self.manager.alias, "b")
        self.manager.tick()
        self.assertIsNone(self.manager.proc)

    def test_other_model_waits_for_entire_response(self):
        entered, resume = threading.Event(), threading.Event()
        original = Handler.forward

        def held(handler, manager, body):
            if handler.server.alias == "a":
                entered.set()
                resume.wait(4)
            original(handler, manager, body)

        with patch.object(Handler, "forward", held), ThreadPoolExecutor(2) as pool:
            first = pool.submit(self.request, "a")
            self.assertTrue(entered.wait(3))
            second = pool.submit(self.request, "b")
            try:
                with self.assertRaises(TimeoutError):
                    second.result(timeout=.3)
                self.assertEqual(self.manager.alias, "a")
                self.assertIsNone(self.manager.proc.poll())
            finally:
                resume.set()
            self.assertEqual(first.result()[0], 200)
            self.assertEqual(second.result()[0], 200)
            self.assertEqual(self.manager.alias, "b")

    def test_shutdown_during_worker_start(self):
        started = threading.Event()
        self.manager.commands["a"] = ([sys.executable, "-c", "import time; time.sleep(30)"], {})
        original = self.manager.closing.wait

        def wait(timeout):
            started.set()
            return original(timeout)

        with patch.object(self.manager.closing, "wait", wait), ThreadPoolExecutor(1) as pool:
            request = pool.submit(self.request, "a")
            try:
                self.assertTrue(started.wait(3))
                worker = self.manager.proc
            finally:
                self.manager.shutdown()
            self.assertEqual(request.result(timeout=3)[0], 503)
            self.assertIsNotNone(worker.poll())
            self.assertIsNone(self.manager.proc)
            self.assertIsNone(self.manager.alias)
            self.assertIsNone(self.manager.port)

    def test_loopback_bind_does_not_require_dns(self):
        with patch("socket.getfqdn", side_effect=AssertionError("unexpected DNS lookup")):
            with LoopbackServer((HOST, 0), Handler) as server:
                self.assertEqual((server.server_name, server.server_port), server.server_address)

    def test_failed_start_releases_slot(self):
        self.manager.commands["a"] = ([sys.executable, "-c", "exit(1)"], {})
        self.assertEqual(self.request("a")[0], 503)
        self.assertIsNone(self.manager.proc)
        self.assertEqual(self.request("b")[0], 200)

    def test_disabled_idle_and_invalid_launcher(self):
        self.manager.idle = 0
        self.manager.proc = Mock()
        self.manager.proc.poll.return_value = None
        self.manager.last = 0
        self.manager.tick()
        self.manager.proc.send_signal.assert_not_called()
        self.manager.proc = None
        with self.assertRaises(ValueError):
            launch("a", {"args": ["--vscode"]})
