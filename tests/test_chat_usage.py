"""Exercise response framing without loading a model or opening a socket."""
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from badger_inference.speed import SpeedMeter
from tests.test_deepseek_cache import load_server


class ChatUsage(TestCase):
    def setUp(self):
        home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("badger_inference.budget.HOME", home))
        m = self.server = load_server()
        m.meter = SpeedMeter("local")
        m.NAME, m.INPUT, m.OUTPUT = "local", 1024, 256
        m.auth = b"Bearer test"
        m.prepare = lambda *args: (list(range(100)), ("user",), {})
        self.tool = dict(id="one", type="function", function=dict(name="create", arguments="{}"))

    def request(self, stream=True, options=None, tool=False, generate=True, **fields):
        m = self.server

        def response(*args):
            self.limit = args[2]
            if generate:
                m.meter.begin(10, 100)
                m.meter.current["cached"] = 40
                m.meter.token(1, 13)
                m.meter.token(21, 14)
                m.meter.finish(15)
            yield self.tool if tool else "hello"

        m.chat_response = response
        h = object.__new__(m.Handler)
        h.server = SimpleNamespace(lookup=0, compact=False, pattern=0)
        h.path = "/v1/chat/completions"
        payload = json.dumps(dict(model="local", stream=stream, stream_options=options, **fields)).encode()
        h.rfile = BytesIO(payload)
        h.wfile = BytesIO()
        h.headers = {"Content-Length": str(len(payload)), "X-Badger-Key": "test"}
        h.send_response, h.send_header, h.end_headers = Mock(), Mock(), Mock()
        h.do_POST()
        h.send_response.assert_called_once_with(200)
        raw = h.wfile.getvalue().decode()
        if not stream:
            return json.loads(raw)
        self.assertTrue(raw.endswith("data: [DONE]\n\n"))
        return [json.loads(l[6:]) for l in raw.splitlines() if l.startswith("data: {")]

    def test_tool_and_usage_have_independent_events(self):
        events = self.request(options={"include_usage": True}, tool=True)
        self.assertEqual(events[-2]["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(events[1]["choices"][0]["delta"], dict(tool_calls=[dict(index=0, **self.tool)]))
        self.assertEqual(events[-1]["choices"], [])
        self.assertEqual(events[-1]["usage"], dict(prompt_tokens=100, completion_tokens=21,
                         total_tokens=121, prompt_tokens_details=dict(cached_tokens=40)))

    def test_stream_opt_in_and_text(self):
        for opts in (None, {}, {"include_usage": False}):
            events = self.request(options=opts)
            self.assertTrue(all(e["choices"] and "usage" not in e for e in events))
            self.assertEqual(events[1]["choices"][0]["delta"], {"content": "hello"})

    def test_no_stale_counts(self):
        self.assertEqual(self.request(False)["usage"]["completion_tokens"], 21)
        self.assertEqual(self.request(False, generate=False)["usage"]["completion_tokens"], 0)


    def test_v4_text_budget_and_explicit_limits(self):
        self.server.store.family = "deepseek_v4"
        self.server.OUTPUT = 12288
        self.request()
        self.assertEqual(self.limit, 12288)
        self.request(max_tokens=256)
        self.assertEqual(self.limit, 256)
        self.request(stream=False, max_completion_tokens=87)
        self.assertEqual(self.limit, 87)

    def test_v4_chat_masks_both_thinking_markers_before_feedback(self):
        import numpy as np

        m = self.server
        m.store = SimpleNamespace(family="deepseek_v4", reads=0, hits=0,
                                  budget=SimpleNamespace(mode="resident", live=False, tick=Mock()))
        m.mx = SimpleNamespace(array=np.array, argmax=np.argmax, get_active_memory=lambda: 0)
        m.stops = {3}
        m.tok = Mock()
        m.tok.token_to_id.side_effect = {"<think>": 0, "</think>": 1}.get
        m.tok.decode.return_value = "file"
        m.prefix = Mock()
        m.prefix.start.return_value = np.array([10., 11., 8., 2.])
        m.prefix.feed.return_value = np.array([11., 10., 8., 9.])
        self.assertEqual(list(m.generate([7], 8)), ["file"])
        m.prefix.feed.assert_called_once_with([2])
