"""Exercise streaming with synthetic tokens, without loading a checkpoint."""
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

try:
    from badger_inference import server
except ModuleNotFoundError as exc:
    if exc.name not in ("mlx", "mlx_lm"):
        raise
    server = None


@unittest.skipIf(server is None, "requires MLX runtime")
class FlashReasoning(unittest.TestCase):
    def setUp(self):
        self.store = SimpleNamespace(
            family="qwen4_exp", reasoning_effort="xhigh", reads=0, hits=0,
            budget=SimpleNamespace(mode="resident", tick=Mock(), live=True),
        )
        self.worker = Mock()
        self.worker.proc.pid = os.getpid()
        self.tok = Mock()
        self.tok.token_to_id.return_value = 2
        vocab = {1: "<tool_call>not a real tool</tool_call>", 2: "</think>", 3: "Answer"}
        self.tok.decode.side_effect = lambda ids, **kw: "".join(vocab[i] for i in ids)
        context = patch.multiple(server, store=self.store, worker=self.worker,
                                 tok=self.tok, meter=None, stops={0}, create=True)
        context.start()
        self.addCleanup(context.stop)

    def test_reasoning_is_never_a_tool_or_visible_text(self):
        self.worker.tokens.return_value = (x for x in [1, 2, 3, 0])
        self.assertEqual(list(server.generate([7], 10)), ["Answer"])

    def test_unterminated_reasoning(self):
        self.worker.tokens.return_value = (x for x in [1, 0])
        with self.assertRaisesRegex(ValueError, "reasoning"):
            list(server.generate([7], 10))

    def test_one_retry_after_progress(self):
        def invalid():
            yield "Starting"
            raise server.qwen.InvalidCall("bad XML")

        with patch.object(server, "generate", side_effect=[invalid(), iter(["Done"])]), \
             patch.object(server, "prepare", return_value=([1], ("auto",), {"edit": {}})), \
             patch.object(server, "INPUT", 20, create=True):
            output = server.chat_response({}, [1], 10, ("auto",), {"edit": {}})
            self.assertEqual("".join(output), "Starting\n\nDone")

    def test_no_retry_after_dispatch(self):
        def dispatched():
            yield {"function": {"name": "edit"}}
            raise server.qwen.InvalidCall("bad XML")

        for effort in (None, "xhigh"):
            self.store.reasoning_effort = effort
            with patch.object(server, "generate", return_value=dispatched()) as generate:
                list(server.chat_response({}, [1], 10, ("auto",), {"edit": {}}))
                generate.assert_called_once()

    def create_after_progress(self, corrected, input_limit=100):
        self.store.reasoning_effort = None
        schema = dict(type="object", required=["path", "file_text"], additionalProperties=False,
                      properties={"path": {"type": "string"}, "file_text": {"type": "string"}})
        body = dict(messages=[dict(role="user", content="Create a file.")],
                    tools=[dict(type="function", function=dict(name="create", parameters=schema))])
        opening = "<tool_call><function=create><parameter=path>page.html</parameter>"
        closing = "</function></tool_call>"
        invalid = opening + "<parameter=content>PRIVATE_DRAFT</parameter>" + closing
        valid = opening + "<parameter=file_text>hello</parameter>" + closing
        status = "Empty directory — I'll build the app there.\n"
        # Exercise streaming, schema validation and template preparation together.
        self.tok.decode.side_effect = lambda ids, **kw: "".join(map(chr, ids))
        self.worker.tokens.side_effect = [
            (ord(c) for c in status + invalid), (ord(c) for c in (valid if corrected else invalid)),
        ]
        chat = Mock()
        chat.apply_chat_template.side_effect = [[7], [7, 8]]
        with patch.multiple(server, chat=chat, INPUT=input_limit, create=True), \
             patch.object(server, "log") as log:
            ids, choice, tools = server.prepare(body, compact=True)
            out = list(server.chat_response(body, ids, 512, choice, tools, compact=True))
        initial, retry = chat.apply_chat_template.call_args_list
        self.assertEqual(initial.args[0], retry.args[0][:-1])
        self.assertEqual(initial.kwargs, retry.kwargs)
        self.assertFalse(retry.kwargs["enable_thinking"])
        feedback = retry.args[0][-1]["content"]
        self.assertIn('Missing required keys: ["file_text"]', feedback)
        self.assertIn('"path":"string"', feedback)
        self.assertIn("Remove undeclared parameters", feedback)
        self.assertNotIn("PRIVATE_DRAFT", feedback + str(out) + str(log.call_args_list))
        self.assertEqual("".join(p for p in out if isinstance(p, str)).count(status), 1)
        return out

    def test_flash_create_repair_without_thinking(self):
        out = self.create_after_progress(True)
        self.assertEqual(self.worker.tokens.call_count, 2)
        calls = [item["function"] for item in out if isinstance(item, dict)]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["name"], "create")
        self.assertEqual(json.loads(calls[0]["arguments"]), {"path": "page.html", "file_text": "hello"})

    def test_flash_create_repair_stops_after_one_retry(self):
        out = self.create_after_progress(False)
        self.assertEqual(self.worker.tokens.call_count, 2)
        self.assertIn("failed validation", "".join(out))

    def test_flash_create_repair_respects_input_budget(self):
        out = self.create_after_progress(True, input_limit=1)
        self.assertEqual(self.worker.tokens.call_count, 1)
        self.assertIn("failed validation", "".join(out))
