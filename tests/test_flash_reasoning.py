"""Exercise streaming with synthetic tokens, without loading a checkpoint."""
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

        with patch.object(server, "generate", return_value=dispatched()) as generate:
            list(server.chat_response({}, [1], 10, ("auto",), {"edit": {}}))
            generate.assert_called_once()
