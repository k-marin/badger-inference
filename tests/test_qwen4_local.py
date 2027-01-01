"""Local Qwen4 API, proposal scheduling and small deterministic Metal fixtures."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from badger_inference import flash_presets, responses
from badger_inference.__main__ import parser
from badger_inference.adapters import qwen, qwen4_moe as q4
from badger_inference.adapters.qwen4_fast import Prediction


class LocalRequests(unittest.TestCase):
    def test_stateless_input_preserves_tool_links_and_order(self):
        body = dict(
            instructions="Stable", prompt_cache_key="project", max_output_tokens=42,
            tools=[dict(type="function", name="read", parameters={"type": "object"})],
            input=[dict(role="user", content=[dict(type="input_text", text="First")]),
                   dict(type="function_call", name="read", arguments="{}", call_id="one"),
                   dict(type="function_call", name="read", arguments="{}", call_id="two"),
                   dict(type="function_call_output", call_id="two", output="B"),
                   dict(type="function_call_output", call_id="one", output="A")])
        out = responses.as_chat(body)
        messages, choice, tools = qwen.protocol.normalize(out, flash=True)
        self.assertEqual(out["max_completion_tokens"], 42)
        self.assertEqual(out["prompt_cache_key"], "project")
        self.assertEqual(list(tools), ["read"])
        self.assertEqual(choice, "auto")
        self.assertEqual([m["content"] for m in messages], ["Stable", "First", "", "B", "A"])
        self.assertEqual([c["id"] for c in messages[2]["tool_calls"]], ["one", "two"])
        self.assertEqual(messages[3]["tool_call_id"], "two")

    def test_unsupported_requests_fail_before_inference(self):
        for option in [dict(previous_response_id="x"), dict(store=True),
                       dict(tools=[dict(type="web_search")]), dict(max_output_tokens=-1),
                       dict(input=[dict(role="user", content=[dict(type="input_image")])])]:
            with self.assertRaises(ValueError):
                responses.as_chat({"input": "hi", **option})
        for body in [dict(prompt_cache_key=32), dict(prompt_cache_key=""),
                     dict(prediction={"type": "other"}), dict(parallel_tool_calls=1)]:
            with self.assertRaises(ValueError):
                qwen.validate_options(body, True)
        with self.assertRaises(ValueError):
            qwen.validate_options(dict(prediction=dict(type="content", content="file")), False)

    def test_effort_is_per_request(self):
        self.assertEqual(qwen.request_effort({}, "qwen4_moe", "high"), "high")
        self.assertIsNone(qwen.request_effort({"reasoning": {"effort": "none"}}, "qwen4_moe", "low"))
        self.assertEqual(qwen.request_effort({"reasoning_effort": "low"}, "qwen4_moe", None), "low")
        with self.assertRaises(ValueError):
            qwen.request_effort({"reasoning_effort": "medium"}, "qwen4_moe", None)

    def test_response_stream_and_limit(self):
        log = []
        output = responses.Output("model", log.append)
        output.text("Hello ")
        output.text("world")
        output.call(dict(id="call1", function=dict(name="read", arguments='{"n":1}')))
        done = output.finish(dict(prompt_tokens=777, completion_tokens=9, total_tokens=786,
                                  prompt_tokens_details=dict(cached_tokens=512)), False)
        events = [json.loads(row.split(b"data: ")[1]) for row in log]
        self.assertEqual([e["sequence_number"] for e in events], list(range(len(events))))
        self.assertEqual(events[0]["response"]["output"], [])
        self.assertEqual(events[-1]["type"], "response.completed")
        self.assertEqual(events[-1]["response"], done)
        self.assertEqual(done["output"][0]["content"][0]["text"], "Hello world")
        self.assertEqual(done["output"][1]["call_id"], "call1")
        self.assertEqual(done["usage"]["input_tokens_details"]["cached_tokens"], 512)
        short = responses.Output("model")
        short.text("partial")
        reply = short.finish(dict(prompt_tokens=1, completion_tokens=2, total_tokens=3), True)
        self.assertEqual(reply["output"][0]["status"], "incomplete")
        self.assertEqual(reply["incomplete_details"]["reason"], "max_output_tokens")

    def test_key_isolation_eviction_and_exact_tail(self):
        target = SimpleNamespace(key_limit=2)
        one = q4.prefix_slots(target, "one")
        one.prompt = ([5, 6], ["accepted"], "features")
        two = q4.prefix_slots(target, "two")
        self.assertFalse(hasattr(two, "prompt"))
        self.assertIs(q4.prefix_slots(target, "one"), one)
        q4.prefix_slots(target, "three")
        self.assertNotIn("two", target.keyed)
        cache, context = [SimpleNamespace(state="empty")], SimpleNamespace(tail=None)
        self.assertEqual(q4._restore(one, [5, 7, 3], cache, context=context), 0)
        self.assertTrue(cache[0].state == "empty" and context.tail is None)
        self.assertEqual(q4._restore(one, [5, 6, 3], cache, context=context), 2)
        self.assertEqual((cache[0].state, context.tail), ("accepted", "features"))
        self.assertIsNone(one.prompt)

    def test_file_realign_after_wrong_hint(self):
        stats = {}
        hint = Prediction(list(range(20)), 0, stats)
        first = hint.propose(20)
        self.assertEqual(first, list(range(1, 8)))
        hint.advance([1, 2, 99], first)
        self.assertEqual(hint.propose(20), [])
        self.assertEqual(stats, dict(prediction_accepted=2, prediction_rejected=5))
        hint.advance([7, 8, 9, 10, 11, 12], [])
        self.assertEqual(hint.propose(4), [13, 14, 15])
        self.assertEqual(hint.propose(1), [])

    def test_draft_is_exclusive_and_pinned(self):
        cli = parser()
        args = cli.parse_args(["serve", "alias", "--preset", "fastest"])
        store = SimpleNamespace(family="qwen4_moe")
        flash_presets.configure(args, store)
        self.assertTrue(store.native_fast)
        self.assertEqual(args.dflash2, q4.DEFAULT_DFLASH2)
        self.assertIsNone(args.mtp_depth)
        for extra in (["--mtp-depth", "3"], ["--max-concurrent-requests", "2"], ["--ane-draft"]):
            args = cli.parse_args(["serve", "alias", "--preset", "fastest", *extra])
            with self.assertRaises(ValueError):
                flash_presets.configure(args, store)
        with patch.object(Path, "is_file", return_value=True), patch.object(Path, "open"), \
                patch("hashlib.file_digest") as digest:
            digest.return_value.hexdigest.return_value = "wrong"
            with self.assertRaisesRegex(ValueError, "Qwen4-35B-A3B-DFlash2"):
                q4.dflash2_weights(Path("draft"))


class NativeKernels(unittest.TestCase):
    def setUp(self):
        try:
            import mlx.core as mx
            from badger_inference.adapters import qwen4_dflash as draft
        except ModuleNotFoundError as exc:
            if exc.name not in ("mlx", "mlx_vlm"):
                raise
            self.skipTest("requires MLX")
        self.mx = mx
        self.draft = draft

    def test_conditional_path_and_width(self):
        mx = self.mx
        ids = mx.array([[5, 6], [8, 9], [1, 3]])
        scores = mx.array([[[0.2, 0.8], [0.2, 0.8]], [[1., 0.], [0.1, 0.9]], [[0., 1.], [0.7, 0.3]]])
        path, conf = self.draft.trace_path(ids, mx.argmax(scores, axis=-1), mx.max(scores, axis=-1))
        self.assertEqual(path.tolist(), [[6, 9, 1]])
        self.assertTrue(mx.allclose(conf, mx.array([0.8, 0.9, 0.7])).item())
        self.assertEqual(self.draft.verification_width([0.99] * 7), 8)
        self.assertEqual(self.draft.verification_width([0.1] * 7), 2)

    def test_alternative_requires_corrected_parent_and_confident_chain(self):
        mx = self.mx
        ids = mx.arange(8).reshape(4, 2)
        links = mx.array([[0, 0], [0, 1], [1, 0], [1, 0]])
        peaks = mx.ones((4, 2))
        self.assertEqual(self.draft.alternate(ids, links, peaks, [1]), [3, 4, 7])
        self.assertEqual(self.draft.alternate(ids, links, peaks, [5]), [])
        peaks[2, 1] = 0.3
        self.assertEqual(self.draft.alternate(ids, links, peaks, [1]), [])

    def test_metal_q8_and_paired_experts(self):
        mx = self.mx
        if not mx.metal.is_available():
            self.skipTest("requires Metal")
        from badger_inference.adapters.qwen4_metal import paired_experts, project_q8

        def weights(shape, bits):
            import math
            w = mx.sin(mx.arange(math.prod(shape)).reshape(shape) * 0.071).astype(mx.bfloat16)
            packed, scales, biases = mx.quantize(w, group_size=64, bits=bits)
            return SimpleNamespace(weight=packed, scales=scales, biases=biases)

        x = mx.cos(mx.arange(8 * 512).reshape(1, 8, 512) * 0.021).astype(mx.bfloat16)
        layer = weights((64, 512), 8)
        for n in (2, 4, 6, 8):
            expected = mx.concatenate([
                mx.quantized_matmul(x[:, i:i+1], layer.weight, layer.scales, layer.biases,
                                    group_size=64, bits=8) for i in range(n)], axis=1)
            self.assertTrue(mx.array_equal(project_q8(layer, x[:, :n]), expected).item())
        bank = SimpleNamespace(gate_proj=weights((12, 512, 512), 4),
                               up_proj=weights((12, 512, 512), 4),
                               down_proj=weights((12, 32, 512), 4), activation=mx.multiply)
        ids = ((mx.arange(8)[None, :] + mx.arange(5)[:, None]) % 12)[None].astype(mx.uint32)

        def reference(projection, src):
            return mx.gather_qmm(src, projection.weight, projection.scales, projection.biases,
                                 rhs_indices=ids, transpose=True, group_size=64, bits=4)

        src = x[:, :5, None, None]
        g = reference(bank.gate_proj, src)
        u = reference(bank.up_proj, src)
        expected = reference(bank.down_proj, g * u).squeeze(-2)
        self.assertTrue(mx.array_equal(paired_experts(bank, x[:, :5], ids), expected).item())
