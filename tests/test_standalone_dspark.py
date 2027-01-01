"""Real MLX operations on tiny synthetic expert shards, without model downloads."""
import ast
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from badger_inference.adapters import deepseek_portable as portable
from badger_inference.adapters.deepseek_bank import MetalBank
from badger_inference.adapters.deepseek_native import Decoder, draft_key


class StandaloneDSpark(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(157)
        self.file = self.enterContext(tempfile.TemporaryFile())
        self.pool = self.enterContext(ThreadPoolExecutor(1))

    def bank(self):
        index = {}
        arrays = {}
        for part in ("w1", "w2", "w3"):
            x = mx.array(self.rng.normal(size=(7, 64, 64)).astype(np.float32) / 8)
            w, scales = mx.quantize(x, group_size=32, bits=4, mode="mxfp4")
            for leaf, tensor, dtype in (("weight", w, "U32"), ("scales", scales, "U8")):
                key = f"p.{part}.{leaf}"
                arrays[key] = np.asarray(tensor)
                index[key] = (self.file.fileno(), self.file.tell(), tensor.nbytes, dtype, tensor.shape)
                self.file.write(arrays[key].tobytes())
        self.file.flush()
        store = NS(layouts={"p": (7, 64, 64, 0)}, index=index,
                   cfg={"text_config": {"num_experts_per_tok": 2}},
                   tensor=lambda name, i: arrays[name][i])
        return MetalBank(store, "p", 4, None, self.pool, 1), portable.Bank(store, "p", 3)

    def test_prefetch_and_grouped_prompt_agree_with_individual_reads(self):
        bank, ref = self.bank()
        def activate(up, gate, weights):
            return up * gate * weights

        for n in (1, 6, 17, 65):
            x = mx.array(self.rng.normal(size=(1, n, 64)).astype(np.float32))
            ids = mx.array([[self.rng.choice(7, size=2, replace=False).tolist() for _ in range(n)]])
            weights = mx.full((1, n, 2), 0.5)
            bank.schedule(ids.flatten().tolist())
            actual = portable.Routed(bank, activate)(x, ids, weights)
            expected = portable.Routed(ref, activate)(x, ids, weights)
            np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=1e-5, rtol=1e-4)
            self.assertEqual(sorted(bank.free + list(bank.slot_of.values())), list(range(4)))
        self.assertGreater(bank.useful, 0)

    def test_forecast_miss_and_failed_read_do_not_publish(self):
        bank, _ = self.bank()
        bank.reserve([0, 1, 2])
        bank.schedule([4])
        bank.reserve([3, 2, 1])
        self.assertEqual(set(bank.slot_of), {1, 2, 3})
        self.assertEqual(bank.useful, 0)
        with patch.object(bank, "read", side_effect=OSError("short read")):
            bank.schedule([6])
            with self.assertRaises(OSError):
                bank.reserve([6])
        self.assertNotIn(6, bank.slot_of)
        self.assertEqual(sorted(bank.free + list(bank.slot_of.values())), list(range(4)))

    def test_rollback_commits_only_accepted_context(self):
        class Cache:
            def __init__(self, tokens):
                self.offset = len(tokens)
                self.tokens = tokens

            @property
            def state(self):
                return [mx.array(self.tokens)]

            @property
            def meta_state(self):
                return (self.offset,)

            @classmethod
            def from_state(cls, state, meta):
                return cls(state[0].tolist())

        class Target:
            config = NS()
            make_cache = None

            def __call__(self, ids, cache, **kwargs):
                cache[0].tokens.extend(ids.flatten().tolist())
                cache[0].offset += ids.shape[1]
                return NS(logits=ids)

        decoder = Decoder(Target(), None)
        for count in range(6):
            kv = [Cache([9])]
            decoder(mx.array([[1, 2, 3, 4, 5, 6]]), kv, target_verify=True)
            self.assertEqual(kv[0].tokens, [9])
            self.assertTrue(decoder.mtp_partial_rollback(kv, count, 5))
            self.assertEqual(kv[0].tokens, [9] + list(range(1, count+2)))
        self.assertEqual(decoder.replays, 5)

    def test_draft_mapping(self):
        self.assertEqual(draft_key("language_model.mtp.2.ffn.experts.w3.scales"),
                         "stages.2.ffn.switch_mlp.up_proj.scales")
        self.assertEqual(draft_key("language_model.mtp.0.ffn.shared_experts.w1"),
                         "stages.0.ffn.shared_experts.gate_proj")

    def test_runtime_does_not_import_application(self):
        root = Path(__file__).resolve().parents[1]
        for path in (root / "badger_inference").rglob("*.py"):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    self.assertNotEqual((node.module or "").split(".")[0], "omlx", path)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotEqual(alias.name.split(".")[0], "omlx", path)
        for script in ("badger", "test", "native/bench"):
            self.assertNotIn("oMLX.app", (root / script).read_text())
