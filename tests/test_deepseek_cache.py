"""Verify exact V4.1 state reuse with no GPU or live server."""
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch


def load_server():
    path = Path(__file__).resolve().parents[1] / "badger_inference/server.py"
    spec = importlib.util.spec_from_file_location("badger_inference._test_server", path)
    mod = importlib.util.module_from_spec(spec)
    mx = NS(array=lambda a: NS(nbytes=a.nbytes), eval=Mock())
    stub = {
        "mlx": NS(core=mx),
        "mlx.core": mx,
        "mlx_lm.models.cache": NS(make_prompt_cache=lambda model: [NS(has_pending=lambda: False)]),
        "tokenizers": NS(Tokenizer=Mock()),
        "badger_inference.engine": NS(G=2**30, load=Mock(), log=Mock()),
    }
    with patch.dict(sys.modules, stub):
        spec.loader.exec_module(mod)
    mod.store = NS(family="deepseek_v41", prefill_width=22528)
    mod.model = object()
    return mod


class CacheTest(unittest.TestCase):
    def setUp(self):
        self.prefix = load_server().prefix
        self.prefix.reset()
        self.prefix.kv[0].state = ([NS(nbytes=10)] + [None] * 6, None, None)
        self.prefix.ids = [4, 5, 6]
        self.prefix.deepseek_anchor = ([4, 5], self.prefix.copy_deepseek(self.prefix.kv))
        self.prefix.save_deepseek()
        self.prefix.ids.append(7)

    def test_exact_anchor_is_reusable_and_isolated(self):
        p = self.prefix
        saved = p.deepseek_anchor[1][0].state[0][0]
        for extra in [8, 9]:
            self.assertEqual(p.restore_deepseek([4, 5, extra], 2, True), 2)
            self.assertEqual(p.ids, [4, 5])
            self.assertIsNone(p.deepseek_snapshot)
            p.kv[0].state[0][0].nbytes = 3
            self.assertEqual(saved.nbytes, 10)
            p.ids.append(extra)

    def test_longest_reuse_and_invalidation(self):
        p = self.prefix
        self.assertEqual(p.restore_deepseek([4, 5, 6, 7, 8], 4, True), 4)
        self.assertEqual(p.restore_deepseek([4, 1, 6], 1, True), 0)
        self.assertIsNone(p.deepseek_anchor)

    def test_no_reuse_or_empty_suffix(self):
        p = self.prefix
        self.assertEqual(p.restore_deepseek([4, 5, 6, 8], 3, False), 0)
        self.setUp()
        self.assertEqual(self.prefix.restore_deepseek([4, 5], 1, True), 0)

    def test_rollback_and_unsafe_snapshots(self):
        p = self.prefix
        self.assertEqual(p.restore_deepseek([4, 5, 6, 9], 3, True), 3)
        layer = p.kv[0]
        layer.has_pending = lambda: True
        self.assertIsNone(p.copy_deepseek(p.kv))
        layer.has_pending = lambda: False
        layer.state[0][0].nbytes = 257 * 2**20
        self.assertIsNone(p.copy_deepseek(p.kv))
        layer.state = ([None] * 7, 1, None)
        self.assertIsNone(p.copy_deepseek(p.kv))
