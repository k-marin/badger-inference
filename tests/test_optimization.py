"""Planner and routing tests require neither MLX nor model payloads."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from badger_inference import optimization as opt
from badger_inference.__main__ import parser
from badger_inference.budget import apportion
from badger_inference.muse_io import Lookahead
from badger_inference.planning import G, GB, choose, forecast_q4


def checkpoint(family="muse_spark", bits=2, k=8, layers=62, count=256, dim=4096, inner=4096):
    # Affine groups of 64 with two 16-bit metadata values per group.
    elements = dim * inner
    payload = elements * bits // 8
    row = 3 * (payload + 4 * elements // 64)
    layouts, index = {}, {}
    for i in range(layers):
        prefix = f"model.layers.{i}.mlp.switch_mlp."
        layouts[prefix] = (count, dim, inner, row)
        for part in ("up", "gate", "down"):
            index[prefix + part + "_proj.weight"] = (0, 0, payload * count)
    return SimpleNamespace(
        family=family, layouts=layouts, index=index, base=10_615_000_000,
        total=10_615_000_000 + count * row * layers,
        cfg=dict(num_hidden_layers=layers, num_experts_per_tok=k,
                 num_key_value_heads=16, head_dim=64),
        quant=lambda path: dict(bits=bits, group_size=64),
    )


class Optimizations(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.enterContext(patch.object(opt.sys, "platform", "darwin"))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(opt, "NATIVE", self.root))
        self.lib = self.root / ".build-muse/rows.dylib"
        self.lib.parent.mkdir()
        self.lib.touch()
        self.vm = SimpleNamespace(total=128 * G, available=110 * GB)
        self.profile = dict(input=45056, output=4096, batch=20480)

    def test_command_flags_are_explicit(self):
        for cmd in ("plan", "verify", "serve", "run"):
            args = [cmd, "model"] + (["text"] if cmd == "run" else [])
            self.assertIsNone(parser().parse_args(args).optimize)
            for value in ("auto", "off"):
                self.assertEqual(parser().parse_args(args + ["--optimize", value]).optimize, value)
        self.assertTrue(parser().parse_args(["plan", "model", "--estimate-q4"]).estimate_q4)

    def test_muse_kernel_gated_by_layout_and_route(self):
        p = opt.select(checkpoint(), "hybrid", "auto")
        self.assertTrue(p.prefetch and p.paired and p.overlap)
        self.assertEqual((p.k, p.draft), (8, 6))
        for model in [checkpoint(bits=4), checkpoint(k=6), checkpoint(inner=2048)]:
            self.assertFalse(opt.select(model, "hybrid", "auto").paired)
        self.assertFalse(opt.select(checkpoint(), "hybrid", "auto", draft=0).history)
        self.assertFalse(opt.select(checkpoint(), "hybrid", "off").slots)

    def test_large_q4_sizing_no_mutation(self):
        q2 = checkpoint()
        q4 = checkpoint(bits=4)
        lines = forecast_q4(q2, self.profile, "auto", 100, self.vm)
        self.assertIn(f"{q4.total / GB:.2f} GB projected", lines[1])
        self.assertIn("hybrid | ~33/256", lines[2])
        self.assertEqual(q2.layouts[next(iter(q2.layouts))][-1], 15 * 2**20)
        plan = choose(q4, self.profile, "auto", 100, self.vm, optimize=True)
        self.assertEqual(plan.mode, "hybrid")
        self.assertGreaterEqual(plan.hybrid, q4.base + 2 * 256 * 27 * 2**20)
        self.assertEqual(opt.select(q4, plan.mode, "auto").cold_bytes, 62*8*27*2**20)
        for mode, target in (("resident", 100), ("auto", 32)):
            with self.assertRaises(MemoryError):
                choose(q4, self.profile, mode, target, self.vm, optimize=True)

    def test_non_muse_paging_and_mixed_rows(self):
        for family, k in [("deepseek_v4", 6), ("glm5_next", 8), ("qwen3_next", 10)]:
            s = checkpoint(family, bits=4, k=k, dim=2048, inner=512)
            p = opt.select(s, "hybrid", "auto")
            self.assertTrue(p.slots and p.adaptive and p.gather and p.prefetch)
            self.assertEqual((p.k, p.paired, p.draft, p.overlap), (k, False, 0, False))
            self.assertFalse(opt.select(s, "resident", "auto").slots)
            s.layouts["other"] = (256, 2048, 512, 999999)
            self.assertFalse(opt.select(s, "hybrid", "auto").adaptive)
            with self.assertRaises(ValueError):
                opt.select(s, "hybrid", "auto", draft=6)

    def test_fallbacks_and_unsupported_shapes(self):
        self.lib.unlink()
        p = opt.select(checkpoint(), "hybrid", "auto")
        self.assertTrue(p.slots)
        self.assertFalse(p.reader or p.prefetch or p.overlap)
        for k in (0, -1, True, 300, None):
            with self.assertRaises(ValueError):
                opt.select(checkpoint(k=k), "hybrid", "auto")
        s = checkpoint("qwen4_exp", bits=4)
        self.assertEqual(opt.select(s, "flash-next", "auto").path, "Swift Flash Next")
        with self.assertRaises(ValueError):
            forecast_q4(s, self.profile, "auto", 100, self.vm)
        with patch.dict(os.environ, BADGER_METAL_ROWS="0"):
            self.assertFalse(opt.select(checkpoint(), "hybrid", "auto").slots)

    def test_routed_floor_and_failed_probe(self):
        self.assertEqual(apportion(9, 128, [1, 64], 10), [9, 9])
        values = apportion(18, 128, [1, 64], 10)
        self.assertGreaterEqual(min(values), 10)
        self.assertLessEqual(sum(values), 36)
        with patch.object(opt, "probe", side_effect=OSError("unavailable")):
            s = checkpoint()
            opt.tune_io(s, object(), Mock())
            self.assertFalse(hasattr(s, "read_batch"))

    def test_predict_only_one_missing_row_from_matching_trace(self):
        ahead = Lookahead(None, None)
        page = SimpleNamespace(recent=[(9,)], prior=[(1,), (2, 3, 4)], cache={2: 0}, capacity=2)
        with patch.object(ahead, "_start") as start:
            ahead.predict(page)
            start.assert_called_once_with(page, 3)
            page.prior.clear()
            ahead.predict(page)
            self.assertEqual(start.call_count, 1)

    def test_probe_batch_reaches_runtime(self):
        s = checkpoint()
        with patch.object(opt, "probe", return_value=(4, {1: 2.5, 4: 5.0}, 64 * 2**20)):
            opt.tune_io(s, object(), Mock())
        self.assertEqual(s.read_batch, 4)

    def test_swift_requires_compatible_layout_and_executable(self):
        s = checkpoint("qwen3_next", bits=4, k=10, dim=2048, inner=512)
        self.assertFalse(opt.swift_compatible(s))
        binary = self.root / "worker"
        with patch.object(opt, "SWIFT", binary), patch.object(opt, "swift_compatible", return_value=True):
            self.assertEqual(opt.select(s, "resident", "auto").path, "MLX resident")
            binary.touch(mode=0o700)
            binary.chmod(0o700)
            self.assertEqual(opt.select(s, "resident", "auto").path, "Swift fused")
            self.assertEqual(opt.select(s, "resident", "off").path, "MLX resident")
            self.assertTrue(opt.select(s, "hybrid", "auto").slots)
