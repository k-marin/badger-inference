import unittest
from types import SimpleNamespace

from badger_inference.__main__ import parser
from badger_inference.config import validate_profiles
from badger_inference.planning import GB, G, choose


class Modes(unittest.TestCase):
    def setUp(self):
        self.vm = SimpleNamespace(total=128 * G, available=108 * GB)
        self.p = dict(input=32768, output=4096, port=18102, ram_gb=100, batch=2048)
        self.s = SimpleNamespace(
            family="qwen3_next",
            total=84655000000,
            base=2514000000,
            layouts={},
            cfg=dict(num_hidden_layers=48, num_key_value_heads=2, head_dim=256),
        )

    def plan(self, gb=100, mode="auto"):
        return choose(self.s, self.p, mode, gb, self.vm)

    def test_qwen(self):
        self.assertEqual(self.plan().mode, "resident")
        self.assertEqual(self.plan(24).mode, "hybrid")
        self.assertEqual(self.plan(100, "hybrid").mode, "hybrid")
        self.assertEqual(self.plan().resident, self.s.total + 6 * G + 4 * 36864 * 12 * 2 * 256)

    def test_other_processes(self):
        self.vm.available = 89 * GB
        self.assertEqual(self.plan().mode, "hybrid")
        with self.assertRaises(MemoryError):
            self.plan(mode="resident")

    def test_muse(self):
        self.s.family = "muse_spark"
        self.s.total = 260260000000
        self.s.base = 10615000000
        self.s.cfg = dict(
            text_config=dict(num_hidden_layers=62, num_key_value_heads=16, head_dim=64)
        )
        self.p["input"] = 45056
        self.assertEqual(self.plan(400).mode, "hybrid")
        for mode in ("auto", "hybrid", "resident"):
            with self.assertRaises(MemoryError):
                self.plan(25, mode)

    def test_profile_and_cli(self):
        validate_profiles({"q": self.p})
        with self.assertRaises(ValueError):
            validate_profiles({"q": dict(self.p, mode="unknown")})
        for cmd in ("serve", "plan", "run"):
            args = parser().parse_args(
                [cmd, "q"] + (["hello"] if cmd == "run" else []) + ["--mode", "hybrid"]
            )
            self.assertEqual(args.mode, "hybrid")
