from types import SimpleNamespace
import unittest

from badger_inference.__main__ import parser
from badger_inference.adapters.flash_next import PLE, text_index, validate
from badger_inference.planning import GB, G, choose


class FlashNext(unittest.TestCase):
    def setUp(self):
        self.vm = SimpleNamespace(total=128 * G, available=105 * GB)
        self.p = dict(input=8192, output=2048)
        self.s = SimpleNamespace(
            family="qwen4_exp", total=107 * GB, ple_bytes=32 * GB, cfg={}
        )

    def test_counts_only_resident_weights(self):
        p = choose(self.s, self.p, "auto", 100, self.vm)
        self.assertEqual(p.mode, "flash-next")
        self.assertEqual(p.resident, 75 * GB + 12 * G + 24576 * 10240)
        with self.assertRaises(MemoryError):
            choose(self.s, self.p, "auto", 75, self.vm)

    def test_no_expert_paging(self):
        with self.assertRaises(ValueError):
            choose(self.s, self.p, "hybrid", 100, self.vm)

    def test_namespaces(self):
        spans = {
            "language_model." + PLE + "0.weight": (0, 0, 80),
            "vision_tower.weight": (0, 0, 200),
            "mtp.fc_embedding.weight": (0, 0, 20),
        }
        text, size = text_index(spans)
        self.assertEqual(size, 80)
        self.assertEqual(set(text), {PLE + "0.weight", "mtp.fc_embedding.weight"})

    def test_reject_pruned(self):
        self.s.cfg = dict(
            text_config=dict(hidden_size=2560, num_hidden_layers=48, num_experts=288)
        )
        with self.assertRaises(ValueError):
            validate(self.s)

    def test_depth(self):
        for cmd in ("serve", "run"):
            args = parser().parse_args(
                [cmd, "flash"]
                + (["test"] if cmd == "run" else [])
                + ["--mtp-depth", "0"]
            )
            self.assertEqual(args.mtp_depth, 0)
