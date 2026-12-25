import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from badger_inference.__main__ import context, parser
from badger_inference.adapters import ADAPTERS
from badger_inference.adapters.flash_next import PLE, text_index, validate
from badger_inference.onboard import suggest
from badger_inference.planning import GB, G, choose


class FlashNext(unittest.TestCase):
    def setUp(self):
        self.vm = SimpleNamespace(total=128 * G, available=105 * GB)
        self.p = dict(input=8192, output=2048)
        self.s = SimpleNamespace(
            family="qwen4_exp",
            adapter=ADAPTERS["qwen4_exp"],
            root=Path("/tmp/Flash Next").resolve(),
            total=107 * GB,
            ple_bytes=32 * GB,
            cfg={},
        )

    @patch("badger_inference.onboard.next_port", return_value=18107)
    def test_profile_window(self, _port):
        for window, expected in (
            (262144, (57344, 8192)),
            (65536, (57344, 8192)),
            (32768, (28672, 4096)),
            (None, (28672, 4096)),
            (8192, (6144, 2048)),
        ):
            with self.subTest(window=window):
                self.s.cfg = {"text_config": {"max_position_embeddings": window}}
                _, profile = suggest(self.s, {})
                self.assertEqual((profile["input"], profile["output"]), expected)
                context(self.s, profile)
                with self.assertRaises(ValueError):
                    context(self.s, dict(profile, input=profile["input"] + 1))

    def test_extended_worker_handshake(self):
        from badger_inference.adapters.flash_next import check_worker

        check_worker("ready", 32768)
        check_worker("ready 65536 8192", 65536)
        for reply in ("ready", "ready 32768 8192", "ready 65536 4096", "error"):
            with self.assertRaisesRegex(ValueError, "Rebuild"):
                check_worker(reply, 65536)

    def test_flash_editor_reserve(self):
        import json
        import tempfile
        from badger_inference import vscode

        p = dict(input=57344, output=8192, port=18107)
        with tempfile.TemporaryDirectory() as tmp, patch.object(vscode, "HOME", Path(tmp)):
            path = Path(tmp) / "picker.json"
            for family, size in [("qwen4_exp", 49152), ("qwen3_next", 57344)]:
                vscode.register("demo", p, True, path=path, family=family)
                row = json.loads(path.read_text())[0]["models"][0]
                self.assertEqual((row["maxInputTokens"], row["maxOutputTokens"]), (size, 8192))
                self.assertTrue(row["toolCalling"])
        self.assertEqual(p["input"], 57344)

    def test_output_bound(self):
        context(self.s, dict(input=24576, output=8192, batch=512))
        with self.assertRaises(ValueError):
            context(self.s, dict(input=24575, output=8193, batch=512))

    def test_counts_only_resident_weights(self):
        p = choose(self.s, self.p, "auto", 100, self.vm)
        self.assertEqual(p.mode, "flash-next")
        self.assertEqual(p.resident, 75 * GB + 12 * G + 24576 * 10240)
        with self.assertRaises(MemoryError):
            choose(self.s, self.p, "auto", 75, self.vm)

    def test_flash_available(self):
        from badger_inference.planning import flash_available
        vm = SimpleNamespace(free=80 * G, available=98 * G)
        stats = "page size of 16384 bytes\nFile-backed pages: 2097152."
        self.assertEqual(flash_available(vm, stats), 109 * G)
        self.assertEqual(flash_available(vm, ""), vm.available)

    def test_preloaded_shards(self):
        from badger_inference.adapters.flash_next import check_worker
        p = dict(self.p, ple_ram_shards=83)
        vm = SimpleNamespace(total=128 * G, available=120 * GB)
        plan = choose(self.s, p, "auto", 112, vm)
        self.assertEqual(self.s.ple_ram_bytes, 83 * 250000000)
        self.assertEqual(plan.resident, 95750000000 + 12 * G + 24576 * 10240)
        with self.assertRaises(MemoryError):
            choose(self.s, p, "auto", 90, vm)
        with self.assertRaises(ValueError):
            choose(self.s, dict(p, ple_ram_shards=129), "auto", 112, vm)
        check_worker("ready 65536 8192 ple=83", 65536, 83)
        with self.assertRaises(ValueError):
            check_worker("ready 65536 8192", 65536, 83)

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
