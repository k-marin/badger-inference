import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from badger_inference import budget, flash_presets
from badger_inference.__main__ import main, parser
from badger_inference.adapters.flash_next import TILED_INPUT_BYTES
from badger_inference.planning import GB
from badger_inference.swift import SwiftWorker


class FlashPresetTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.store = SimpleNamespace(
            family="qwen4_exp", root=Path("/model"), total=107 * GB, base=39 * GB, ple_bytes=32 * GB,
            cfg={"quantization": {"bits": 4}, "max_position_embeddings": 131072},
            adapter=SimpleNamespace(batch=512), close=Mock(),
        )

    def launch(self, *args):
        """Exercise CLI validation and placement without starting a server."""
        profile = dict(path="/model", port=18107, ram_gb=95, input=114688, output=16384, batch=512)
        server = SimpleNamespace(start=Mock())
        output = io.StringIO()
        with (
            patch.object(sys, "argv", ["badger", *args]),
            patch.dict(sys.modules, {"badger_inference.server": server}),
            patch("badger_inference.__main__.profiles", return_value={"test": profile}),
            patch("badger_inference.__main__.token", return_value="test"),
            patch("badger_inference.__main__.Store") as model,
            patch("badger_inference.planning.psutil.virtual_memory",
                  return_value=SimpleNamespace(available=110 * GB, total=128 * GB)),
            patch("badger_inference.adapters.flash_next.dflash2_weights",
                  side_effect=lambda d: d / "model.safetensors") as weights,
            redirect_stderr(output),
        ):
            model.return_value.validate.return_value = self.store
            main()
        return server.start, weights, output.getvalue()

    def worker(self, plan, ready):
        with (tempfile.TemporaryDirectory() as tmp, patch.object(budget, "HOME", Path(tmp)),
              patch.object(budget, "profiles", return_value={"test": {"ram_gb": 95}}),
              patch.object(Path, "is_file", return_value=True),
              patch("badger_inference.swift.subprocess.Popen") as launch):
            launch.return_value.pid = os.getpid()
            launch.return_value.stdout.readline.return_value = "ready 131072 8192" + ready
            SwiftWorker(self.store, "test", plan, 512)
            output = io.StringIO()
            with redirect_stdout(output):
                budget.report("test")
            self.assertIn("Preset " + self.store.flash_preset, output.getvalue())
        return launch.call_args.kwargs["env"]

    def test_m5_worker_and_budget(self):
        for name, tail in (("fast", "10"), ("fastest", "5")):
            with self.subTest(preset=name):
                start, weights, text = self.launch("serve", "test", "--preset", name, "--vscode")
                weights.assert_called_once_with(Path("~/.cache/badger-inference/flash-next-dflash2"))
                self.assertIn("preset " + name, text)
                self.assertEqual("approximate" in text, name == "fastest")
                self.assertEqual(start.call_args.args[7:11], (True, True, 0, True))
                plan = start.call_args.args[3]
                self.assertEqual(self.store.mtp_depth, 0)
                self.assertEqual(self.store.tiled_input_bytes, TILED_INPUT_BYTES)
                head = (248320 // 32) * (2560 // 64) * 136 * 16
                base = 75 * GB + 12 * 2**30 + 4 * 2 * 256 * 12 * 131072
                self.assertEqual(plan.resident, base + head + TILED_INPUT_BYTES)
                banner = " dflash2 auto trim" + (" tail=5" if tail == "5" else "")
                banner += " tiled-inputs rerank blend adaptive-fork kernels=BADGER_FLASH_PAIR,"
                banner += "BADGER_FLASH_M5_HEADS,BADGER_FLASH_SHORT,BADGER_FLASH_DRAFT_Q8"
                env = self.worker(plan, banner)
                self.assertEqual(env["BADGER_TAIL_EXPERTS"], tail)
                self.assertEqual(env["BADGER_COMPACT_FORK"], "0")
                self.assertEqual(env["BADGER_FLASH_FAST"], "0")
                for switch in ("AGENT_RESUME", "WIDE_LOOKUP", "ADAPTIVE_FORK", "DIRECT_METAL",
                               "TILED_INPUTS", "TILED_HEAD", "VECTOR_Q4", "DFLASH_FUSED"):
                    self.assertEqual(env["BADGER_" + switch], "1")
                self.assertEqual(self.store.budget.flash_settings, {"preset": name})
                self.assertNotIn("BADGER_TAIL_EXPERTS", os.environ)

    def test_normal_uses_builtin_draft(self):
        start, weights, _ = self.launch("run", "test", "hello", "--preset", "normal")
        weights.assert_not_called()
        self.assertEqual(self.store.mtp_depth, 4)
        self.assertEqual(self.store.tiled_input_bytes, 0)
        env = self.worker(start.call_args.args[3], "")
        self.assertNotIn("BADGER_FLASH_DFLASH2_FILE", env)
        self.assertEqual(env["BADGER_TAIL_EXPERTS"], "10")

    def test_manual_launch_and_explicit_directory(self):
        start, weights, _ = self.launch("plan", "test", "--mtp-depth", "2")
        weights.assert_not_called()
        start.assert_not_called()
        self.assertFalse(hasattr(self.store, "flash_env"))
        self.assertEqual(self.store.mtp_depth, 2)
        start, weights, _ = self.launch("plan", "test", "--preset", "fast", "--dflash2", "/draft")
        weights.assert_called_once_with(Path("/draft"))
        start.assert_not_called()

    def test_conflicts(self):
        cli = parser()
        for name, flags in (("normal", ["--dflash2", "/draft"]), ("normal", ["--mtp-depth", "2"]),
                            ("fast", ["--splash"]), ("fast", ["--ane-prefetch", "0"]),
                            ("fast", ["--max-concurrent-requests", "2"]),
                            ("fastest", ["--m5-matmul", "full"]), ("fastest", ["--verify-rows", "all"]),
                            ("fastest", ["--mtp-depth", "0"]), ("fastest", ["--optimize", "off"])):
            args = cli.parse_args(["serve", "test", "--preset", name, *flags])
            with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, "--preset"):
                flash_presets.configure(args, self.store)
        args = cli.parse_args(["plan", "test", "--preset", "fast"])
        with patch.dict(os.environ, BADGER_TAIL_EXPERTS="5"), self.assertRaisesRegex(
            ValueError, "BADGER_TAIL_EXPERTS"
        ):
            flash_presets.configure(args, self.store)
        self.store.cfg["quantization"]["bits"] = 8
        with self.assertRaisesRegex(ValueError, "Flash Next Q4"):
            flash_presets.configure(args, self.store)

    def test_list_without_profiles(self):
        output = io.StringIO()
        with (patch.object(sys, "argv", ["badger", "presets"]), redirect_stdout(output),
              patch("badger_inference.__main__.profiles") as profiles):
            main()
        profiles.assert_not_called()
        for name in ("normal", "fast", "fastest"):
            self.assertIn("--preset " + name, output.getvalue())
        self.assertIn("approximate", output.getvalue())
