import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from badger_inference.__main__ import parser
from badger_inference.adapters.flash_next import check_worker, dflash2_weights
from badger_inference.swift import SwiftWorker


class DFlash2Tests(unittest.TestCase):
    def test_opt_in(self):
        for action in ("plan", "serve", "run"):
            args = [action, "flash-next"] + (["hello"] if action == "run" else [])
            self.assertEqual(parser().parse_args(args + ["--dflash2", "/draft",
                                                          "--verify-rows", "auto"]).verify_rows, "auto")
            self.assertIsNone(parser().parse_args(args).dflash2)
            self.assertFalse(parser().parse_args(args).m5_experts)
            opts = parser().parse_args(args + ["--dflash2", "/draft", "--m5-matmul", "heads",
                                               "--draft-shortlist", "--draft-q8"])
            self.assertTrue(opts.draft_shortlist and opts.draft_q8)
            self.assertTrue(parser().parse_args(args + ["--dflash2", "/draft", "--m5-experts"]).m5_experts)
            self.assertEqual(parser().parse_args(args + ["--dflash2", "/draft"]).dflash2,
                             Path("/draft"))

    def test_tensor_matmul_modes(self):
        for mode, key in [("draft", "BADGER_FLASH_M5_DRAFT"), ("heads", "BADGER_FLASH_M5_HEADS"),
                          ("full", "BADGER_FLASH_M5")]:
            args = parser().parse_args(["serve", "flash-next", "--dflash2", "/draft",
                                        "--m5-matmul", mode])
            self.assertEqual(args.m5_matmul, mode)
            store = SimpleNamespace(family="qwen4_exp", root=Path("/model"), total=107_000_000_000,
                                    dflash2=Path("/draft/model.safetensors"), flash_kernels=[key])
            with patch.dict(os.environ, BADGER_FLASH_M5="1", BADGER_FLASH_M5_DRAFT="1", BADGER_FLASH_M5_HEADS="1",
                            BADGER_EXPERTS="grouped"), patch.object(Path, "is_file", return_value=True), \
                 patch("badger_inference.swift.subprocess.Popen") as launch, \
                 patch("badger_inference.swift.ResidentBudget"):
                launch.return_value.stdout.readline.return_value = "ready 131072 8192 dflash2 kernels=" + key
                SwiftWorker(store, "flash-next", SimpleNamespace(gb=95, usable=95e9), 1)
                env = launch.call_args.kwargs["env"]
                self.assertEqual([k for k in env if k.startswith("BADGER_FLASH_M5")], [key])
                self.assertEqual(env[key], "1")

    def test_experimental_kernel_handshake(self):
        args = parser().parse_args(["serve", "flash-next", "--dflash2", "/draft",
                                    "--paired-experts", "--wide-verify", "--activations", "int8"])
        self.assertTrue(args.paired_experts and args.wide_verify)
        self.assertEqual(args.activations, "int8")
        keys = ["BADGER_FLASH_PAIR", "BADGER_FLASH_WIDE", "BADGER_FLASH_INT8"]
        store = SimpleNamespace(family="qwen4_exp", root=Path("/model"), total=107_000_000_000,
                                dflash2=Path("/draft/model.safetensors"), adaptive_rows=True,
                                flash_kernels=keys)
        with patch.dict(os.environ, BADGER_EXPERTS="grouped"), \
             patch.object(Path, "is_file", return_value=True), \
             patch("badger_inference.swift.subprocess.Popen") as launch, \
             patch("badger_inference.swift.ResidentBudget"):
            ready = "ready 131072 8192 dflash2 auto"
            launch.return_value.stdout.readline.side_effect = [ready, ready + " kernels=" + ",".join(keys)]
            plan = SimpleNamespace(gb=95, usable=95e9)
            with self.assertRaisesRegex(ValueError, "Metal kernels"):
                SwiftWorker(store, "flash-next", plan, 1)
            SwiftWorker(store, "flash-next", plan, 1)
            for key in keys:
                self.assertEqual(launch.call_args.kwargs["env"][key], "1")

    def test_draft_identity_and_strict_verification(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, clear=True):
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "Missing"):
                dflash2_weights(root)
            (root / "model.safetensors").write_bytes(b"wrong draft")
            with self.assertRaisesRegex(ValueError, "99c1a314"):
                dflash2_weights(root)
            os.environ["BADGER_FLASH_FAST"] = "1"
            with self.assertRaisesRegex(ValueError, "full target"):
                dflash2_weights(root)

    def test_handshake(self):
        check_worker("ready 131072 8192 ple=1 dflash2", 131072, 1, dflash2=True)
        for line, requested in [("ready 131072 8192", True),
                                ("ready 131072 8192 dflash2", False)]:
            with self.assertRaises(ValueError):
                check_worker(line, 131072, dflash2=requested)

    def test_tree_needs_adaptive_rows_and_overlap_needs_draft(self):
        store = SimpleNamespace(family="qwen4_exp", dflash2=None)
        with patch.object(Path, "is_file", return_value=True):
            for flag in ("BADGER_DFLASH_TREE", "BADGER_DFLASH_OVERLAP", "BADGER_DRAFT_QKV"):
                with patch.dict(os.environ, {flag: "1"}), self.assertRaisesRegex(ValueError, flag):
                    SwiftWorker(store, "flash-next", None, 1)
            store.dflash2 = Path("/draft/model.safetensors")
            with patch.dict(os.environ, BADGER_DFLASH_TREE="1"), self.assertRaisesRegex(ValueError, "auto"):
                SwiftWorker(store, "flash-next", None, 1)

    def test_pruning_requires_tree(self):
        store = SimpleNamespace(family="qwen4_exp", dflash2=Path("/draft"), adaptive_rows=True)
        with patch.dict(os.environ, BADGER_PRUNE_TREE="1", BADGER_DFLASH_TREE="0"), \
             patch.object(Path, "is_file", return_value=True), \
             self.assertRaisesRegex(ValueError, "BADGER_PRUNE_TREE requires"):
            SwiftWorker(store, "flash-next", None, 1)

    def test_profile_and_expert_modes(self):
        store = SimpleNamespace(family="qwen4_exp", dflash2=Path("/draft"), adaptive_rows=False)
        for key, value in (("BADGER_GPU_TRACE", "invalid"), ("BADGER_DRAFT_LOOKAHEAD", "1"),
                           ("BADGER_DENSITY", "1"), ("BADGER_COLUMN_MOE", "1"), ("BADGER_BEST_TREE", "1"),
                           ("BADGER_PACKED_Q4", "1"), ("BADGER_PACKED_EXACT", "1"),
                           ("BADGER_COLUMN_COST", "1"),
                           ("BADGER_CYCLE_MS", "21"),
                           ("BADGER_TILED_HEAD", "1"),
                           ("BADGER_WIDE_SHORTLIST", "1"), ("BADGER_COMPACT_THREE", "1"),
                           ("BADGER_ADAPTIVE_SHORTLIST", "1"),
                           ("BADGER_GPU_PLAN", "1"), ("BADGER_TUNE_ROWS", "1"), ("BADGER_SHARED_BRANCH", "1")):
            with self.subTest(key=key), patch.dict(os.environ, {key: value}), \
                 patch.object(Path, "is_file", return_value=True), self.assertRaisesRegex(ValueError, key):
                SwiftWorker(store, "flash-next", None, 1)

    def test_cycle_budget_limits_and_conflicts(self):
        store = SimpleNamespace(family="qwen4_exp", dflash2=Path("/draft"), adaptive_rows=True)
        for extra in [dict(BADGER_CYCLE_MS=v) for v in ("", "nan", "inf", "-1", "0", "1001", "x")] + [
            {flag: "1"} for flag in ("BADGER_GPU_PLAN", "BADGER_TUNE_ROWS", "BADGER_DFLASH_TREE",
                                     "BADGER_DFLASH_LOOKUP", "BADGER_CALIBRATE", "BADGER_DRAFT_LOOKAHEAD",
                                     "BADGER_FLASH_FAST", "BADGER_EXPERT_BUDGET")
        ]:
            flags = {"BADGER_CYCLE_MS": "21", **extra}
            with self.subTest(flags=flags), patch.dict(os.environ, flags, clear=True), \
                 patch.object(Path, "is_file", return_value=True), self.assertRaisesRegex(ValueError, "BADGER_CYCLE_MS"):
                SwiftWorker(store, "flash-next", None, 1)

    def test_cycle_budget_worker_options(self):
        kernels = ("BADGER_FLASH_M5_HEADS",)
        store = SimpleNamespace(family="qwen4_exp", root=Path("/model"), total=107_000_000_000,
                                dflash2=Path("/draft"), adaptive_rows=True, flash_kernels=kernels)
        with patch.dict(os.environ, BADGER_CYCLE_MS="21", BADGER_TILED_HEAD="1", clear=True), \
             patch.object(Path, "is_file", return_value=True), \
             patch("badger_inference.swift.subprocess.Popen") as launch, \
             patch("badger_inference.swift.ResidentBudget"):
            launch.return_value.stdout.readline.return_value = "ready 131072 8192 dflash2 auto kernels=" + kernels[0]
            SwiftWorker(store, "flash-next", SimpleNamespace(gb=95, usable=95e9), 1)
            env = launch.call_args.kwargs["env"]
            self.assertEqual(float(env["BADGER_CYCLE_MS"]), 21)
            self.assertEqual(env["BADGER_TILED_HEAD"], "1")
            store.measured_rows = True
            with self.assertRaisesRegex(ValueError, "BADGER_CYCLE_MS"):
                SwiftWorker(store, "flash-next", None, 1)
            with patch.dict(os.environ, BADGER_SPLIT_HEAD="1"), self.assertRaisesRegex(ValueError, "BADGER_TILED_HEAD"):
                SwiftWorker(store, "flash-next", None, 1)

    def test_hybrid_and_measured_tree_options(self):
        kernels = ("BADGER_FLASH_M5_HEADS",)
        store = SimpleNamespace(family="qwen4_exp", root=Path("/model"), total=107_000_000_000,
                                dflash2=Path("/draft"), adaptive_rows=True, flash_kernels=kernels)
        flags = dict(BADGER_COST_TREE="1", BADGER_COLUMN_MOE="1", BADGER_HYBRID_MOE="1",
                     BADGER_FUSED_RESIDUAL="1", BADGER_RANK_TREE="1", BADGER_DRAFT_TOPK="1",
                     BADGER_TILED_HEAD="1")
        with patch.dict(os.environ, flags, clear=True), patch.object(Path, "is_file", return_value=True), \
             patch("badger_inference.swift.subprocess.Popen") as launch, patch("badger_inference.swift.ResidentBudget"):
            launch.return_value.stdout.readline.return_value = "ready 131072 8192 dflash2 auto kernels=" + kernels[0]
            SwiftWorker(store, "flash-next", SimpleNamespace(gb=95, usable=95e9), 1)
            env = launch.call_args.kwargs["env"]
            for option in ("BADGER_DFLASH_TREE", "BADGER_BEST_TREE", "BADGER_SHARED_BRANCH"):
                self.assertEqual(env[option], "1")
            for key, value, error in [
                ("BADGER_SHARED_BRANCH", "0", "COST_TREE"), ("BADGER_GPU_PLAN", "1", "COST_TREE"),
                ("BADGER_COST_TREE", "0", "RANK_TREE"), ("BADGER_TILED_HEAD", "0", "DRAFT_TOPK"),
                ("BADGER_VECTOR_Q4", "x", "VECTOR_Q4"), ("BADGER_FULLK_MOE", "1", "FULLK_MOE"),
                ("BADGER_STREAM_Q4", "2", "STREAM_Q4"),
                ("BADGER_CALIBRATE", "1", "COST_TREE"), ("BADGER_CYCLE_MS", "21", "COST_TREE"),
                ("BADGER_PACKED_Q4", "1", "HYBRID_MOE"), ("BADGER_HYBRID_MOE", "4", "HYBRID_MOE"),
                ("BADGER_COLUMN_MOE", "0", "HYBRID_MOE"), ("BADGER_FUSED_RESIDUAL", "2", "FUSED_RESIDUAL")
            ]:
                with self.subTest(key=key), patch.dict(os.environ, {key: value}), self.assertRaisesRegex(ValueError, error):
                    SwiftWorker(store, "flash-next", None, 1)
            with patch.dict(os.environ, BADGER_HYBRID_MOE="0", BADGER_VECTOR_Q4="1"), self.assertRaisesRegex(
                ValueError, "VECTOR_Q4"
            ):
                SwiftWorker(store, "flash-next", None, 1)
            with patch.dict(os.environ, BADGER_STREAM_Q4="1"):
                SwiftWorker(store, "flash-next", SimpleNamespace(gb=95, usable=95e9), 1)
                self.assertEqual(launch.call_args.kwargs["env"]["BADGER_STREAM_Q4"], "1")
                for invalid in (dict(BADGER_HYBRID_MOE="0"), dict(BADGER_PACKED_Q4="1")):
                    with patch.dict(os.environ, invalid), self.assertRaisesRegex(ValueError, "STREAM_Q4"):
                        SwiftWorker(store, "flash-next", None, 1)
            with patch.dict(os.environ, BADGER_HYBRID_MOE="0", BADGER_FULLK_MOE="1", BADGER_PACKED_Q4="1"):
                SwiftWorker(store, "flash-next", SimpleNamespace(gb=95, usable=95e9), 1)
                with patch.dict(os.environ, BADGER_PACKED_EXACT="1"), self.assertRaisesRegex(ValueError, "FULLK_MOE"):
                    SwiftWorker(store, "flash-next", None, 1)

    def test_draft_trimming_and_expert_limit(self):
        kernels = ("BADGER_FLASH_M5_HEADS",)
        store = SimpleNamespace(family="qwen4_exp", root=Path("/model"), total=107_000_000_000,
                                dflash2=Path("/draft"), adaptive_rows=True, flash_kernels=kernels)
        flags = dict(BADGER_COLUMN_MOE="1", BADGER_HYBRID_MOE="1", BADGER_TRIM_DRAFT="1")
        with patch.dict(os.environ, flags, clear=True), patch.object(Path, "is_file", return_value=True), \
             patch("badger_inference.swift.subprocess.Popen") as launch, patch("badger_inference.swift.ResidentBudget"):
            plan = SimpleNamespace(gb=95, usable=95e9)
            for n in (1, 5, 9, 10):
                os.environ["BADGER_TAIL_EXPERTS"] = str(n)
                suffix = f" tail={n}" if n < 10 else ""
                launch.return_value.stdout.readline.return_value = (
                    f"ready 131072 8192 dflash2 auto trim{suffix} kernels=" + kernels[0])
                SwiftWorker(store, "flash-next", plan, 1)
                self.assertEqual(launch.call_args.kwargs["env"]["BADGER_TAIL_EXPERTS"], str(n))
            os.environ["BADGER_TAIL_EXPERTS"] = "5"
            with self.assertRaisesRegex(ValueError, "unconfirmed"):
                SwiftWorker(store, "flash-next", plan, 1)
            with patch.dict(os.environ, BADGER_WIDE_LOOKUP="1"), self.assertRaisesRegex(
                ValueError, "BADGER_WIDE_LOOKUP"
            ):
                SwiftWorker(store, "flash-next", plan, 1)
            for key, value in [
                ("BADGER_AGENT_RESUME", "2"), ("BADGER_BLOCKED_QSA", "x"), ("BADGER_DRAFT_KV", "2"),
                ("BADGER_TAIL_EXPERTS", "0"), ("BADGER_TAIL_EXPERTS", "11"), ("BADGER_TAIL_EXPERTS", "05"),
                ("BADGER_TAIL_EXPERTS", "x"), ("BADGER_TRIM_DRAFT", "2"), ("BADGER_HYBRID_MOE", "0"),
                ("BADGER_DFLASH_TREE", "1"), ("BADGER_DFLASH_OVERLAP", "1"), ("BADGER_CALIBRATE", "1"),
                ("BADGER_EXPERT_BUDGET", "1"), ("BADGER_STREAM_Q4", "1"), ("BADGER_PACKED_Q4", "1")
            ]:
                with self.subTest(key=key), patch.dict(os.environ, {key: value}), self.assertRaisesRegex(
                    ValueError, "BADGER_(TRIM_DRAFT|TAIL_EXPERTS|AGENT_RESUME|BLOCKED_QSA|DRAFT_KV)"
                ):
                    SwiftWorker(store, "flash-next", None, 1)

    def test_input_tiles_and_confidence_reranking(self):
        kernels = ("BADGER_FLASH_M5_HEADS",)
        store = SimpleNamespace(family="qwen4_exp", root=Path("/model"), total=107_000_000_000,
                                dflash2=Path("/draft"), adaptive_rows=True, flash_kernels=kernels)
        flags = dict(BADGER_COLUMN_MOE="1", BADGER_HYBRID_MOE="1", BADGER_TRIM_DRAFT="1",
                     BADGER_TAIL_EXPERTS="5", BADGER_TILED_INPUTS="1", BADGER_CONFIDENCE_RERANK="1")
        with patch.dict(os.environ, flags, clear=True), patch.object(Path, "is_file", return_value=True), \
             patch("badger_inference.swift.subprocess.Popen") as launch, patch("badger_inference.swift.ResidentBudget"):
            plan = SimpleNamespace(gb=95, usable=95e9)
            banner = "ready 131072 8192 dflash2 auto trim tail=5{} kernels=" + kernels[0]
            launch.return_value.stdout.readline.return_value = banner.format(" tiled-inputs rerank")
            SwiftWorker(store, "flash-next", plan, 1)
            for flag in flags:
                self.assertEqual(launch.call_args.kwargs["env"][flag], flags[flag])
            with patch.dict(os.environ, BADGER_DRAFT_TOPK="1", BADGER_TILED_HEAD="1",
                            BADGER_BLEND_LOOKUP="1", BADGER_DFLASH_LOOKUP="1"):
                with self.assertRaisesRegex(ValueError, "unconfirmed"):
                    SwiftWorker(store, "flash-next", plan, 1)
                launch.return_value.stdout.readline.return_value = banner.format(" tiled-inputs rerank blend")
                SwiftWorker(store, "flash-next", plan, 1)
                self.assertEqual(launch.call_args.kwargs["env"]["BADGER_BLEND_LOOKUP"], "1")
                with patch.object(store, "flash_kernels", kernels + ("BADGER_FLASH_PAIR",)), \
                     patch.dict(os.environ, BADGER_ADAPTIVE_FORK="1", BADGER_COMPACT_DELTA="1",
                                BADGER_DIRECT_METAL="1"):
                    paired = banner + ",BADGER_FLASH_PAIR"
                    launch.return_value.stdout.readline.return_value = paired.format(" tiled-inputs rerank blend")
                    with self.assertRaisesRegex(ValueError, "unconfirmed"):
                        SwiftWorker(store, "flash-next", plan, 1)
                    launch.return_value.stdout.readline.return_value = paired.format(
                        " tiled-inputs rerank blend adaptive-fork")
                    SwiftWorker(store, "flash-next", plan, 1)
                    self.assertEqual(launch.call_args.kwargs["env"]["BADGER_ADAPTIVE_FORK"], "1")
                    with patch.dict(os.environ, BADGER_COMPACT_FORK="1"):
                        with self.assertRaisesRegex(ValueError, "unconfirmed"):
                            SwiftWorker(store, "flash-next", plan, 1)
                        launch.return_value.stdout.readline.return_value = paired.format(
                            " tiled-inputs rerank blend adaptive-fork compact-fork")
                        SwiftWorker(store, "flash-next", plan, 1)
                        self.assertEqual(launch.call_args.kwargs["env"]["BADGER_COMPACT_FORK"], "1")
                        with patch.dict(os.environ, BADGER_ADAPTIVE_FORK="0"), self.assertRaisesRegex(
                            ValueError, "BADGER_COMPACT_FORK requires BADGER_ADAPTIVE_FORK"
                        ):
                            SwiftWorker(store, "flash-next", plan, 1)
                    for key, value in [("BADGER_ADAPTIVE_FORK", "2"), ("BADGER_COMPACT_DELTA", "0"),
                                       ("BADGER_DIRECT_METAL", "0"), ("BADGER_TILED_INPUTS", "0")]:
                        with self.subTest(key=key), patch.dict(os.environ, {key: value}), self.assertRaisesRegex(
                            ValueError, "BADGER_ADAPTIVE_FORK"
                        ):
                            SwiftWorker(store, "flash-next", plan, 1)
                for key in ("BADGER_DRAFT_TOPK", "BADGER_TRIM_DRAFT", "BADGER_DFLASH_LOOKUP", "BADGER_FLASH_COPY"):
                    with patch.dict(os.environ, {key: "0"}), self.assertRaisesRegex(ValueError, "BADGER_BLEND_LOOKUP"):
                        SwiftWorker(store, "flash-next", plan, 1)
            for missing in ("", " tiled-inputs", " rerank"):
                launch.return_value.stdout.readline.return_value = banner.format(missing)
                with self.assertRaisesRegex(ValueError, "unconfirmed"):
                    SwiftWorker(store, "flash-next", plan, 1)
            for flag, value in [("BADGER_TILED_INPUTS", "-1"), ("BADGER_CONFIDENCE_RERANK", "2"),
                                ("BADGER_DFLASH_TREE", "1"), ("BADGER_DRAFT_LOOKAHEAD", "1"),
                                ("BADGER_DFLASH_OVERLAP", "1")]:
                with self.subTest(flag=flag), patch.dict(os.environ, {flag: value}), self.assertRaisesRegex(
                    ValueError, "BADGER_(TILED_INPUTS|CONFIDENCE_RERANK)"
                ):
                    SwiftWorker(store, "flash-next", None, 1)
            for mode in ("BADGER_FLASH_M5", "BADGER_FLASH_INT8"):
                store.flash_kernels = (mode,)
                with self.assertRaisesRegex(ValueError, "BADGER_TILED_INPUTS"):
                    SwiftWorker(store, "flash-next", None, 1)

    def test_tree_row_budget(self):
        store = SimpleNamespace(family="qwen4_exp", dflash2=Path("/draft"), adaptive_rows=True)
        for enabled, limit in [("0", "16"), ("1", "3"), ("1", "17"), ("1", "x")]:
            with patch.dict(os.environ, BADGER_DFLASH_TREE=enabled, BADGER_DFLASH_TREE_ROWS=limit), \
                 patch.object(Path, "is_file", return_value=True), \
                 self.assertRaisesRegex(ValueError, "4 to 16"):
                SwiftWorker(store, "flash-next", None, 1)

    def test_compact_column_default_and_override(self):
        kernels = ("BADGER_FLASH_PAIR", "BADGER_FLASH_M5_HEADS")
        store = SimpleNamespace(family="qwen4_exp", root=Path("/model"), total=107_000_000_000,
                                dflash2=Path("/draft"), adaptive_rows=True, flash_kernels=kernels)
        for compact, columns, override, expected in [
            ("1", "1", None, "1"), ("1", "1", "0", "0"),
            ("0", "1", None, None), ("1", "0", None, None),
        ]:
            flags = dict(BADGER_COMPACT_DELTA=compact, BADGER_COLUMN_MOE=columns)
            if override is not None:
                flags["BADGER_COMPACT_THREE"] = override
            with self.subTest(flags=flags), patch.dict(os.environ, flags, clear=True), \
                 patch.object(Path, "is_file", return_value=True), \
                 patch("badger_inference.swift.subprocess.Popen") as launch, \
                 patch("badger_inference.swift.ResidentBudget"):
                launch.return_value.stdout.readline.return_value = (
                    "ready 131072 8192 dflash2 auto kernels=" + ",".join(kernels))
                SwiftWorker(store, "flash-next", SimpleNamespace(gb=95, usable=95e9), 1)
                self.assertEqual(launch.call_args.kwargs["env"].get("BADGER_COMPACT_THREE"), expected)

    def test_packed_requires_resident_strict_q4(self):
        store = SimpleNamespace(family="qwen4_exp", dflash2=Path("/draft"),
                                flash_kernels=("BADGER_FLASH_M5_HEADS",))
        for slots, extra in [(1, {}), (0, {"BADGER_DENSITY": "1"}), (0, {"BADGER_FLASH_FAST": "1"})]:
            store.q8_slots = slots
            with self.subTest(slots=slots, flags=extra), patch.object(Path, "is_file", return_value=True), \
                 patch.dict(os.environ, dict(BADGER_PACKED_Q4="1", **extra), clear=True), \
                 self.assertRaisesRegex(ValueError, "BADGER_PACKED_Q4"):
                SwiftWorker(store, "flash-next", None, 1)

    def test_explicit_draft_overrides_inherited_environment(self):
        for draft, auto in [(None, False), (Path("/draft/model.safetensors"), False),
                            (Path("/draft/model.safetensors"), True)]:
            store = SimpleNamespace(family="qwen4_exp", root=Path("/model"),
                                    total=107_000_000_000, dflash2=draft, mtp_depth=4, adaptive_rows=auto)
            with patch.dict(os.environ, BADGER_FLASH_DFLASH2_FILE="stale"), \
                 patch.object(Path, "is_file", return_value=True), \
                 patch("badger_inference.swift.subprocess.Popen") as launch, \
                 patch("badger_inference.swift.ResidentBudget"):
                ready = "ready 131072 8192" + (" dflash2" if draft else "")
                if auto:
                    ready += " auto"
                launch.return_value.stdout.readline.side_effect = [ready, "123", "done"]
                worker = SwiftWorker(store, "flash-next", SimpleNamespace(gb=95, usable=95e9), 1)
                env = launch.call_args.kwargs["env"]
                self.assertEqual(env.get("BADGER_FLASH_DFLASH2_FILE"), str(draft) if draft else None)
                self.assertEqual(env.get("BADGER_REQUIRE_AUTO_ROWS"), "1" if auto else None)
                with patch.object(worker, "send") as send:
                    self.assertEqual(list(worker.tokens([42], 1, [])), [123])
                    self.assertEqual(send.call_args.args[0].get("adaptiveRows", False), auto)
                    self.assertEqual(send.call_args.args[0]["depth"], 7 if draft else 4)


@unittest.skipUnless(os.getenv("BADGER_TEST_FLASH_Q4") and os.getenv("BADGER_TEST_DFLASH2"),
                     "requires a local Flash Next Q4 checkpoint and DFlash2 draft")
class DFlash2MetalTests(unittest.TestCase):
    def _worker(self):
        import json
        import re
        import subprocess

        binary = Path(__file__).resolve().parents[1] / "native/.build-flash-next/BadgerSwift"
        draft = dflash2_weights(Path(os.environ["BADGER_TEST_DFLASH2"]))
        # Token IDs for '1,2,3,4,' and 'def factorial(n):' with indentation.
        sequence = [16, 11, 17, 11, 18, 11, 19, 11]
        code = [727, 51184, 1393, 1590, 198, 257]
        prompts = [(sequence, 32), (sequence, 3), (sequence + [20, 11], 15),
                   (code, 32), (code, 1), (code, 32)]

        def generate(depth, auto=False, measured=False, tensor=None, tree=False, overlap=False,
                     rows=None, reuse=False, grouped=False, pipeline=False, direct=False,
                     chain=False, split=False, defer_path=False, balanced=False, prune=False,
                     persistent=False, density=False, lookahead=False, recurrent=False,
                     columns=False, shared=False, best=False, planned=False, tuning=False,
                     packed=False, exact=False, compact_three=False, router=False, qkv=False,
                     wide_shortlist=False, adaptive_shortlist=False, q8_draft=True, long_prompt=False,
                     cycle_ms=None, tiled=False, hybrid=0, fused_residual=False, cost_tree=False,
                     paired=False, vector=False, topk=False, ranked=False, full_k=False, stream_q4=False,
                     trim_draft=False, tail_experts=10, tiled_inputs=False, confidence_rerank=False,
                     agent_resume=False, blocked_qsa=False, draft_kv=False, history_rows=None, blend_lookup=False,
                     adaptive_fork=False, isolate_fork=False, compact_fork=False):
            env = dict(os.environ, BADGER_PREFIX_CACHE="1", BADGER_FLASH_DISK_PREFIX="0",
                       BADGER_FLASH_FAST="0", MLX_MAX_MB_PER_BUFFER="128",
                       MLX_MAX_OPS_PER_BUFFER="16")
            env.update(BADGER_PROFILE="1", BADGER_DFLASH_TREE=str(int(tree)),
                       BADGER_TREE_CHECK="isolated" if rows or isolate_fork else str(int(tree)),
                       BADGER_ADAPTIVE_FORK=str(int(adaptive_fork)),
                       BADGER_COMPACT_FORK=str(int(compact_fork)),
                       BADGER_DFLASH_OVERLAP=str(int(overlap)))
            env.update(BADGER_CHAIN_EXPERTS=str(int(chain)), BADGER_SPLIT_HEAD=str(int(split)),
                       BADGER_DEFER_PATH=str(int(defer_path)), BADGER_CALIBRATE="0")
            env["BADGER_BALANCE_PAIRS"] = env["BADGER_NARROW_DOWN"] = str(int(balanced))
            env["BADGER_PRUNE_TREE"] = str(int(prune))
            env["BADGER_PERSISTENT"] = str(int(persistent))
            env["BADGER_DENSITY"] = str(int(density))
            env["BADGER_DRAFT_LOOKAHEAD"] = str(int(lookahead))
            env.update(BADGER_SHARED_BRANCH=str(int(shared)), BADGER_BEST_TREE=str(int(best)),
                       BADGER_COLUMN_MOE=str(int(columns)), BADGER_GPU_PLAN=str(int(planned)),
                       BADGER_TUNE_ROWS=str(int(tuning)), BADGER_EXPERT_BUDGET="0")
            env["BADGER_FUSE_RECURRENT"] = str(int(recurrent))
            env["BADGER_DIRECT_METAL"] = str(int(direct))
            env.update(BADGER_PACKED_Q4=str(int(packed)), BADGER_PACKED_EXACT=str(int(exact)),
                       BADGER_COMPACT_THREE=str(int(compact_three)), BADGER_ROUTER_REUSE=str(int(router)),
                       BADGER_DRAFT_QKV=str(int(qkv)), BADGER_WIDE_SHORTLIST=str(int(wide_shortlist)),
                       BADGER_ADAPTIVE_SHORTLIST=str(int(adaptive_shortlist)),
                       BADGER_COLUMN_COST="0")
            env.pop("BADGER_CYCLE_MS", None)
            if cycle_ms is not None:
                env["BADGER_CYCLE_MS"] = str(cycle_ms)
            env["BADGER_TILED_HEAD"] = str(int(tiled))
            env.update(BADGER_TRIM_DRAFT=str(int(trim_draft)), BADGER_TAIL_EXPERTS=str(tail_experts))
            env.update(BADGER_TILED_INPUTS=str(int(tiled_inputs)),
                       BADGER_AGENT_RESUME=str(int(agent_resume)), BADGER_BLOCKED_QSA=str(int(blocked_qsa)),
                       BADGER_DRAFT_KV=str(int(draft_kv)),
                       BADGER_CONFIDENCE_RERANK=str(int(confidence_rerank)))
            env.update(BADGER_HYBRID_MOE=str(hybrid), BADGER_FUSED_RESIDUAL=str(int(fused_residual)),
                       BADGER_COST_TREE=str(int(cost_tree)), BADGER_RANK_TREE=str(int(ranked)),
                       BADGER_VECTOR_Q4=str(int(vector)), BADGER_DRAFT_TOPK=str(int(topk)),
                       BADGER_FULLK_MOE=str(int(full_k)), BADGER_STREAM_Q4=str(int(stream_q4)))
            columns = columns or packed
            env["BADGER_GROUP_FORK"] = str(int(grouped))
            env["BADGER_VERIFY_PIPELINE"] = str(int(pipeline))
            env["BADGER_VERIFY_STRIDE"] = "4"
            env.pop("BADGER_DFLASH_TREE_ROWS", None)
            if rows:
                env["BADGER_DFLASH_TREE_ROWS"] = str(rows)
            env.pop("BADGER_FLASH_DFLASH2_FILE", None)
            env.pop("BADGER_FLASH_M5", None)
            env.pop("BADGER_FLASH_M5_DRAFT", None)
            env.pop("BADGER_FLASH_M5_HEADS", None)
            env.pop("BADGER_FLASH_M5_MOE", None)
            env.pop("BADGER_FLASH_SHORT", None)
            env.pop("BADGER_FLASH_DRAFT_Q8", None)
            if tensor == "BADGER_FLASH_M5_HEADS":
                env["BADGER_FLASH_SHORT"] = "1"
                env["BADGER_FLASH_DRAFT_Q8"] = str(int(q8_draft))
            if tensor:
                env[tensor] = "1"
            env["BADGER_REQUIRE_AUTO_ROWS"] = "measured" if measured else "1"
            # Exercise partial rollback with compact updates against a full-state reference.
            env["BADGER_COMPACT_DELTA"] = "1" if measured or tensor == "BADGER_FLASH_M5_HEADS" else "0"
            env["BADGER_Q4_CONTIGUOUS"] = "1" if measured else "0"
            env["BADGER_DFLASH_LOOKUP"] = "1" if measured or history_rows else "0"
            env["BADGER_WIDE_LOOKUP"] = "1" if history_rows == 16 else "0"
            env["BADGER_BLEND_LOOKUP"] = str(int(blend_lookup))
            env.pop("BADGER_DFLASH_POWER", None)
            env["BADGER_FUSE_MIX"] = env["BADGER_MOE_REUSE"] = str(int(reuse))
            env["BADGER_FLASH_PAIR"] = str(int(paired or measured or reuse or grouped or balanced))
            if depth:
                env["BADGER_FLASH_DFLASH2_FILE"] = str(draft)
            with tempfile.TemporaryFile(mode="w+") as log, subprocess.Popen(
                [str(binary), os.environ["BADGER_TEST_FLASH_Q4"]], env=env,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True
            ) as proc:
                self.assertEqual(proc.stdout.readline().strip(), "ready")
                results = []
                # Cross the 2048-token sparse attention boundary and repeat
                # the request to exercise the saved prefix under tree rollback.
                sparse = [([16, 11] * 1019 + code, 32)] * 2 if rows else []
                # Exercise a sorted matrix-matrix prefill followed by a
                # one-token tail, then an exact repeat from the prefix cache.
                large = [([16, 11] * 104 + code, 12)] * 2 if long_prompt else []
                # With two outputs, only the anchor needs verifying. Then
                # replay the same prompt with the second output as a stop.
                terminal = [(sequence, 2), (sequence, 8)] if trim_draft else []

                def turn(ids, count, stops=(), expected=None):
                    proc.stdin.write(json.dumps(dict(prompt=ids, stops=stops, count=count, depth=depth,
                                                     agent=agent_resume, adaptiveRows=auto)) + "\n")
                    proc.stdin.flush()
                    tokens = []
                    for line in proc.stdout:
                        if line.strip() == "done":
                            break
                        if not line.startswith("prefill "):
                            tokens.append(int(line))
                    if expected is None:
                        expected = 1 if stops else count
                    if len(tokens) != expected:
                        log.seek(0)
                        self.fail(f"Expected {expected} tokens, received {len(tokens)}. {log.read()[-1600:]}")
                    return tokens

                for index, (ids, count) in enumerate(prompts + terminal + sparse + large):
                    stops = [results[0][1]] if trim_draft and index == len(prompts) + 1 else []
                    results.append(turn(ids, count, stops))
                if agent_resume:
                    # Cross the 2048 pooled block boundary. With a length cap
                    # the last prediction is a bonus, not yet in the cache.
                    start = [16, 11] * 4099 + code
                    first = turn(start, 24)
                    extended = turn(start + first + sequence, 8)
                    # The target predicts the stop from one committed input.
                    # Extend that exact prefix with a tool result, then repeat.
                    stopped = turn(start, 24, [first[1]])
                    self.assertEqual(first[:1], stopped)
                    follow = start + stopped + sequence * 3
                    resumed = turn(follow, 16)
                    self.assertEqual(resumed, turn(follow, 16))
                    results.extend([first, extended, stopped, resumed])
                    if not history_rows:
                        # A temporary feedback edit then disappears after the
                        # response has replaced both generation checkpoints.
                        anchor = follow + resumed[:-1]
                        for variant, limit in [(18, 4), (19, 152), (20, 3)]:
                            results.append(turn(anchor + [16, 17, variant] + sequence, limit))
                if history_rows or adaptive_fork:
                    from tokenizers import Tokenizer
                    tokenizer = Tokenizer.from_file(str(Path(os.environ["BADGER_TEST_FLASH_Q4"]) / "tokenizer.json"))
                if adaptive_fork:
                    # Generate fresh code so repeated history matches cannot bypass the draft.
                    coding = tokenizer.encode(
                        "<|im_start|>user\nWrite a Python CLI that reads sales records from CSV, "
                        "validates dates and amounts, groups revenue by month and region and writes "
                        "a sorted JSON report. Include error handling and unittest coverage. "
                        "Return only the code.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                    ).ids
                    turn(coding, 512)  # Keep the paired prefix checks adjacent in results.
                if history_rows:
                    repeated = "".join(f"def convert_{i:02}(data):\n    total = sum(item * {i+1} for item in data)\n"
                                   "    return total / max(1, len(data))\n\n" for i in range(40))
                    source = tokenizer.encode(
                        "<|im_start|>user\nRepeat the following code verbatim from start to finish. "
                        "Return only the code.\n\n" + repeated + "<|im_end|>\n<|im_start|>assistant\n"
                        "<think>\n\n</think>\n\n" + repeated[:122]
                    ).ids
                    copied = turn(source, 160)
                    # Stop inside a wide match, then resume from the partial commit.
                    pos = next(i for i in range(9, 15) if copied[i] not in copied[:i])
                    self.assertEqual(copied[:pos], turn(source, 32, [copied[pos]], expected=pos))
                    followup = turn(source + copied[:pos] + sequence, 8)
                    results.extend([copied, followup])
                proc.stdin.close()
                self.assertEqual(proc.wait(timeout=60), 0)
                if depth:
                    log.seek(0)
                    detail = log.read()
                    # A matching replay alone could mean the encoder fell back.
                    self.assertEqual("Badger direct Metal verification active: 4 dispatches" in detail,
                                     (direct or chain or persistent or planned) and not (density or columns))
                    self.assertEqual("Badger direct Metal verification active: 5 dispatches" in detail, density or columns)
                    self.assertEqual("Badger persistent Metal bindings active" in detail, persistent or planned)
                    self.assertEqual("Flash draft lookahead changed=" in detail, lookahead)
                    self.assertEqual("Badger indirect expert dispatch active" in detail, chain or columns)
                    self.assertEqual("Flash split Q8 target head active" in detail, split)
                    self.assertEqual("Flash tiled Q8 vocabulary head active" in detail, tiled)
                    self.assertEqual("Badger column-parallel experts active" in detail, columns)
                    self.assertEqual("Flash packed Q4 columns=64" in detail, packed and not full_k)
                    self.assertEqual("Flash full-K Q4 tensor experts" in detail, full_k)
                    self.assertEqual("Flash interleaved Q4 experts" in detail, stream_q4)
                    self.assertEqual("Flash draft trimming enabled" in detail, trim_draft)
                    self.assertEqual("Flash tiled Q8 inputs layers=48" in detail, tiled_inputs)
                    self.assertEqual("Flash confidence rerank changed=" in detail, confidence_rerank)
                    self.assertEqual("approximate verification" in detail, tail_experts < 10)
                    if trim_draft or tail_experts < 10:
                        self.assertIn("Flash verification work rows=", detail)
                    if trim_draft:
                        self.assertIn("Flash verification work rows=1 unused=0 routed=480", detail)
                    self.assertEqual("Flash vector Q4 experts enabled" in detail, vector)
                    self.assertEqual("Flash ranked FP32 draft candidates enabled" in detail, topk)
                    self.assertEqual("Flash calibrated tree ranking enabled" in detail, ranked)
                    self.assertEqual("Flash prepared verification widths" in detail, planned)
                    self.assertEqual("Flash row tuning samples=" in detail, tuning)
                    self.assertEqual("Flash cycle target ms=" in detail, cycle_ms is not None)
                    self.assertEqual("Flash hybrid Q4 experts mode=" in detail, bool(hybrid))
                    self.assertEqual("Flash fused recurrent residual enabled" in detail, fused_residual)
                    self.assertEqual("Flash tree cost samples=" in detail, cost_tree)
                    if cycle_ms == 1:
                        self.assertRegex(detail, r"Flash depth counts \[0, [1-9]")
                    self.assertEqual("Flash best tree rounds=" in detail, best)
                    self.assertEqual("Flash shared branch commits=" in detail, shared or adaptive_fork)
                    if tree or adaptive_fork:
                        self.assertRegex(detail, r"Flash forks=[1-9]")
                    if adaptive_fork:
                        self.assertRegex(detail, r"Flash shared branch commits=[1-9]")
                        self.assertRegex(detail, r"Flash adaptive fork labels=[1-9]")
                        peaks = [int(x) for x in re.findall(r"maxTreeRows=(\d+)", detail)]
                        self.assertTrue(peaks and max(peaks) >= 3)
                        allowed = {0, 4, 6, 8, 10, 12}
                        if compact_fork:
                            allowed.update({3, 5, 7})
                        self.assertTrue(set(peaks) <= allowed)
                        coverage = re.findall(r"misses=(\d+) runnerHits=(\d+) covered=(\d+)", detail)
                        self.assertTrue(coverage)
                        for misses, hits, covered in coverage:
                            self.assertLessEqual(int(covered), int(hits))
                            self.assertLessEqual(int(hits), int(misses))
                        timed = re.search(r"Flash adaptive fork .*width/visits/ms .*tree\d+/\d+/", detail)
                        self.assertEqual(timed is None, isolate_fork)
                    if prune or best:
                        peaks = [int(x) for x in re.findall(r"maxTreeRows=(\d+)", detail)]
                        self.assertTrue(0 < max(peaks) <= rows)
                    elif rows:
                        self.assertIn(f"maxTreeRows={rows}", detail)
                    if overlap:
                        self.assertRegex(detail, r"prelaunches=[1-9]")
                    if tensor:
                        self.assertIn("Metal 4 tensor matmul", detail)
                    self.assertIn("reused=8 fresh=2", detail)
                    self.assertRegex(detail, r"accepted=[1-9]\d*/")
                    counts = re.findall(r"accepted=(\d+)/(\d+)", detail)
                    self.assertTrue(any(int(a) < int(b) for a, b in counts))
                if sparse:
                    self.assertEqual(results[-2], results[-1])
                    if not prune:
                        self.assertRegex(detail.split("Flash prefix prompt=2044")[-1], r"forks=[1-9]")
                    self.assertIn("reused=2044 fresh=0", detail)
                if long_prompt:
                    self.assertEqual(results[-2], results[-1])
                if agent_resume:
                    self.assertIn(f"reused={len(start) + 23} fresh=9 draft={len(start) + 23}", detail)
                    self.assertIn(f"reused={len(start) + 1} fresh=24 draft={len(start) + 1}", detail)
                    self.assertIn(f"reused={len(follow)} fresh=0 draft={len(follow)}", detail)
                    if not history_rows:
                        match = f"common={len(anchor) + 2} reused={len(anchor)} fresh=11 draft={len(anchor)}"
                        self.assertEqual(detail.count(match), 2)
                if history_rows:
                    self.assertIn(f"reused={len(source) + pos} fresh=8 draft={len(source) + pos}", detail)
                    if blend_lookup:
                        self.assertRegex(detail, r"Flash blend rounds=[1-9]")
                        self.assertRegex(detail, r"Flash blend rounds=\d+ wide=\d+ skipped=[1-9]")
                    widths = re.findall(r"Flash depth counts (\[[0-9, ]+\])", detail)
                    self.assertTrue(any(json.loads(x)[history_rows - 1] > 0 for x in widths))
                return results if shared or best or long_prompt or agent_resume or history_rows else results[:len(prompts)]

        return generate

    @unittest.skipUnless(os.getenv("BADGER_TEST_M5"), "requires M5")
    def test_vector_q4_and_draft_selection(self):
        generate = self._worker()
        base = dict(auto=True, tensor="BADGER_FLASH_M5_HEADS", direct=True, columns=True, paired=True,
                    compact_three=True, wide_shortlist=True, tiled=True, hybrid=1, fused_residual=True)
        self.assertEqual(generate(7, **base, long_prompt=True),
                         generate(7, **base, vector=True, long_prompt=True))
        branch = generate(7, **base, vector=True, topk=True, ranked=True, tree=True,
                          best=True, shared=True, cost_tree=True, rows=8)
        self.assertEqual(branch[3][:1], branch[4])

    @unittest.skipUnless(os.getenv("BADGER_TEST_M5"), "requires M5")
    def test_trimmed_verification(self):
        generate = self._worker()
        options = dict(auto=True, tensor="BADGER_FLASH_M5_HEADS", direct=True, columns=True, paired=True,
                       compact_three=True, wide_shortlist=True, tiled=True, hybrid=1, fused_residual=True,
                       vector=True, topk=True, long_prompt=True, trim_draft=True)
        for count in (10, 5):
            results = generate(7, **options, tail_experts=count)
            self.assertEqual(results[0][:2], results[6])
            self.assertEqual(results[0][:1], results[7])
            self.assertEqual(results[0][:3], results[1])
            self.assertEqual(results[3][:1], results[4])
            self.assertEqual(results[3], results[5])

    @unittest.skipUnless(os.getenv("BADGER_TEST_M5"), "requires M5")
    def test_agent_resume(self):
        generate = self._worker()
        options = dict(auto=True, tensor="BADGER_FLASH_M5_HEADS", direct=True, columns=True, paired=True,
                       compact_three=True, wide_shortlist=True, tiled=True, hybrid=1, fused_residual=True,
                       vector=True, topk=True, trim_draft=True, tiled_inputs=True, confidence_rerank=True,
                       agent_resume=True, tail_experts=5)
        self.assertEqual(generate(7, **options), generate(7, **options, blocked_qsa=True, draft_kv=True))

    @unittest.skipUnless(os.getenv("BADGER_TEST_M5"), "requires M5")
    def test_wide_lookup(self):
        generate = self._worker()
        options = dict(auto=True, tensor="BADGER_FLASH_M5_HEADS", direct=True, columns=True, paired=True,
                       compact_three=True, wide_shortlist=True, tiled=True, hybrid=1, fused_residual=True,
                       vector=True, topk=True, trim_draft=True, tiled_inputs=True, confidence_rerank=True,
                       agent_resume=True, tail_experts=5, blocked_qsa=True, draft_kv=True)
        control = generate(7, **options, history_rows=8)
        self.assertEqual(control, generate(7, **options, history_rows=16))
        blended = generate(7, **options, history_rows=16, blend_lookup=True)
        self.assertEqual(control[-2], blended[-2])  # Exact 160-token continuation.

    @unittest.skipUnless(os.getenv("BADGER_TEST_M5"), "requires M5")
    def test_adaptive_fork(self):
        generate = self._worker()
        common = dict(auto=True, tensor="BADGER_FLASH_M5_HEADS", direct=True, columns=True,
                      paired=True, compact_three=True, wide_shortlist=True, tiled=True, hybrid=1,
                      fused_residual=True, vector=True, topk=True, trim_draft=True, tiled_inputs=True,
                      blocked_qsa=True, draft_kv=True, adaptive_fork=True)
        # Exercise timing with all experts, then isolate the two paths in the agent configuration.
        for options in (dict(long_prompt=True), dict(confidence_rerank=True, agent_resume=True,
                       tail_experts=5, history_rows=16, blend_lookup=True, compact_fork=True, isolate_fork=True)):
            results = generate(7, **common, **options)
            self.assertEqual(results[0][:2], results[6])
            self.assertEqual(results[0][:1], results[7])
            self.assertEqual(results[3], results[5])

    @unittest.skipUnless(os.getenv("BADGER_TEST_M5"), "requires M5")
    def test_tiled_input_verification(self):
        generate = self._worker()
        options = dict(auto=True, tensor="BADGER_FLASH_M5_HEADS", direct=True, columns=True, paired=True,
                       compact_three=True, wide_shortlist=True, tiled=True, hybrid=1, fused_residual=True,
                       vector=True, topk=True, long_prompt=True, trim_draft=True, tiled_inputs=True,
                       confidence_rerank=True)
        for count in (5, 10):
            results = generate(7, **options, tail_experts=count)
            self.assertEqual(results[0][:2], results[6])
            self.assertEqual(results[0][:1], results[7])
            self.assertEqual(results[3], results[5])

    @unittest.skipUnless(os.getenv("BADGER_TEST_M5"), "requires M5")
    def test_interleaved_q4_experts(self):
        generate = self._worker()
        options = dict(auto=True, tensor="BADGER_FLASH_M5_HEADS", direct=True, columns=True, paired=True,
                       compact_three=True, wide_shortlist=True, tiled=True, hybrid=1, fused_residual=True,
                       vector=True, topk=True, long_prompt=True)
        self.assertEqual(generate(7, **options), generate(7, **options, stream_q4=True))

    @unittest.skipUnless(os.getenv("BADGER_TEST_M5"), "requires M5")
    def test_full_k_experts(self):
        generate = self._worker()
        run = generate(7, auto=True, tensor="BADGER_FLASH_M5_HEADS", direct=True, columns=True,
                       compact_three=True, wide_shortlist=True, tiled=True, fused_residual=True,
                       topk=True, paired=True, packed=True, full_k=True, long_prompt=True)
        self.assertEqual(run[3][:1], run[4])
        self.assertEqual(run[3], run[5])

    @unittest.skipUnless(os.getenv("BADGER_TEST_M5"), "requires M5")
    def test_hybrid_fused_and_cost_tree(self):
        generate = self._worker()
        base = dict(auto=True, tensor="BADGER_FLASH_M5_HEADS", direct=True, columns=True, paired=True,
                    compact_three=True, wide_shortlist=True, tiled=True)
        optimized = dict(hybrid=1, fused_residual=True)
        self.assertEqual(generate(7, **base, long_prompt=True),
                         generate(7, **base, **optimized, long_prompt=True))
        # The isolated check perturbs every off-path row at the same width
        # and verifies selected-path logits and a second sparse prefix hit.
        branch = generate(7, **base, **optimized, tree=True, best=True, shared=True,
                          cost_tree=True, rows=16)
        self.assertEqual(branch[3][:1], branch[4])

    @unittest.skipUnless(os.getenv("BADGER_TEST_M5"), "requires M5")
    def test_cycle_budget_and_tiled_head(self):
        generate = self._worker()
        base = dict(auto=True, tensor="BADGER_FLASH_M5_HEADS", direct=True, columns=True,
                    compact_three=True, wide_shortlist=True, long_prompt=True)
        reference = generate(7, **base)
        self.assertEqual(reference, generate(7, **base, tiled=True))
        # A deliberately unreachable budget exercises the two-row kernels
        # and compact rollback even on a faster future device.
        narrow = generate(7, **base, tiled=True, cycle_ms=1)
        self.assertEqual(narrow[0][:3], narrow[1])
        self.assertEqual(narrow[3], narrow[5])
        self.assertEqual(narrow[3][:1], narrow[4])

    @unittest.skipUnless(os.getenv("BADGER_TEST_M5"), "requires M5")
    def test_packed_columns_and_draft(self):
        generate = self._worker()
        base = dict(auto=True, tensor="BADGER_FLASH_M5_HEADS", direct=True, columns=True)
        reference = generate(7, **base, long_prompt=True)
        self.assertEqual(reference, generate(7, **base, packed=True, exact=True, long_prompt=True))
        fused = generate(7, **base, qkv=True, router=True, compact_three=True)
        self.assertEqual(reference[:6], fused)
        fast = generate(7, **base, packed=True, wide_shortlist=True, adaptive_shortlist=True, qkv=True)
        self.assertEqual(fast[3], fast[5])
        self.assertEqual(fast[3][:1], fast[4])
        self.assertEqual(generate(7, **base, q8_draft=False),
                         generate(7, **base, q8_draft=False, qkv=True))

    @unittest.skipUnless(os.getenv("BADGER_TEST_M5"), "requires M5")
    def test_planned_verification_and_columns(self):
        generate = self._worker()
        base = dict(auto=True, tensor="BADGER_FLASH_M5_HEADS", direct=True)
        reference = generate(7, **base)
        self.assertEqual(reference, generate(7, columns=True, **base))
        planned = generate(7, planned=True, tuning=True, overlap=True, **base)
        self.assertEqual(reference[0][:8], planned[0][:8])
        self.assertEqual(planned[3][:1], planned[4])

    @unittest.skipUnless(os.getenv("BADGER_TEST_M5"), "requires M5")
    def test_best_tree_sparse_commit(self):
        generate = self._worker()
        base = dict(auto=True, tensor="BADGER_FLASH_M5_HEADS", tree=True, best=True,
                    direct=True, overlap=True, rows=8)
        reference = generate(7, **base)
        self.assertEqual(reference, generate(7, shared=True, **base))
        self.assertEqual(reference, generate(7, shared=True, planned=True, columns=True, **base))

    def test_greedy_replay_and_prefix(self):
        generate = self._worker()
        reference = generate(0)
        self.assertEqual(reference, generate(7))
        self.assertEqual(reference, generate(7, auto=True, direct=True))
        self.assertEqual(reference, generate(7, auto=True, direct=True, recurrent=True))
        self.assertEqual(reference, generate(7, overlap=True))
        self.assertEqual(reference, generate(7, auto=True, tree=True, overlap=True))
        # The explicit wide budget changes projection shapes. Require
        # greedy counting, cached replay and exact off-path isolation on
        # every row, including the code and sparse-attention probes.
        wide = generate(7, auto=True, tree=True, overlap=True, rows=16)
        self.assertEqual(wide, generate(7, auto=True, tree=True, overlap=True, rows=16, reuse=True))
        self.assertEqual(wide, generate(7, auto=True, tree=True, overlap=True, rows=16, recurrent=True))
        # Compare the same wide trace both ways, including rollback, sparse
        # attention and the off-path perturbation check in the worker.
        grouped = generate(7, auto=True, tree=True, overlap=True, rows=16, grouped=True)
        self.assertEqual(grouped, generate(7, auto=True, tree=True, overlap=True, rows=16,
                                           grouped=True, pipeline=True))
        self.assertEqual(grouped, generate(7, auto=True, tree=True, overlap=True, rows=16,
                                           grouped=True, direct=True))
        self.assertEqual(reference[:3], grouped[:3])
        self.assertEqual(grouped[3], grouped[5])
        self.assertEqual(grouped[3][:1], grouped[4])
        self.assertEqual(wide, generate(7, auto=True, tree=True, overlap=True, rows=16,
                                        defer_path=True))
        pruned = generate(7, auto=True, tree=True, overlap=True, rows=16, prune=True)
        self.assertEqual(reference[:3], pruned[:3])
        self.assertEqual(pruned[3], pruned[5])
        self.assertEqual(pruned[3][:1], pruned[4])
        self.assertEqual(reference[:3], wide[:3])
        self.assertEqual(wide[3], wide[5])
        self.assertEqual(wide[3][:1], wide[4])
        self.assertEqual(reference[4], wide[4])
        self.assertEqual(reference, generate(7, auto=True))
        self.assertEqual(reference, generate(7, auto=True, measured=True))
        self.assertEqual(reference, generate(7, auto=True, balanced=True))
        if os.getenv("BADGER_TEST_M5") == "1":
            self.assertEqual(reference, generate(7, auto=True, tensor="BADGER_FLASH_M5_DRAFT"))
            full = generate(7, auto=True, tensor="BADGER_FLASH_M5")
            # Full mode rounds dequantized weights to FP16. Check the
            # counting prefix and repeated code generation independently.
            self.assertEqual(reference[0][:8], full[0][:8])
            self.assertEqual(full[3], full[5])
            moe = generate(7, auto=True, tensor="BADGER_FLASH_M5_MOE")
            self.assertEqual(reference[0][:8], moe[0][:8])
            self.assertEqual(moe[3], moe[5])
            short = generate(7, auto=True, tensor="BADGER_FLASH_M5_HEADS")
            self.assertEqual(reference[0][:8], short[0][:8])
            self.assertEqual(short[3], short[5])
            self.assertEqual(short, generate(7, auto=True, tensor="BADGER_FLASH_M5_HEADS", split=True))
            self.assertEqual(short, generate(7, auto=True, tensor="BADGER_FLASH_M5_HEADS", persistent=True))
            hybrid = generate(7, auto=True, tensor="BADGER_FLASH_M5_HEADS", persistent=True,
                              density=True, lookahead=True, tree=True, rows=16, overlap=True)
            self.assertEqual(reference[0][:8], hybrid[0][:8])
            self.assertEqual(hybrid[3], hybrid[5])
            chained = generate(7, auto=True, tensor="BADGER_FLASH_M5_HEADS", chain=True)
            self.assertEqual(reference[0][:8], chained[0][:8])
            self.assertEqual(chained[3], chained[5])
