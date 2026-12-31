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
            for flag in ("BADGER_DFLASH_TREE", "BADGER_DFLASH_OVERLAP"):
                with patch.dict(os.environ, {flag: "1"}), self.assertRaisesRegex(ValueError, flag):
                    SwiftWorker(store, "flash-next", None, 1)
            store.dflash2 = Path("/draft/model.safetensors")
            with patch.dict(os.environ, BADGER_DFLASH_TREE="1"), self.assertRaisesRegex(ValueError, "auto"):
                SwiftWorker(store, "flash-next", None, 1)

    def test_tree_row_budget(self):
        store = SimpleNamespace(family="qwen4_exp", dflash2=Path("/draft"), adaptive_rows=True)
        for enabled, limit in [("0", "16"), ("1", "3"), ("1", "17"), ("1", "x")]:
            with patch.dict(os.environ, BADGER_DFLASH_TREE=enabled, BADGER_DFLASH_TREE_ROWS=limit), \
                 patch.object(Path, "is_file", return_value=True), \
                 self.assertRaisesRegex(ValueError, "4 to 16"):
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
    def test_greedy_replay_and_prefix(self):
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
                     chain=False, split=False, defer_path=False):
            env = dict(os.environ, BADGER_PREFIX_CACHE="1", BADGER_FLASH_DISK_PREFIX="0",
                       BADGER_FLASH_FAST="0", MLX_MAX_MB_PER_BUFFER="128",
                       MLX_MAX_OPS_PER_BUFFER="16")
            env.update(BADGER_PROFILE="1", BADGER_DFLASH_TREE=str(int(tree)),
                       BADGER_TREE_CHECK="isolated" if rows else str(int(tree)),
                       BADGER_DFLASH_OVERLAP=str(int(overlap)))
            env.update(BADGER_CHAIN_EXPERTS=str(int(chain)), BADGER_SPLIT_HEAD=str(int(split)),
                       BADGER_DEFER_PATH=str(int(defer_path)), BADGER_CALIBRATE="0")
            env["BADGER_DIRECT_METAL"] = str(int(direct))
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
                env["BADGER_FLASH_DRAFT_Q8"] = "1"
            if tensor:
                env[tensor] = "1"
            env["BADGER_REQUIRE_AUTO_ROWS"] = "measured" if measured else "1"
            # Exercise partial rollback with compact updates against a full-state reference.
            env["BADGER_COMPACT_DELTA"] = "1" if measured or tensor == "BADGER_FLASH_M5_HEADS" else "0"
            env["BADGER_Q4_CONTIGUOUS"] = "1" if measured else "0"
            env["BADGER_DFLASH_LOOKUP"] = "1" if measured else "0"
            env.pop("BADGER_DFLASH_POWER", None)
            env["BADGER_FUSE_MIX"] = env["BADGER_MOE_REUSE"] = str(int(reuse))
            if measured or reuse or grouped:
                env["BADGER_FLASH_PAIR"] = "1"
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
                for ids, count in prompts + sparse:
                    proc.stdin.write(json.dumps(dict(prompt=ids, stops=[], count=count, depth=depth, adaptiveRows=auto)) + "\n")
                    proc.stdin.flush()
                    tokens = []
                    for line in proc.stdout:
                        if line.strip() == "done":
                            break
                        if not line.startswith("prefill "):
                            tokens.append(int(line))
                    if len(tokens) != count:
                        log.seek(0)
                        self.fail(f"Expected {count} tokens, received {len(tokens)}. {log.read()[-1600:]}")
                    results.append(tokens)
                proc.stdin.close()
                self.assertEqual(proc.wait(timeout=60), 0)
                if depth:
                    log.seek(0)
                    detail = log.read()
                    # A matching replay alone could mean the encoder fell back.
                    self.assertEqual("Badger direct Metal verification active: 4 dispatches" in detail,
                                     direct or chain)
                    self.assertEqual("Badger indirect expert dispatch active" in detail, chain)
                    self.assertEqual("Flash split Q8 target head active" in detail, split)
                    if tree:
                        self.assertRegex(detail, r"forks=[1-9]")
                    if rows:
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
                    self.assertRegex(detail.split("Flash prefix prompt=2044")[-1], r"forks=[1-9]")
                    self.assertIn("reused=2044 fresh=0", detail)
                return results[:len(prompts)]

        reference = generate(0)
        self.assertEqual(reference, generate(7))
        self.assertEqual(reference, generate(7, auto=True, direct=True))
        self.assertEqual(reference, generate(7, overlap=True))
        self.assertEqual(reference, generate(7, auto=True, tree=True, overlap=True))
        # The explicit wide budget changes projection shapes. Require
        # greedy counting, cached replay and exact off-path isolation on
        # every row, including the code and sparse-attention probes.
        wide = generate(7, auto=True, tree=True, overlap=True, rows=16)
        self.assertEqual(wide, generate(7, auto=True, tree=True, overlap=True, rows=16, reuse=True))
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
        self.assertEqual(reference[:3], wide[:3])
        self.assertEqual(wide[3], wide[5])
        self.assertEqual(wide[3][:1], wide[4])
        self.assertEqual(reference[4], wide[4])
        self.assertEqual(reference, generate(7, auto=True))
        self.assertEqual(reference, generate(7, auto=True, measured=True))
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
            chained = generate(7, auto=True, tensor="BADGER_FLASH_M5_HEADS", chain=True)
            self.assertEqual(reference[0][:8], chained[0][:8])
            self.assertEqual(chained[3], chained[5])
