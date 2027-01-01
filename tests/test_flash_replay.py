"""Validate the forced-prefix diagnostic protocol without an accelerator."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import unittest


spec = spec_from_file_location(
    "replay_prefix", Path(__file__).resolve().parents[1] / "native/flash-next/tools/replay_prefix.py")
replay = module_from_spec(spec)
spec.loader.exec_module(replay)


class ReplayTests(unittest.TestCase):
    def test_branch_miss_and_cut(self):
        trace = [
            "replayStart 1", "prefill 36",
            "replay 1 6 3 3 2 3 1 1 24.5 [2, 1, 3, 1, 1, 1, 0]",
            "replay 4 3 2 2 2 3 0 0 18.4 [1, 1, 1, 0]",
            "replay 7 2 1 1 1 1 0 0 16.0 [1]",
            "done",
        ]
        result = replay.read_trace(trace, 8)
        self.assertEqual(result["outcomes"], {"unselected_candidate": 1, "cut_correct": 1, "end": 1})
        self.assertEqual(result["miss_ranks"], {3: 1})
        self.assertEqual(result["target_mismatches"], 2)
        self.assertEqual(result["rescued"], 1)
        self.assertEqual(result["rows"], 11)
        self.assertEqual(result["emitted_after_first"], 7)

    def test_bonus_finishes_request(self):
        last = replay.parse_round("replay 1 1 0 0 0 1 0 0 19 [2]", 1, 1)
        self.assertEqual(last["outcome"], "end")
        with self.assertRaises(ValueError):
            replay.parse_round("replay 1 1 0 0 0 1 0 0 19 [2, 1]", 1, 2)
        row = replay.parse_round("replay 1 3 2 2 2 3 0 0 20 [1, 1, 1]", 1, 3)
        self.assertEqual(row["outcome"], "end")

    def test_absent_candidates_and_max_depth(self):
        for rank, outcome in [(-1, "outside_shortlist"), (0, "outside_top16")]:
            with self.subTest(rank=rank):
                row = replay.parse_round(f"replay 1 2 1 1 0 1 0 0 25 [{rank}]", 1, 1)
                self.assertEqual(row["outcome"], outcome)
        full = replay.parse_round("replay 4 8 7 7 7 8 0 0 31 [1,1,1,1,1,1,1]", 4, 8)
        self.assertEqual(full["outcome"], "full_block")
        self.assertIsNone(full["next_rank"])

    def test_reject_misaligned_or_incomplete_reference(self):
        for line in ("replay 2 2 1 1 0 1 0 0 11 [2]", "replay 1 2 1 1 0 1 0 0 11 [17]",
                     "replay 1 2 1 1 0 1 0 0 11 []", "done", "16"):
            with self.subTest(line=line), self.assertRaises(ValueError):
                replay.read_trace(["replayStart 0", line, "done"], 2)
        with self.assertRaises(RuntimeError):
            replay.read_trace(["replayStart 0"], 2)
