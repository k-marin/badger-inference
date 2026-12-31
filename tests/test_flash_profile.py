import runpy
import unittest
from pathlib import Path

summary = Path(__file__).resolve().parents[1] / "native/flash-next/summarize.py"
aggregate = runpy.run_path(str(summary))["aggregate"]


def profile(rounds, tokens, ms, bins):
    return (
        f"Flash profile | {rounds} rounds | draft {ms} ms | verify 25.000 ms "
        f"| other 0.100 ms | budget at 150 t/s 25.000 ms | emitted {tokens} "
        f"| accepted histogram {bins}"
    )


class FlashProfile(unittest.TestCase):
    def test_weights_durations_by_rounds(self):
        lines = [
            profile(2, 5, 3, [0, 1, 1]),
            "unrelated server log",
            profile(1, 1, 6, [1, 0, 0]).replace("150 t/s", "200 t/s"),
        ]
        count, rounds, emitted, times, histogram = aggregate(lines)
        self.assertEqual((count, rounds, emitted), (2, 3, 6))
        self.assertEqual(times["draft"], 12)
        self.assertEqual(times["verify"], 75)
        self.assertEqual(dict(histogram), {0: 1, 1: 1, 2: 1})

    def test_skip_warmup(self):
        rows = [profile(1, 0, 1, [1, 0]), profile(100, 383, 3, [0, 0, 0, 100])]
        self.assertEqual(aggregate(rows, minimum=380)[:3], (1, 100, 383))

    def test_invalid_round_count(self):
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            aggregate([profile(2, 3, 4, [1, 0])])

    def test_no_samples(self):
        with self.assertRaisesRegex(ValueError, "No matching rounds"):
            aggregate(["random input"])

    def test_streaming_request_spanning_two_chunks(self):
        rows = [
            "Accepted 30079 input tokens, output limit 16384 tools 27",
            "Flash prefill 0.5s for 99 fresh IDs",
            profile(2048, 8191, 4, [2048]),
            "Flash prefill 0.2s for 9 fresh IDs",
            profile(8, 31, 4, [8]),
            "Streaming usage sent 30079 input 8224 output",
        ]
        self.assertEqual(aggregate(rows)[0], 2)
        self.assertEqual(runpy.run_path(str(summary))["request_totals"](rows),
                         (1, 30079, 8224, 0.7))
