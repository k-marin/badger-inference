"""Replay the recorded server format, including partial requests."""
import unittest

from examples.report_deepseek_loading import requests, summarize


class LoadingReport(unittest.TestCase):
    def test_partial_stream_does_not_contaminate_next_turn(self):
        lines = """Accepted 30 input tokens, output limit 20 tools 1
Prefix reuse 18 of 30
V4.1 prefill 1-12/12 in 3.00s
V4.1 profile | first 3.0s | 9 after first in 0.7s | 12.86 t/s | 83 reads | 18 hits
Accepted 25 input tokens, output limit 20 tools 1
Prefix reuse 20 of 25
V4.1 prefill 1-5/5 in 0.50s
V4.1 prompt 5 tokens in 0.75s | 6.7 t/s | 20 reads | peak MLX 90.0 GB
V4.1 profile | first 1.1s | 4 after first in 0.25s | 16.0 t/s | 50 reads | 12 hits
V4.1 split | 48 rows in 12 groups | ms/token reserve 0.4 fence 0.1 submit 0.1 read 24.0
Streaming usage sent 25 input 5 output
"""
        rows = list(requests(lines.splitlines()))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["cached"], 20)
        self.assertEqual(summarize(rows)["median_prompt_outside_prefill_s"], 0.25)

    def test_weight_by_number_of_generated_ids(self):
        base = dict(first=1, prompt=1, prefill=1, misses=4, rows=3, elapsed=0.1)
        result = summarize([dict(base, count=1, read=40), dict(base, count=3, read=20)])
        self.assertEqual(result["read_ms_per_token"], 25)
        self.assertEqual(result["decode_tps"], 20)
        with self.assertRaises(ValueError):
            summarize([])

