import unittest

from examples.deepseek_agent_metrics import summarize


class AgentMetrics(unittest.TestCase):
    def test_excludes_first_tokens_and_weights_by_time(self):
        log = """Accepted 123 input tokens, output limit 100 tools 3
V4.1 profile | first 2.0s | 10 after first in 1.0s | 10 t/s | 20 reads | 60 hits
Streaming usage sent
Accepted 140 input tokens, output limit 100 tools 3
V4.1 profile | first 3.0s | 6 after first in 3.0s | 2 t/s | 3 reads | 1 hits
Streaming usage sent
"""
        row = summarize(log)
        self.assertEqual(row["model_s"], 9)
        self.assertEqual(row["weighted_decode_tps"], 4)
        self.assertEqual(row["longest_hit_pct"], 75)
        self.assertEqual(row["total_output"], 18)
        with self.assertRaises(ValueError):
            summarize(log[:-6])
