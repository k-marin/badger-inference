import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from badger_inference.speed import SpeedMeter


class MeterTest(TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("badger_inference.budget.HOME", self.home))
        self.meter = SpeedMeter("example")

    def state(self):
        return json.loads(self.meter.path.read_text())

    def test_first_token_and_final_flush_match_profiler(self):
        m = self.meter
        self.assertEqual(self.state()["recent"], [])
        m.begin(12, 512)
        self.assertIsNone(self.state()["current"]["ttft"])
        m.token(1, 20)
        m.token(2, 20.1)
        self.assertEqual(self.state()["current"]["tokens"], 1)
        m.token(11, 20.5)
        self.assertEqual(self.state()["current"]["tokens"], 11)
        m.token(16, 20.75)
        m.finish(22)
        sample = self.state()["recent"][0]
        self.assertEqual(sample["ttft"], 8)
        self.assertEqual(sample["elapsed"], 10)
        self.assertEqual((sample["tokens"] - 1) / sample["decode"], 20)
        self.assertIsNone(self.state()["current"])
        self.assertEqual(self.meter.path.stat().st_mode & 0o777, 0o600)
        m.close()
        self.assertFalse(m.path.exists())

    def test_bounded_history_and_disconnect_before_first_token(self):
        for i in range(7):
            self.meter.begin(0, i)
            self.meter.finish(1, failed=True)
        history = self.state()["recent"]
        self.assertEqual([s["inputs"] for s in history], [6, 5, 4, 3, 2, 1])
        self.assertTrue(all(s['failed'] and s['ttft'] is None for s in history))

    def test_write_error_does_not_abort_generation(self):
        with patch("badger_inference.speed.save", side_effect=OSError("disk full")):
            self.meter.begin(0, 42)
            self.meter.token(1, 1.5)
            self.meter.finish(2)
        self.assertEqual(self.meter.history[0]["tokens"], 1)


    def test_pooled_decode_outlives_history_and_excludes_failed_calls(self):
        for i in range(8):
            self.meter.begin(0, 10)
            self.meter.token(1, 1)
            self.meter.token(201, 2 if i < 4 else 4)
            self.meter.finish(8)
        self.meter.begin(0, 1)
        self.meter.token(1, 1)
        self.meter.token(99, 8)
        self.meter.finish(9, failed=True)
        self.assertEqual(self.state()["totals"], {
            "requests": 9, "failures": 1, "output_tokens": 1608,
            "decode_tokens": 1600, "decode_seconds": 16, "decode_tokens_per_second": 100,
        })
