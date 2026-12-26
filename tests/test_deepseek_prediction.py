from types import SimpleNamespace as NS
from unittest import TestCase, mock

import numpy as np

from badger_inference.adapters.deepseek_ahead import DraftRoutes, SuffixRoutes
from badger_inference.adapters.deepseek_cache import MissWindow, pressure_layout, capacities
from examples.replay_deepseek_routes import replay


class PredictionTests(TestCase):
    def setUp(self):
        self.a, self.b = [NS(slot_of={}, _ahead={}, _views_current=lambda: True)
                          for _ in range(2)]

    def test_changed_context_and_draft_width(self):
        with mock.patch.dict("os.environ", BADGER_DEEPSEEK_SUFFIX="1",
                             BADGER_DEEPSEEK_DRAFT_ROWS="2"):
            r = DraftRoutes([self.a, self.b])
        self.addCleanup(r.pool.shutdown)
        self.addCleanup(r.finish)
        r.begin([9, *range(7)], 7, [])
        r.observe(self.a, list(range(6)), list(range(6)), None)
        r.observe(self.b, list(range(6, 12)), list(range(6, 12)), None)
        r.finish()
        self.b.slot_of[6] = 0
        r.begin([10, *range(7)], 7, [20])
        views = [np.zeros((10, 2), dtype=np.uint8)]
        with mock.patch("badger_inference.adapters.deepseek_overlap.spans", return_value=([], views)), \
                mock.patch("badger_inference.muse_io.read_rows") as read:
            r.observe(self.a, list(range(12)), list(range(12)), None)
            ready = r.observe(self.b, list(range(8, 20)), list(range(8, 20)), None)
            self.assertEqual(read.call_args.args[-1], [(7, 0), (8, 1)])
            self.assertEqual(list(ready), [8])
            self.assertEqual((r.partial_sent, r.partial_hits), (2, 1))
            self.assertFalse(r.partial)
            self.assertEqual(self.b.slot_of, {6: 0})

    def test_stale_exact_block_cancels_prediction(self):
        with mock.patch.dict("os.environ", BADGER_DEEPSEEK_SUFFIX="1"):
            r = DraftRoutes([self.a, self.b])
        self.addCleanup(r.pool.shutdown)
        self.addCleanup(r.finish)
        r.begin([], 1, [])
        for bank in (self.a, self.b):
            r.observe(bank, list(range(6)), list(range(6)), None)
        r.begin([], 1, [])
        r.observe(self.a, list(range(6, 12)), list(range(6, 12)), None)
        self.assertEqual(r.rejected, 1)
        self.assertFalse(r.pipeline)

    def test_wrong_path_width_and_bounds(self):
        r = SuffixRoutes([self.a, self.b], limit=2)
        for _ in range(2):
            r.begin([], 1, [])
            r.observe(self.a, range(6))
            r.observe(self.b, range(6))
        r.begin([], 1, [])
        r.observe(self.a, range(2, 8))
        self.assertFalse(r.predict(self.b))
        r.observe(self.a, range(5))
        self.assertFalse(r.predict(self.b))
        r.begin([], 5, [6, 7])
        self.assertEqual(len(r.paths), 2)
        r.feedback(128, 60)
        self.assertEqual(r.threshold, 6)
        r.feedback(128, 125)
        self.assertEqual(r.threshold, 5)

    def test_repeat_misses_and_bounds(self):
        w = MissWindow()
        for i in range(17):
            w.evict(i)
        w.observe([0, 1])
        w.observe([1])
        self.assertEqual((w.misses, w.returns), (3, 1))
        self.assertEqual(len(w.ghost), 15)
        for _ in range(510):
            w.observe([])
        self.assertEqual(w.groups, 256)

    def test_pressure_preserves_floor_and_budget(self):
        base = capacities(110)
        floor = capacities(100)
        windows = [NS(groups=191, returns=i) for i in range(40)]
        self.assertEqual(pressure_layout(base, floor, windows), tuple(base))
        for w in windows:
            w.groups = 192
        target = pressure_layout(base, floor, windows)
        self.assertEqual(sum(target), 4400)
        self.assertTrue(all(f <= n <= 184 for f, n in zip(floor, target)))
        self.assertEqual(sum(max(0, b-a) for a, b in zip(base, target)), 32)

    def test_replay_uses_only_observed_returns(self):
        w = MissWindow()
        self.assertEqual(replay([[1], [2], [1]], 1, 1, 16, 3, 0, w), 3)
        self.assertEqual((w.returns, w.groups), (1, 3))

    def test_logical_traffic_counts_unused_reads_once(self):
        from examples.report_deepseek_experts import profiles, ROW_BYTES
        log = ("V4.1 profile | first 1.1s | 5 after first in 1.0000s | 5.00 t/s | 12 reads | 80 hits\n"
               "Expert prefetch | scheduled 7 | used 5 | extra 2\n"
               "Expert suffix | sent 4 | matched 3 | gated 1 | threshold 6\n")
        result, = profiles(log)
        self.assertEqual(result["scheduled_MB_token"], 14 * ROW_BYTES / 5 / 1e6)
        self.assertEqual(result["required_MB_token"], 12 * ROW_BYTES / 5 / 1e6)
        self.assertEqual(result["suffix_matched"], 3)
