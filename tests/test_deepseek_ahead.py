from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from badger_inference.adapters.deepseek_ahead import NextLayer
from badger_inference.adapters.deepseek_overlap import fill


class Predict(unittest.TestCase):
    def setUp(self):
        self.a = NS(slot_of={1: 0})
        self.b = NS(slot_of={3: 1}, free=[0], _ahead={}, hits=0, misses=0, fetched_bytes=0,
                    expert_bytes=24, _views_current=lambda: True)
        self.ahead = NextLayer([self.a, self.b])
        self.addCleanup(self.ahead.pool.shutdown)
        self.addCleanup(self.ahead.finish)
        self.live = [np.zeros((2, 4), dtype=np.uint8) for _ in range(6)]
        layouts = patch("badger_inference.adapters.deepseek_overlap.spans",
                        return_value=([], self.live))
        layouts.start()
        self.addCleanup(layouts.stop)
        self.ahead.observe(self.a, [1], [1], None)
        self.ahead.observe(self.b, [3, 4], [3, 4], None)

    def plan(self):
        self.ahead.observe(self.a, [1], [1], None)
        self.assertEqual(self.ahead.scheduled, 1)

    def test_predict_disjoint_until_fence(self):
        def read(reader, specs, views, jobs):
            self.assertEqual(jobs, [(4, 0)])
            for i, view in enumerate(views):
                self.assertFalse(np.shares_memory(view, self.live[i]))
                view[:] = 9

        with patch("badger_inference.muse_io.read_rows", side_effect=read) as io:
            self.plan()
            fence = Mock(side_effect=lambda: self.assertTrue(all(not v.any() for v in self.live)))
            result = fill(self.b, [4, 3, 4], [4, 3], Mock(), fence, None, self.fail)
            self.assertEqual(result, [0, 1, 0])
            self.assertEqual(io.call_count, 1)
            self.assertEqual(self.ahead.used, 1)
            self.assertTrue(all((v[0] == 9).all() and not v[1].any() for v in self.live))
            self.assertEqual(self.b.fetched_bytes, 24)
            fence.assert_called_once()

    def test_wrong_or_failed_prediction_falls_back(self):
        for requested in (4, 7):
            with self.subTest(row=requested):
                self.b.free = [0]
                self.b.slot_of = {3: 1}
                with patch("badger_inference.muse_io.read_rows", side_effect=OSError()):
                    self.ahead.observe(self.a, [1], [1], None)
                    self.ahead.pending[2].exception()
                with patch("badger_inference.muse_io.read_rows") as io:
                    fill(self.b, [requested], [requested], Mock(), Mock(), None, self.fail)
                    self.assertEqual(io.call_args.args[-1], [(requested, 0)])
                self.assertEqual(self.ahead.used, 0)

    def test_cancel_does_not_install(self):
        with patch("badger_inference.muse_io.read_rows"):
            self.plan()
            self.ahead.finish()
        self.assertIsNone(self.ahead.pending)
        self.assertIsNone(self.ahead.previous)
        self.assertNotIn(4, self.b.slot_of)
