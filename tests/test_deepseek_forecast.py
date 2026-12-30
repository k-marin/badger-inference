import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from badger_inference.adapters.deepseek_ahead import DraftRoutes
from badger_inference.adapters.deepseek_forecast import NextRouter


class ForecastTest(unittest.TestCase):
    def setUp(self):
        self.a, self.b = [NS(slot_of={1: 0}, _ahead={}, _views_current=lambda: True)
                          for _ in range(2)]
        self.layers = [NS(ffn=NS(experts=NS(slots=b))) for b in (self.a, self.b)]
        self.mx, self.dm = Mock(), Mock()
        self.dm.route.return_value = (np.array([[1, 2, 4], [1, 2, 3]]), None)
        self.key = id(self.b)

    def test_shadow_never_reads_or_changes_slots(self):
        router = NextRouter(self.layers, "shadow")
        for _ in range(20):
            router.predict(self.mx, self.dm, self.a, "hidden", "config", "actual")
            self.assertEqual(router.pending[self.key], 2)
            self.assertEqual(router.offer(self.key), [])
            router.observe(self.b, [1, 2], {})
        router.predict(self.mx, self.dm, self.b, None, None, None)
        self.assertEqual((router.matches, router.attempts), (20, 20))
        self.dm.route.assert_called_with(self.layers[1].ffn, "hidden", "config")
        self.assertEqual(self.b.slot_of, {1: 0})
        self.assertFalse(router.pending)

    def test_bad_layer_pauses_and_retries(self):
        router = NextRouter(self.layers, "auto")
        for _ in range(77):
            router.predict(self.mx, self.dm, self.a, None, None, None)
            self.assertFalse(router.offer(self.key))
            router.observe(self.b, [3], {})
        self.assertEqual((router.skipped, router.attempts), (64, 13))
        with self.assertRaises(ValueError):
            NextRouter(self.layers, "invalid")

    def test_staging_only_releases_real_demand(self):
        with patch.dict(os.environ, BADGER_DEEPSEEK_SUFFIX="0", BADGER_DEEPSEEK_DRAFT_ROWS="1"):
            ahead = DraftRoutes([self.a, self.b])
        self.addCleanup(ahead.pool.shutdown)
        self.addCleanup(ahead.finish)
        router = ahead.router = NextRouter(self.layers, "auto")
        views = [np.zeros((6, 2), dtype=np.uint8)]

        def read(reader, specs, dest, jobs):
            self.assertEqual(jobs, [(2, 0)])
            dest[0][0] = 7

        with patch("badger_inference.adapters.deepseek_overlap.spans", return_value=([], views)), \
                patch("badger_inference.muse_io.read_rows", side_effect=read):
            for i in range(14):
                ahead.begin([], i, [4])
                router.predict(self.mx, self.dm, self.a, None, None, None)
                ahead.observe(self.a, [], [1], None)
                ready = ahead.observe(self.b, [], [2] if i < 13 else [4], None)
                if i == 12:
                    self.assertEqual(ready[2][0].tolist(), [[7, 7]])
                else:
                    self.assertFalse(ready)
        self.assertEqual((router.reads, router.useful), (2, 1))
        self.assertEqual(self.b.slot_of, {1: 0})
        self.assertFalse(ahead.pipeline)

    def test_native_transfer_is_bounded_and_exact(self):
        from badger_inference.muse_io import load_reader, copy_expert
        with patch.dict(os.environ, BADGER_DEEPSEEK_PARALLEL_COPY="1"):
            reader = load_reader()
        if not getattr(reader, "copy_expert", None):
            self.skipTest("requires built native reader")
        views = [np.zeros((3, n), dtype=np.uint8) for n in [1048583, 77, 503, 127, 31, 3]]
        parts = [np.full_like(v[:1], i+1) for i, v in enumerate(views)]
        copy_expert(reader.copy_expert, views, 1, parts)
        for view, part in zip(views, parts):
            np.testing.assert_array_equal(view[1:2], part)
            self.assertFalse(view[0].any() or view[2].any())
        for slot, bad in [(3, parts), (-1, parts), (0, parts[:5]),
                          (0, [views[0][:1], *parts[1:]]), (0, parts[::-1])]:
            with self.assertRaises(ValueError):
                copy_expert(reader.copy_expert, views, slot, bad)
