from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
from threading import Event
import numpy as np

from badger_inference.adapters.deepseek_ahead import DraftRoutes
from badger_inference.adapters.deepseek_overlap import fill


class DirectSlots(TestCase):
    def setUp(self):
        self.source = NS(slot_of={})
        bank = self.bank = NS(slot_of={1: 0, 2: 1, 3: 2}, free=[], hits=0, misses=0,
                              fetched_bytes=0, expert_bytes=12, _ahead={}, _views_current=lambda: True)
        bank._victim = lambda protected: next((i for i in bank.slot_of if i not in protected), None)
        self.views = [np.zeros((3, 2), dtype=np.uint8) for _ in range(6)]
        with patch.dict('os.environ', BADGER_DEEPSEEK_ZERO_COPY='1', BADGER_DEEPSEEK_SUFFIX='0'):
            self.ahead = DraftRoutes([self.source, bank])
        self.addCleanup(self.ahead.pool.shutdown)
        self.addCleanup(self.ahead.finish)
        self.ahead.begin([], 1, [2])
        self.ahead.history[id(bank), self.ahead.block] = (7,)
        self.ahead.direct.requested.add(id(bank))
        self.ahead.direct.after_fence(bank, {2, 3}, self.views, None, None)
        parts = patch('badger_inference.adapters.deepseek_overlap.spans', return_value=([], self.views))
        parts.start()
        self.addCleanup(parts.stop)

    def read(self, reader, specs, views, jobs):
        for row, slot in jobs:
            for view in views:
                view[slot] = row

    def schedule(self):
        self.ahead.observe(self.source, [], [], None)
        self.assertFalse(self.bank.free)
        self.assertNotIn(7, self.bank.slot_of)

    def route(self, ids):
        def launch(signed):
            self.assertFalse(set(ids).difference([2, 3]).intersection(self.bank.slot_of))
        return fill(self.bank, ids, list(dict.fromkeys(ids)), launch, lambda: None, None, self.fail)

    def test_direct_second_miss_and_repeated_ids(self):
        with patch('badger_inference.muse_io.read_rows', side_effect=self.read) as read:
            self.schedule()
            indices = self.route([8, 7, 7, 2])
            self.assertEqual(indices, [2, 0, 0, 1])
            self.assertEqual([call.args[-1] for call in read.call_args_list], [[(7, 0)], [(8, 2)]])
            self.assertEqual(self.ahead.direct.saved, 12)
            for view in self.views:
                self.assertEqual(view[:, 0].tolist(), [7, 0, 8])
            self.assertFalse(self.bank.free)

    def test_wrong_prediction_never_published(self):
        with patch('badger_inference.muse_io.read_rows', side_effect=self.read):
            self.schedule()
            self.route([9, 2])
            self.assertNotIn(7, self.bank.slot_of)
            self.assertEqual(self.ahead.direct.installed, 0)
            self.assertEqual(self.views[0][self.bank.slot_of[9], 0], 9)
            self.assertIn(2, self.bank.slot_of)

    def test_failed_forecast_reloads_all_six(self):
        def read(reader, specs, views, jobs):
            if not self.bank.free and 3 in self.bank.slot_of and not self.ahead.failed:
                views[0][0] = 55
                raise OSError("short read")
            self.read(reader, specs, views, jobs)
        with patch('badger_inference.muse_io.read_rows', side_effect=read):
            self.schedule()
            self.route([7])
            self.assertEqual(self.ahead.failed, 1)
            self.assertTrue(all(view[0, 0] == 7 for view in self.views))
            self.assertEqual(self.ahead.direct.saved, 0)

    def test_finish_drains_before_returning_spare(self):
        entered, release = Event(), Event()
        def blocked(*args):
            entered.set()
            release.wait(2)
            self.assertEqual(self.bank.free, [])
        with patch('badger_inference.muse_io.read_rows', side_effect=blocked):
            self.schedule()
            self.assertTrue(entered.wait(2))
            release.set()
            self.ahead.finish()
            self.assertEqual(self.bank.free, [0])
            self.assertFalse(self.ahead.direct.spares)

    def test_replaced_or_mapped_spare_is_ineligible(self):
        direct = self.ahead.direct
        self.assertIsNone(direct.lease(self.bank, [v.copy() for v in self.views]))
        direct.after_fence(self.bank, set(), self.views, None, None)
        self.bank.slot_of[5] = 0
        self.assertIsNone(direct.lease(self.bank, self.views))

    def test_inactive_layer_reclaims_spare(self):
        with patch('badger_inference.muse_io.read_rows', side_effect=self.read):
            self.schedule()
            self.route([7])
            self.assertEqual(len(self.bank.free), 1)
            self.route([9])
            self.assertEqual(len(self.bank.slot_of), 3)
            self.assertEqual(self.bank.free, [])
            self.assertEqual(self.ahead.direct.evictions, 2)

    def test_no_eviction_before_fence_and_protected_bank(self):
        with patch('badger_inference.muse_io.read_rows', side_effect=self.read):
            self.schedule()
            def fence():
                self.assertEqual(set(self.bank.slot_of), {2, 3})
                self.assertEqual(self.bank.free, [])
            fill(self.bank, [7, 2, 3], [7, 2, 3], lambda _: None, fence, None, self.fail)
            self.assertEqual(set(self.bank.slot_of), {2, 3, 7})
            self.assertEqual(self.bank.free, [])

    def test_submission_failure_releases_reservation(self):
        with patch.object(self.ahead.pool, 'submit', side_effect=RuntimeError("stopped")):
            with self.assertRaises(RuntimeError):
                self.schedule()
        self.assertEqual(self.bank.free, [0])
        self.assertFalse(self.ahead.pipeline)
