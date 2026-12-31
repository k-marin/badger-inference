import unittest
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from badger_inference.adapters.flash_ssd import Pipeline, cold_expert
from badger_inference.adapters.flash_next import choose_plan
from badger_inference.planning import GB


class Target:
    specs = ()
    cache = {11: 0}


class Prefetch(unittest.TestCase):
    def setUp(self):
        self.pipeline = Pipeline(None)
        self.addCleanup(self.pipeline.close)
        self.target = Target()
        self.predict = lambda _: np.arange(11).reshape(1, 11)

    def submit(self):
        self.pipeline.offer(self.target, self.predict, None)
        self.pipeline.ane.submit(lambda: None).result(timeout=2)

    def test_private_buffer_only_for_confirmed_miss(self):
        data = [np.ones(4)]
        self.pipeline.stage = Mock(return_value=data)
        self.submit()
        self.assertEqual(self.pipeline.reserved(self.target), 10)
        row, loaded = self.pipeline.finish(self.target, [9, 10])
        self.assertIs(loaded, data)
        self.assertEqual(row, 10)
        self.assertEqual(self.target.cache, {11: 0})
        self.submit()
        self.pipeline.reserved(self.target)
        self.assertIsNone(self.pipeline.finish(self.target, [2, 3]))
        self.assertEqual(self.pipeline.stats["used"], 1)

    def test_late_gate_cannot_start_io(self):
        release = Event()
        self.addCleanup(release.set)
        self.pipeline.stage = Mock()
        self.pipeline.offer(self.target, lambda x: (release.wait(2), self.predict(x))[1], None)
        self.assertIsNone(self.pipeline.reserved(self.target))
        self.assertIsNone(self.pipeline.finish(self.target, [10]))
        release.set()
        self.pipeline.close()
        self.pipeline.stage.assert_not_called()

    def test_failed_read_returns_to_demand_path(self):
        self.pipeline.stage = Mock(side_effect=OSError("short read"))
        self.submit()
        self.assertEqual(self.pipeline.reserved(self.target), 10)
        self.assertIsNone(self.pipeline.finish(self.target, [10]))
        self.assertEqual(self.pipeline.stats["failed_reads"], 1)
        self.assertEqual(self.pipeline.stats["used"], 0)

    def test_no_io_when_all_predicted_experts_are_hot(self):
        self.assertIsNone(cold_expert(self.predict(None), {10}))

    def test_gate_failure_disables_new_forecasts(self):
        self.predict = Mock(side_effect=RuntimeError("ANE unavailable"))
        self.submit()
        self.assertTrue(self.pipeline.failed)
        self.assertIsNone(self.pipeline.reserved(self.target))
        self.assertIsNone(self.pipeline.finish(self.target, [3]))

    def test_feedback_pauses_only_the_unproductive_layer(self):
        for _ in range(6):
            self.pipeline.feedback(self.target, False)
        self.assertTrue(self.pipeline.enabled(Target()))
        for _ in range(24):
            self.assertFalse(self.pipeline.enabled(self.target))
        self.assertTrue(self.pipeline.enabled(self.target))

    def test_bounded_plan(self):
        store = SimpleNamespace(flash_ssd=True, base=65*GB, ple_bytes=57*GB, index={},
                                layouts={i: (512, 2560, 640, 5222400) for i in range(48)})
        profile = dict(input=114688, output=16384)
        plan = choose_plan(store, profile, "hybrid", 100, 100*GB)
        self.assertEqual(plan.mode, "flash-ssd")
        self.assertTrue(64 <= store.ssd_slots < 512)
        self.assertLessEqual(plan.resident, plan.usable)
        with self.assertRaises(MemoryError):
            choose_plan(store, profile, "auto", 20, 20*GB)
        with self.assertRaises(ValueError):
            choose_plan(store, profile, "resident", 100, 100*GB)
