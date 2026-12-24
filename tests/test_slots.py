"""Exercise the disk reader and cache policy without a model or GPU."""
from concurrent.futures import Future, ThreadPoolExecutor
from tempfile import TemporaryFile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from badger_inference import slots
from badger_inference.checkpoint import KEYS


class MemoryBank:
    copy = slots.Bank.copy

    def __init__(self, specs, n, op, source=None, positions=(), prefix=None):
        self.n = n
        self.op = self
        self.views = [np.zeros((n, 4), dtype=np.uint8) for _ in specs]
        offset = prefix.n if prefix else 0
        if prefix:
            self.copy(prefix, [(i, i) for i in range(offset)])
        self.copy(source, list(enumerate(positions, start=offset)))


class SlotTests(TestCase):
    def setUp(self):
        self.file = TemporaryFile()
        self.addCleanup(self.file.close)
        index = {}
        for j, k in enumerate(KEYS):
            index[k] = (self.file.fileno(), self.file.tell(), 32, "U8", (8, 2, 2))
            for n in range(8):
                self.file.write(bytes([10 * j + n]) * 4)
        self.file.flush()
        pool = ThreadPoolExecutor(6)
        self.addCleanup(pool.shutdown)
        self.enterContext(patch.object(slots, "Bank", MemoryBank))
        store = SimpleNamespace(index=index, layouts={"": (8,)})
        self.s = slots.Slots(store, "", lambda: None, pool)

    def route(self, ids, cap=4, compact=False):
        bank, ix = self.s.prepare(ids, ids, cap, compact)
        if compact:
            self.assertEqual(ix, list(range(len(ids))))
            self.assertEqual(bank.n, len(ids))
        for pos, i in zip(ix, ids):
            for j, v in enumerate(bank.views):
                self.assertEqual(v[pos].tobytes(), bytes([10*j + i]) * 4)

    def test_hits_and_replacement(self):
        self.route([1, 2, 4, 5])
        with patch.object(self.s, "read", side_effect=AssertionError):
            self.route([2, 1])
        self.route([3, 1, 5])
        self.assertEqual(list(self.s.cache), [2, 3, 1, 5])
        self.route([5, 2, 3, 1], compact=True)
        self.route([1, 2, 3, 4, 5, 6], compact=True)
        self.assertEqual(list(self.s.cache), [3, 4, 5, 6])
        self.s.resize(2)
        self.route([6, 5], cap=2)
        self.s.resize(0)
        self.route([2, 5], cap=0)
        self.assertFalse(self.s.cache)

    def test_failed_io_invalidates_cache(self):
        self.route([2, 4])
        self.file.truncate(12)
        with self.assertRaises(OSError):
            self.route([2, 5])
        self.assertEqual(self.s.capacity, 0)
        self.assertFalse(self.s.cache)

    def test_bad_requests_and_views(self):
        for ids in ([-1], [8], []):
            with self.assertRaises(ValueError):
                self.route(ids)
        for view in [np.zeros(2, dtype="u1"), np.zeros(8, dtype="u1")[::2],
                     np.frombuffer(b"test", dtype="u1")]:
            with self.assertRaises(ValueError):
                slots.fill(view, self.file.fileno(), 0, 4)

    def test_predict_keeps_soon_needed_rows(self):
        self.route([1, 2, 3, 4])
        self.s.predict([1, 2])
        self.s.predict([3, 4])
        self.s.predict()
        self.route([5])
        self.assertTrue({1, 2}.issubset(self.s.cache))
        self.s.predict([6, 7])
        self.assertFalse(self.s.prior)
        for _ in range(25):
            self.s.predict([1, 2])
        self.assertEqual(len(self.s.recent), 20)

    def test_short_prompt_preserves_warm_slots(self):
        self.route([1, 2, 3, 4])
        original = list(self.s.cache.items())
        for ids in ([6, 1], [1, 4, 5, 6, 7]):
            bank, ix = self.s.prepare(ids, ids, 4, True, preserve=True)
            self.assertEqual(list(self.s.cache.items()), original)
            for i, pos in zip(ids, ix):
                self.assertEqual(bank.views[0][pos].tobytes(), bytes([i]) * 4)
        with patch.object(self.s, "read", side_effect=AssertionError):
            self.route([1, 2, 3, 4])

    def test_frequency_protects_hot_but_never_replaces_current_route(self):
        self.route([1, 2, 3, 4])
        priority = np.array([0, 100, 2, 0, 1, 0, 0, 0])
        ids = [3, 5, 6]
        bank, ix = self.s.prepare(ids, ids, 4, False, priority=priority)
        self.assertEqual(set(self.s.cache), {1, 3, 5, 6})
        self.assertEqual([int(bank.views[0][i, 0]) for i in ix], ids)

    def test_routing_history_switches_between_answers(self):
        self.s.multiple = True
        for block in ([1, 2], [4, 5]):
            self.s.predict()
            for _ in range(54):
                self.s.predict(block)
        self.s.predict()
        self.assertTrue(self.s.predict([1, 2]))
        self.assertEqual(len(self.s.prior), 48)
        self.assertEqual(self.s.prior[0], (1, 2))
        self.assertFalse(self.s.predict([6, 7]))
        for _ in range(10):
            self.s.predict()
            self.s.predict([5, 6])
        self.assertEqual(len(self.s.archive), 4)

    def simulated_reader(self, bank, jobs):
        for expert, slot in jobs:
            self.s.read(bank, expert, slot, range(len(KEYS)))

    def test_staged_prefix_and_tail(self):
        self.route([2, 7])
        self.s.reader = True
        seen = []

        def counted(bank, jobs):
            seen.extend(i for i, _ in jobs)
            self.simulated_reader(bank, jobs)

        self.s.read_many = counted
        ids = [1, 2, 3, 4, 5, 6, 7]
        staged = self.s.stage(ids[:5])
        bank, ix = self.s.prepare(ids, ids, 4, True, staged=staged)
        for j, view in enumerate(bank.views):
            self.assertEqual([int(view[i, 0]) for i in ix], [10*j + i for i in ids])
        self.assertEqual(seen, [1, 3, 4, 5, 6])
        self.assertIsNone(staged.bank)
        with self.assertRaises(ValueError):
            staged.take(self.s, ids)
        self.route([4, 5, 6, 7])

    def test_staged_prefix_validation_and_read_failure(self):
        self.route([1, 2])
        self.s.reader = True
        self.s.read_many = self.simulated_reader
        with self.assertRaises(ValueError):
            self.s.stage([2, 2])
        staged = self.s.stage([4, 3])
        with self.assertRaises(ValueError):
            staged.take(self.s, [3, 4])
        self.file.truncate(1)
        with self.assertRaises(OSError):
            self.s.stage([5, 6]).join()
        self.assertEqual(list(self.s.cache), [1, 2])

    def test_predicted_read_failure_does_not_skip_demand(self):
        from badger_inference.muse_io import Lookahead

        self.route([1, 2])
        self.s.reader = True
        self.s.read_many = self.simulated_reader
        ahead = self.s.ahead = Lookahead(self.s.pool, None)
        failed = Future()
        failed.set_exception(OSError("read failed"))
        ahead.pending = self.s, 3, failed
        self.route([3, 4])
        self.assertIsNone(ahead.pending)
