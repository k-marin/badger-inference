"""Muse-specific tests that run without loading a checkpoint or Metal."""
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryFile
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from badger_inference.budget import apportion
from badger_inference.muse_draft import Draft, rollback
from badger_inference.muse_io import Lookahead, load_reader, read_rows


class DraftTests(TestCase):
    def test_proposals(self):
        d = Draft([1, 2, 3, 4, 5, 99, 1, 2, 3], 6, {99})
        self.assertEqual(d.propose(6), [4, 5])
        self.assertEqual(d.propose(1), [4])
        self.assertEqual(d.propose(0), [])
        self.assertEqual(d.accept([4, 5], [4, 6, 7]), 1)
        self.assertEqual(d.accept([4, 5], [2, 5, 6]), 0)
        self.assertEqual(d.propose(6), [])
        self.assertEqual((d.accepted, d.proposed), (1, 4))
        with self.assertRaises(ValueError):
            d.accept([4], [4])

    def test_longest_match(self):
        d = Draft([0, 1, 2, 3, 4, 1, 2, 3, 8, 0, 1, 2, 3], 1, set())
        self.assertEqual(d.propose(6), [4])

    def test_trim_every_layer(self):
        class Cache:
            offset = 42

            def trim(self, n):
                self.offset -= n
                return n

        layers = [Cache(), Cache()]
        rollback(layers, 35, 7, 3)
        self.assertEqual([x.offset for x in layers], [38, 38])
        with self.assertRaises(ValueError):
            rollback(layers, 38, 7, 1)
        with self.assertRaises(ValueError):
            rollback(layers, 35, 3, 0)

    def test_budget(self):
        self.assertEqual(apportion(10, 64, [0, 32]), [10, 10])
        self.assertEqual(apportion(2, 64, [10, 32]), [2, 2])
        for cap in range(8, 65):
            sizes = apportion(cap, 64, [12, 22, 38, 64])
            self.assertTrue(all(8 <= n <= 64 for n in sizes))
            self.assertLessEqual(sum(sizes), cap * len(sizes))
        self.assertGreater(apportion(20, 64, [12, 36])[1], 20)


class ReadTests(TestCase):
    def setUp(self):
        self.file = TemporaryFile()
        self.addCleanup(self.file.close)
        self.file.write(bytes(range(48)))
        self.file.flush()
        self.specs = [(self.file.fileno(), 0, 48, "U8", (12, 4))]
        self.view = np.zeros((2, 4), np.uint8)

    def test_bounds_before_native_call(self):
        for jobs in ([], [(1, 0), (2, 0)], [(12, 0)], [(2, -1)]):
            with self.assertRaises((ValueError, IndexError)):
                read_rows(None, self.specs, [self.view], jobs)
        with self.assertRaises(ValueError):
            read_rows(None, self.specs, [self.view.T], [(1, 0)])

    def test_native_and_predictions(self):
        reader = load_reader()
        if reader is None:
            self.skipTest("Build native/muse first")
        read_rows(reader, self.specs, [self.view], [(8, 1), (0, 0)])
        self.assertEqual(self.view.tolist(), [[0, 1, 2, 3], [32, 33, 34, 35]])
        page = SimpleNamespace(specs=self.specs, bank=SimpleNamespace(views=[self.view]),
                               capacity=2, cache={11: 1})
        with ThreadPoolExecutor(1) as pool:
            ahead = Lookahead(pool, reader)
            ahead.submit(page, np.arange(12))
            self.assertEqual(ahead.finish(page, [10])[1][0].tolist(), [[40, 41, 42, 43]])
            ahead.submit(page, np.arange(12))
            self.assertIsNone(ahead.finish(page, [9]))
            self.assertEqual((ahead.scheduled, ahead.used), (2, 1))
            self.file.truncate(10)
            ahead.submit(page, np.arange(12))
            self.assertIsNone(ahead.finish(page, [10]))
            with self.assertRaises(OSError):
                read_rows(reader, self.specs, [self.view], [(10, 0)])


class GenerationTests(TestCase):
    def test_verify_and_resume(self):
        import sys
        from unittest.mock import patch
        from badger_inference.muse_draft import tokens

        class Cache:
            offset = 7

            def trim(self, amount):
                self.offset -= amount
                return amount

        class Prefix:
            ids = [1, 2, 3, 4, 5, 1, 2]
            kv = [Cache(), Cache()]

            def feed(self, seq):
                self.ids.extend(seq)
                for cache in self.kv:
                    cache.offset += len(seq)
                return np.eye(10)[9]

        def verify(x, cache, verify):
            self.assertTrue(verify)
            self.assertEqual(x.tolist(), [[3, 4, 5]])
            for layer in cache:
                layer.offset += x.shape[1]
            # Only the first proposal is correct. The final prediction is invalidated.
            return np.eye(10)[[[4, 6, 8]]]

        prefix = Prefix()
        with patch.dict(sys.modules, {"mlx": SimpleNamespace(core=np), "mlx.core": np}):
            out = list(tokens(verify, prefix, np.eye(10)[3], {9}, 4, 2, None))
        self.assertEqual(out, [3, 4, 6, 9])
        self.assertEqual(prefix.ids[-3:], [3, 4, 6])
        self.assertEqual([c.offset for c in prefix.kv], [len(prefix.ids)] * 2)
