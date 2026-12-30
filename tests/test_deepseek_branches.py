"""DeepSeek whole-state prefix reuse, descriptor ownership and profiling."""
import gc
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from badger_inference.adapters import deepseek_io
from badger_inference.adapters.deepseek_prefix import Boundaries
from tests.test_deepseek_cache import load_server


class Branches(unittest.TestCase):
    def setUp(self):
        with patch.dict(os.environ, BADGER_DEEPSEEK_BRANCHES="1"):
            self.prefix = load_server().prefix
            self.prefix.reset()
        self.prefix.kv[0].state = ([NS(nbytes=10)] + [None] * 6, None, None)

    def test_sibling_match_after_unrelated_miss_and_isolation(self):
        p = self.prefix
        for ids in [[4, 5], [4, 5, 6], [4, 5, 7]]:
            p.ids = ids
            p.save_deepseek()
        self.assertEqual(p.restore_deepseek([3, 4], 0, True), 0)
        self.assertEqual(p.restore_deepseek([4, 5, 6, 9], 0, True), 3)
        self.assertEqual(p.ids, [4, 5, 6])
        p.kv[0].state[0][0].nbytes = 3
        self.assertEqual(p.restore_deepseek([4, 5, 7, 9], 2, True), 3)
        self.assertEqual(p.restore_deepseek([4, 5, 6, 9], 2, True), 3)
        self.assertEqual(p.kv[0].state[0][0].nbytes, 10)
        self.assertEqual(p.restore_deepseek([4, 5, 6], 2, True), 2)
        self.assertEqual(p.restore_deepseek([4, 5], 1, True), 0)
        self.assertEqual(p.restore_deepseek([4, 5, 6, 9], 0, False), 0)
        self.assertEqual(p.restore_deepseek([4, 5, 6, 9], 0, True), 0)

    def test_lru_and_byte_budget(self):
        p = self.prefix
        b = Boundaries(20)
        b.add([1], p.kv, system=True)
        b.add([2], p.kv)
        b.add([2], p.kv)
        self.assertEqual(b.match([1, 0], 0)[0], (1,))
        b.add([3], p.kv)
        self.assertIsNone(b.match([2, 0], 0))
        self.assertIsNone(b.match([3, 0], 1))
        self.assertEqual(b.size, 20)
        b.add([4], None)
        self.assertEqual(len(b.entries), 2)
        small = Boundaries(9)
        small.add([3], p.kv)
        self.assertFalse(small.entries)

    def test_no_pending_or_reset_state(self):
        p = self.prefix
        p.ids = [1]
        p.kv[0].has_pending = lambda: True
        p.save_deepseek()
        self.assertEqual(p.branches.size, 0)
        p.kv[0].has_pending = lambda: False
        p.save_deepseek()
        p.reset()
        self.assertEqual(p.restore_deepseek([1, 2], 0, True), 0)


class Plan:
    pass


class DirectRead(unittest.TestCase):
    def test_isolated_descriptor_reuse_and_release(self):
        with tempfile.TemporaryDirectory() as temp:
            plan = Plan()
            plan.path = Path(temp)
            file = plan.path / "weights"
            file.write_bytes(b"abc")
            with file.open("rb") as stream, patch.dict(os.environ, BADGER_DEEPSEEK_NOCACHE="1"), \
                    patch.object(deepseek_io.fcntl, "F_NOCACHE", 48, create=True), \
                    patch.object(deepseek_io.fcntl, "fcntl") as set_flag:
                fd = stream.fileno()
                plan._fds = {file.name: fd}
                own = deepseek_io.reader_fd(plan, fd)
                self.assertNotEqual(fd, own)
                self.assertEqual(os.read(own, 1), b"a")
                self.assertEqual(stream.read(1), b"a")
                self.assertEqual(deepseek_io.reader_fd(plan, fd), own)
                set_flag.assert_called_once_with(own, 48, 1)
                del plan
                gc.collect()
                with self.assertRaises(OSError):
                    os.fstat(own)


class ContextChange(unittest.TestCase):
    def test_pricing_context_rewrite(self):
        from badger_inference.adapters.dsml import system_cuts
        self.assertEqual(system_cuts(3072, 3541), (3072,))
        self.assertEqual(system_cuts(3072, 7168), (3072, 7168))
        self.assertEqual(system_cuts(3072, 0), (0,))
        self.assertEqual(system_cuts(0, 7168), (7168,))
        b = Boundaries(30, early=3072)
        state = [NS(state=([NS(nbytes=10)], None, None))]
        ids = list(range(30448))
        for n in system_cuts(3072, 7168):
            b.add(ids[:n], state, system=True)
        for n in range(4):
            b.add(ids[:13063+n], state)
        edited = ids[:3396] + [99] * (23491-3396)
        self.assertEqual(len(b.match(edited, 0)[0]), 3072)
        b.add(edited[:5000], state, system=True)
        self.assertEqual(len(b.match(ids[:6000], 0)[0]), 3072)
        self.assertIsNone(b.match(edited, 5000))
        edited[3071] += 1
        self.assertIsNone(b.match(edited, 0))
