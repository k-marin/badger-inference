"""V4.1 warm capacity limits and independent restore handles."""
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from badger_inference.adapters import deepseek_cache as cache
from badger_inference.adapters.deepseek_prefix import reopen


class Capacity(unittest.TestCase):
    def configure(self, value):
        banks = [NS(capacity=n, expert_bytes=18800640, _badger_verified=0,
                    _ahead={}, slot_of={}) for n in cache.capacities(100)]
        for b in banks:
            b._resize = lambda n, bank=b: setattr(bank, "capacity", n)
        store = NS(vendor=NS(_moe_offload_slots=banks))
        with patch.dict(os.environ, BADGER_DEEPSEEK_ELASTIC="1",
                        BADGER_DEEPSEEK_WARM_ROWS=str(value)):
            cache.configure_elastic(store, banks, 110*10**9)
        return store, banks

    def test_expert_growth_goal(self):
        mx = Mock()
        mx.get_active_memory.return_value = 94*10**9
        mx.get_peak_memory.return_value = 116*10**9
        with patch.dict(os.environ, BADGER_DEEPSEEK_EXPERT_GB="96"):
            store, banks = self.configure(10)
        initial, _ = store.decode_slots
        store.decode_slots = initial, 123*10**9
        cache.adjust(mx, store, Mock(), decode=True)
        self.assertEqual(sum(b.capacity for b in banks), 127*40)
        cache.adjust(mx, store, Mock(), decode=False)
        self.assertEqual(tuple(b.capacity for b in banks), initial)
        with patch.dict(os.environ, BADGER_DEEPSEEK_EXPERT_GB="110"):
            with self.assertRaises(ValueError):
                self.configure(10)

    def test_route_age_only_changes_decay(self):
        for ticks in (1, 2, 4, 5, 8):
            with patch.dict(os.environ, BADGER_DEEPSEEK_ROUTE_AGE=str(ticks)):
                store, banks = self.configure(10)
                self.assertEqual([b._badger_age_extra for b in banks], [ticks-1]*40)
                self.assertEqual([b.capacity for b in banks], cache.capacities(100))
        with patch.dict(os.environ, BADGER_DEEPSEEK_ROUTE_AGE="0"):
            with self.assertRaises(ValueError):
                self.configure(10)

    def test_expansion_respects_user_limit_and_headroom(self):
        mx = Mock()
        for active, target in [(94, 4400), (102, 4040), (104, 4000)]:
            store, banks = self.configure(10)
            mx.get_active_memory.return_value = active*10**9
            mx.get_peak_memory.return_value = 105*10**9
            cache.adjust(mx, store, Mock(), decode=True)
            self.assertEqual(sum(b.capacity for b in banks), target)
            cache.adjust(mx, store, Mock(), decode=False)
            self.assertEqual([b.capacity for b in banks], cache.capacities(100))

    def test_learned_layout_preserves_budget(self):
        initial = tuple(cache.capacities(100))
        current = tuple(cache.capacities(110))
        uniform = [dict.fromkeys(range(384), 1) for _ in current]
        self.assertEqual(cache.learned_layout(current, initial, uniform), current)
        uniform[0] = dict.fromkeys(range(384), 20)
        target = cache.learned_layout(current, initial, uniform)
        self.assertEqual(sum(target), 4400)
        self.assertTrue(all(n >= floor for n, floor in zip(target, initial)))
        self.assertGreater(target[0], current[0])
        self.assertLessEqual(target[0], 184)

    def test_learning_requires_complete_idle_banks_and_headroom(self):
        with patch.dict(os.environ, BADGER_DEEPSEEK_LEARN_SLOTS="1"):
            store, banks = self.configure(10)
        mx, log = Mock(), Mock()
        mx.get_active_memory.return_value = 94*10**9
        mx.get_peak_memory.return_value = 106*10**9
        cache.adjust(mx, store, log, decode=True)
        mx.synchronize.reset_mock()
        changes = []
        def resize(bank,n):
            bank.capacity = n
            changes.append(sum(b.capacity for b in banks))
        for i,b in enumerate(banks):
            b._route_counts.update(dict.fromkeys(range(384), 1 if i else 20))
            b._route_groups = 256
            b._resize = lambda n, bank=b: resize(bank,n)
        banks[1]._route_groups = 255
        cache.adjust(mx, store, log, decode=True)
        banks[1]._route_groups = 256
        banks[1]._ahead = {2: True}
        cache.adjust(mx, store, log, decode=True)
        banks[1]._ahead = {}
        mx.get_active_memory.return_value = 105*10**9
        cache.adjust(mx, store, log, decode=True)
        mx.synchronize.assert_not_called()
        mx.get_active_memory.return_value = 102*10**9
        cache.adjust(mx, store, log, decode=True)
        self.assertEqual(max(changes), 4400)
        self.assertLess(min(changes), 4400)
        self.assertEqual(changes[-1], 4400)
        self.assertEqual(tuple(b.capacity for b in banks), store.learned_slots)
        cache.adjust(mx, store, log, decode=True)
        mx.synchronize.assert_called_once()
        cache.adjust(mx, store, log, decode=False)
        mx.get_active_memory.return_value = 94*10**9
        cache.adjust(mx, store, log, decode=True)
        self.assertEqual(tuple(b.capacity for b in banks), store.learned_slots)

    def test_pressure_relearns_after_a_change_in_workload(self):
        with patch.dict(os.environ, BADGER_DEEPSEEK_PRESSURE="1"):
            store, banks = self.configure(10)
        mx, log = Mock(), Mock()
        mx.get_active_memory.return_value = 94*10**9
        mx.get_peak_memory.return_value = 106*10**9
        cache.adjust(mx, store, log, decode=True)
        before = tuple(b.capacity for b in banks)
        for order in (range(40), reversed(range(40))):
            for bank, n in zip(banks, order):
                bank._pressure.groups = 200
                bank._pressure.returns = n
            banks[0]._ahead = {1: True}
            cache.adjust(mx, store, log, decode=True)
            self.assertEqual(banks[0]._pressure.groups, 200)
            banks[0]._ahead = {}
            cache.adjust(mx, store, log, decode=True)
            after = tuple(b.capacity for b in banks)
            self.assertNotEqual(after, before)
            self.assertEqual(sum(after), 4400)
            self.assertTrue(all(not b._pressure.groups for b in banks))
            before = after

    def test_invalid(self):
        for value in ["unknown", 0, 13, -1]:
            with self.assertRaises(ValueError):
                self.configure(value)


class Views(unittest.TestCase):
    def test_independent_state_lists_without_growth_registries(self):
        x = np.array([[3, 4]])
        saved = [NS(state=([x] + [None]*6, None, None), has_pending=lambda: False)]
        first = reopen(saved, lambda: [NS()])
        second = reopen(saved, lambda: [NS()])
        self.assertIsNot(first[0].state[0][0], x)
        self.assertTrue(np.shares_memory(first[0].state[0][0], x))
        first[0].state[0][0] = None
        self.assertIsNotNone(second[0].state[0][0])
        saved[0]._ds41_buffers = {1: object()}
        self.assertIsNone(reopen(saved, lambda: [NS()]))
        saved[0]._ds41_buffers = {}
        saved[0].has_pending = lambda: True
        self.assertIsNone(reopen(saved, lambda: [NS()]))



class IdleResidency(unittest.TestCase):
    def test_deadline_and_missed_poll(self):
        mx, log = Mock(), Mock()
        hold = cache.IdleResidency("3")
        hold.poll(mx, 1, log)
        hold.arm(10)
        for now in (10.1, 11, 11.5, 12, 13, 14):
            hold.poll(mx, now, log)
        self.assertEqual(mx.eval.call_count, 2)
        hold.arm(20)
        hold.poll(mx, 22, log)
        hold.poll(mx, 22.5, log)
        self.assertEqual(mx.eval.call_count, 2)
        hold.arm(30)
        hold.poll(mx, 31, log)
        self.assertEqual(mx.eval.call_count, 3)

    def test_disabled_and_error(self):
        mx, log = Mock(), Mock()
        hold = cache.IdleResidency("0")
        hold.arm(1)
        hold.poll(mx, 2, log)
        mx.eval.assert_not_called()
        for value in ("-1", "bad", "121"):
            with self.assertRaises(ValueError):
                cache.IdleResidency(value)
        hold = cache.IdleResidency("10")
        mx.eval.side_effect = RuntimeError("unavailable")
        hold.arm(1)
        hold.poll(mx, 2, log)
        hold.arm(3)
        hold.poll(mx, 4, log)
        mx.eval.assert_called_once()
        log.assert_called_once()
