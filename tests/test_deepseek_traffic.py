"""Regression tests for V4.1 expert traffic and measurement boundaries."""

from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from badger_inference.adapters import deepseek_cache as cache, deepseek_v41 as v41


class Traffic(unittest.TestCase):
    def test_preserve_hits_and_keep_file_order(self):
        bank = NS(capacity=6, slot_of={0: 0, 1: 1, 2: 2, 3: 3}, _clock=9)
        ids = sorted(list(range(15)) + [0, 1, 2] * 20 + [5, 9, 12] * 10)
        groups = cache.prompt_groups(bank, ids)
        self.assertEqual(groups[0], [0, 1, 2, 3])
        self.assertEqual(groups[-1], [5, 9, 12])
        self.assertTrue(all(0 < len(group) <= 3 for group in groups[1:]))
        self.assertTrue(all(sorted(group) == group for group in groups))
        self.assertEqual(sorted(sum(groups, [])), list(range(15)))
        self.assertEqual(len(cache.prompt_groups(bank, ids, retain=False)[-1]), 6)

    def test_empty_cold_fitting_and_all_hits(self):
        bank = NS(capacity=4, slot_of={}, _clock=0)
        self.assertEqual(cache.prompt_groups(bank, []), [])
        ids = list(range(10))
        self.assertEqual(cache.prompt_groups(bank, ids),
                         cache.prompt_groups(bank, ids, retain=False))
        bank.slot_of = {0: 1, 1: 2, 2: 0}
        self.assertEqual(cache.prompt_groups(bank, [0, 1, 2, 3]), [[0, 1, 2], [3]])
        self.assertEqual(cache.prompt_groups(bank, [0, 0, 1]), [[0, 1]])

    def test_resize_never_overcommits_and_refuses_live_banks(self):
        class Bank:
            capacity, expert_bytes = 107, 100
            plan = NS(count=384)
            slot_of, _ahead = {}, {}

            def _resize(self, n):
                self.capacity = n
                totals.append(sum(b.capacity for b in banks))

        banks = [Bank() for _ in range(40)]
        totals = []
        model = NS(layers=[NS(ffn=NS(experts=NS(slots=b))) for b in banks])
        with patch.dict("os.environ", {"BADGER_DEEPSEEK_BALANCE": "1"}):
            banks[0].slot_of = {1: 0}
            cache.tune(Mock(), model)
            self.assertEqual(totals, [])
            banks[0].slot_of.clear()
            cache.tune(Mock(), model)
        self.assertEqual([b.capacity for b in banks], cache.capacities(107))
        self.assertEqual(max(totals), 4280)
        self.assertEqual(totals[-1], 4280)

    def test_measured_fit_can_reach_the_dspark_floor(self):
        model = NS(_config=NS(preserve_mtp=True))
        mx = Mock()
        mx.get_active_memory.return_value = 83_750_000_000
        row = 18_800_640
        for budget, expected in ((86_000_000_000, 86), (87_000_000_000, 90), (90_000_000_000, 94)):
            banks = [NS(capacity=86, expert_bytes=row, plan=NS(count=384),
                        slot_of={}, _ahead={}) for _ in range(40)]
            for bank in banks:
                bank._resize = lambda n, b=bank: setattr(b, "capacity", n)
            model.layers = [NS(ffn=NS(experts=NS(slots=b))) for b in banks]
            with patch.dict("os.environ", BADGER_DEEPSEEK_BALANCE="1",
                            BADGER_DEEPSEEK_FIT="1", BADGER_DEEPSEEK_HOT="1",
                            BADGER_DEEPSEEK_RETAIN="1", BADGER_DEEPSEEK_KEEP_DECODE="1"):
                cache.tune(mx, model, budget)
            layout = cache.capacities(expected) if expected >= 90 else [86] * 40
            self.assertEqual([b.capacity for b in banks], layout)
            self.assertEqual(all(hasattr(b, "_badger_verified") for b in banks), expected >= 90)
            self.assertLessEqual(mx.get_active_memory() + row * (sum(layout) - 40 * 86), budget)

    def test_sample_counts_nested_calls_once(self):
        bank = NS(misses=0, hits=0)

        def ensure(ids):
            bank.misses += 2
            bank.hits += 4
            return ids

        bank.ensure_ids = ensure
        bank.route = lambda ids: bank.ensure_ids(ids)
        profile = v41.ExpertProfile([bank])
        with patch.object(v41.time, "perf_counter", side_effect=[1, 3, 6, 8]):
            self.assertEqual(bank.route([1, 2, 3]), [1, 2, 3])
        self.assertEqual(profile.sample()[1:5], (2, 4, 3, 7))
        self.assertEqual(profile.sample()[1:5], (2, 4, 3, 7))
