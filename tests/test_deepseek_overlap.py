"""Overlap must preserve expert order, allow repeated IDs and fail closed."""

from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

from badger_inference.adapters import deepseek_cache as cache, deepseek_overlap as overlap


class Overlap(TestCase):
    def setUp(self):
        self.bank = NS(_views_current=lambda: True, _ahead={}, capacity=4,
                       slot_of={1: 0, 4: 1, 7: 2}, free=[3], hits=0, misses=0,
                       fetched_bytes=0, expert_bytes=11,
                       _victim=lambda protected: next(
                           k for k in self.bank.slot_of if k not in protected))
        self.events = []

    def run_load(self, reader):
        flat = [5, 4, 4, 8, 7, 5]
        with patch.object(overlap, "spans", return_value=([], [])), \
                patch("badger_inference.muse_io.read_rows", side_effect=reader):
            return overlap.fill(self.bank, flat, list(dict.fromkeys(flat)),
                                self.events.append, lambda: self.events.append("sync"),
                                None, self.fail)

    def test_batch_victims_use_vendor_rank_and_stable_order(self):
        from collections import Counter
        self.bank.free = []
        self.bank.slot_of = {1: 0, 4: 1, 7: 2, 9: 3}
        self.bank._hotness = Mock(side_effect=lambda i, decay: 0 if i in (1, 7) else 1)
        self.bank._victim = self.fail
        self.bank._route_groups = 255
        self.bank._route_counts = Counter()
        def read(reader,specs,views,jobs):
            self.assertEqual(jobs, [(5, 0), (8, 3)])
        vendor = NS(EVICTION_HALF_LIFE=64)
        with patch.dict("sys.modules", {"omlx.patches.deepseek_v41.moe_offload": vendor}):
            self.assertEqual(self.run_load(read), [0,1,1,3,2,0])
        self.assertEqual(self.bank._route_groups,256)
        self.assertEqual(self.bank._route_counts, {5:1,4:1,8:1,7:1})
        self.assertEqual(self.bank._hotness.call_count, 2)
        with patch.object(overlap, "spans", return_value=([], [])):
            overlap.fill(self.bank,[4],[4],self.fail,self.fail,None,lambda *args: [1])
        self.assertEqual(self.bank._route_counts[4], 1)

    def test_launch_before_read_and_protect_late_hits(self):
        def read(reader, specs, views, jobs):
            self.events.append("read")
            self.assertEqual(jobs, [(5, 3), (8, 0)])
            self.assertEqual(self.bank.slot_of, {4: 1, 7: 2})

        self.assertEqual(self.run_load(read), [3, 1, 1, 0, 2, 3])
        self.assertEqual(self.events, ["sync", [~3, 1, 1, ~0, 2, ~3], "read"])
        self.assertEqual((self.bank.hits, self.bank.misses, self.bank.fetched_bytes), (2, 2, 22))

    def test_read_error_drains_gpu_and_releases_all_destinations(self):
        with self.assertRaises(OSError):
            self.run_load(OSError("injected"))
        self.assertEqual(self.bank.slot_of, {4: 1, 7: 2})
        self.assertCountEqual(self.bank.free, [0, 3])
        self.assertEqual(self.bank.misses, 0)
        self.assertEqual(self.events[-1], "sync")

    def test_fallback_when_prefetch_or_view_change(self):
        for ahead, current in (({7: []}, True), ({}, False)):
            self.bank._ahead = ahead
            self.bank._views_current = lambda: current
            fn = Mock(return_value=[3])
            self.assertEqual(overlap.fill(self.bank, [5], [5], self.fail, self.fail,
                                          None, fn), [3])
            fn.assert_called_once_with([5], [5])

    def test_layout_rejects_noncontiguous_slabs(self):
        def slabs(prefix, proj, expert):
            return [NS(key=prefix + "." + proj + ".weight", fd=1, nbytes=4,
                       offset=expert*5)]

        bank = NS(prefix="test", plan=NS(slabs=slabs, count=384),
                  _views={"w1": {"weight": (None, None, None)}})
        self.assertIsNone(overlap.spans(bank))

    def test_preserves_decode_state_on_prefill_failure(self):
        b = self.bank
        score = b._score = Mock()
        b._badger_verified = 50
        b._uses = {7: (30, 1)}
        store = NS(vendor=NS(_moe_offload_slots=[b]))
        with self.assertRaises(OSError):
            with cache.protect_decode(store):
                groups = cache.prompt_groups(b, list(range(30)))
                self.assertEqual(groups[0], [1, 4, 7])
                self.assertEqual(sorted(sum(groups, [])), list(range(30)))
                self.assertTrue(all(len(g) <= b.capacity for g in groups))
                b._score([7])
                raise OSError("interrupted")
        score.assert_not_called()
        self.assertIs(b._score, score)
        self.assertFalse(b._badger_prefilling)
        self.assertEqual(b._uses, {7: (30, 1)})

    def test_no_growth_past_budget_or_eight_rows(self):
        self.assertEqual(cache.fit_average(96, 100, 1000, 1000), 96)
        self.assertEqual(cache.fit_average(96, 100, 1000, 4999), 96)
        self.assertEqual(cache.fit_average(96, 100, 1000, 9000), 98)
        self.assertEqual(cache.fit_average(96, 100, 1000, 99999), 104)
        self.assertEqual(cache.fit_average(125, 100, 1000, 99999), 128)

    def test_editor_high_water_reserve(self):
        from badger_inference.adapters.deepseek_v41 import fit_budget, GB

        budget = fit_budget(110*GB, 22528)
        self.assertEqual(budget, 95*GB)
        self.assertEqual(cache.fit_average(96, 18800640, 91280000000, budget), 100)
        self.assertEqual(fit_budget(110*GB, 8192), 98*GB)

    def test_unknown_metal_body_fails_closed(self):
        for source in ("", "slot slot"):
            with self.assertRaises(ValueError):
                overlap.swap(source, "slot", "dispatch")

    def test_resize_respects_headroom_and_pending_reads(self):
        mx = Mock()
        mx.get_active_memory.return_value = 94280000000
        mx.get_peak_memory.return_value = 106000000000
        banks = [NS(capacity=i, expert_bytes=18800640, _badger_verified=0, _ahead={}, slot_of={})
                 for i in cache.capacities(100)]
        for bank in banks:
            bank._resize = lambda size, b=bank: setattr(b, "capacity", size)
        store = NS(vendor=NS(_moe_offload_slots=banks))
        with patch.dict("os.environ", BADGER_DEEPSEEK_ELASTIC="1"):
            cache.configure_elastic(store, banks, 110*10**9)
        log = Mock()
        cache.adjust(mx, store, log, decode=True)
        self.assertEqual(sum(b.capacity for b in banks), 4480)
        cache.adjust(mx, store, log, decode=True)
        mx.synchronize.assert_called_once()
        banks[0]._ahead = {1: True}
        with self.assertRaises(RuntimeError):
            cache.adjust(mx, store, log, decode=False)
        self.assertEqual(sum(b.capacity for b in banks), 4480)
        banks[0]._ahead.clear()
        cache.adjust(mx, store, log, decode=False)
        self.assertEqual([b.capacity for b in banks], cache.capacities(100))
        mx.get_active_memory.return_value = 104000000000
        cache.adjust(mx, store, log, decode=True)
        self.assertEqual(log.call_count, 2)

    def test_return_unused_decode_slots_releases_large_backing_array(self):
        from unittest.mock import MagicMock

        mx = Mock()
        mx.get_active_memory.return_value = 10
        mx.get_peak_memory.return_value = 20
        linear = MagicMock()
        bank = NS(capacity=5, slot_of={8: 0, 3: 1}, _ahead={}, expert_bytes=4,
                  _resize=Mock(), _views={"w1": {"weight": object()}},
                  _slot_views=Mock(), expert=NS(w1=linear))
        store = NS(vendor=NS(_moe_offload_slots=[bank]), decode_slots=((2,), 100))
        cache.adjust(mx, store, Mock(), decode=False)
        bank._resize.assert_called_once_with(2)
        mx.take.assert_called_once_with(linear["weight"], mx.arange.return_value, axis=0)
        self.assertIs(linear.weight, mx.take.return_value)
        self.assertIs(bank._views, bank._slot_views.return_value)


    def test_keep_expansion_only_for_protected_suffixes(self):
        mx = Mock()
        mx.get_active_memory.return_value = 103340000000
        bank = NS(capacity=112, _badger_verified=33, _uses={1: 1},
                  slot_of=dict(enumerate(range(100))), _ahead={})
        store = NS(vendor=NS(_moe_offload_slots=[bank]), decode_slots=((100,), 110*10**9))
        with patch.dict("os.environ", BADGER_DEEPSEEK_STAGE="1"):
            for n in (1, 11, 31, 32, 53, 2076, 2304):
                self.assertTrue(cache.keep_expansion(mx, store, n))
            for n in (0, 2305, 20000):
                self.assertFalse(cache.keep_expansion(mx, store, n))
            bank._badger_verified = 1
            self.assertTrue(cache.keep_expansion(mx, store, 128))
            self.assertFalse(cache.keep_expansion(mx, store, 129))
            bank._ahead = {3: 1}
            self.assertFalse(cache.keep_expansion(mx, store, 36))
            bank._ahead.clear()
            self.assertFalse(cache.keep_expansion(mx, store, 2076))
            bank._badger_verified = 50
            mx.get_active_memory.return_value = 104*10**9
            self.assertFalse(cache.keep_expansion(mx, store, 36))
            self.assertFalse(cache.keep_expansion(mx, store, 2076))

    def test_cache_copy_handles_missing_empty_and_scalar_states(self):
        import numpy as np

        arr = np.arange(8).reshape(1, 8)
        states = [([arr, None, np.array(1), arr[:, :0]], None, None)]
        [out] = cache.copy_layers(np, states)
        self.assertIsNone(out[1])
        for i in (0, 2, 3):
            np.testing.assert_array_equal(out[i], states[0][0][i])
            self.assertFalse(np.shares_memory(out[i], states[0][0][i]))


    def test_warm_agent_suffix_reserves_full_staging_space(self):
        mx = Mock()
        bank = NS(capacity=110, plan=NS(capacity=100), expert_bytes=18_800_640,
                  _badger_verified=50, _uses={1:1}, slot_of=dict(enumerate(range(100))), _ahead={})
        store = NS(vendor=NS(_moe_offload_slots=[bank]), warm_rows=10,
                   decode_slots=((100,), 110*10**9))
        with patch.dict("os.environ", BADGER_DEEPSEEK_STAGE="1"):
            mx.get_active_memory.return_value = 110*10**9 - 6*10**9 - 100*bank.expert_bytes
            for n in (2305, 3100, 3328):
                self.assertTrue(cache.keep_expansion(mx,store,n))
            self.assertFalse(cache.keep_expansion(mx,store,3329))
            mx.get_active_memory.return_value += 1
            self.assertFalse(cache.keep_expansion(mx,store,3100))
            mx.get_active_memory.return_value -= 1
            bank._ahead = {1:2}
            self.assertFalse(cache.keep_expansion(mx,store,3100))
