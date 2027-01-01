"""Greedy acceptance, feature lifetimes and offloaded DSpark admission."""

from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

import numpy as np

from badger_inference.adapters import deepseek_dspark as ds, deepseek_lookup as alg
from badger_inference.adapters import deepseek_v41 as v41


class Speculation(unittest.TestCase):
    def test_measured_respects_stops_room_and_bad_confidence(self):
        s = ds.VerificationSchedule()
        ids = [2, 3, 4, 5, 6]
        self.assertEqual(s.select(ids, [1.] * 5, 6, set()), ids)
        self.assertEqual(s.select(ids, [1.] * 5, 3, set()), ids[:2])
        self.assertEqual(s.select(ids, [1.] * 5, 6, {3}), [2])
        self.assertEqual(s.select(ids, [1., float("nan"), 1., 1., 1.], 6, set()), [2])
        self.assertEqual(s.select(ids, [1.] * 5, 1, set()), [])
        self.assertEqual(s.select(ids, [.1] * 5, 6, set()), [])

    def test_measured_labels_only_reached_positions_including_bonus(self):
        s = ds.VerificationSchedule()
        self.assertEqual(s.select([1, 2, 3], [.99, .1, .2], 4, set()), [1])
        s.observe(1, 1, 2, .2)
        self.assertEqual(s.labels, {(0, 9): (1, 1), (1, 1): (1, 1)})
        self.assertEqual(s.pending, [])
        s.select([1, 2, 3], [.99] * 3, 4, set())
        s.observe(3, 0, 4, .3)
        self.assertEqual(s.labels, {(0, 9): (1, 2), (1, 1): (1, 1)})
        self.assertEqual(ds.VerificationSchedule().labels, {})

    def test_measured_avoids_a_costly_shape_and_ignores_compilation(self):
        s = ds.VerificationSchedule()
        self.assertEqual(s.select([1, 2], [1., 1.], 3, set()), [1, 2])
        s.observe(2, 2, 3, 12.)
        self.assertIsNone(s.unit)
        for _ in range(14):
            for n, latency in ((1, .14), (2, .33)):
                s.select([1, 2][:n], [1.] * n, 3, set())
                s.observe(n, n, 3, latency)
        self.assertEqual(s.select([1, 2], [1., 1.], 3, set()), [1])

    def test_cut_probability_stop_and_room(self):
        self.assertEqual(ds.clip([1, 2, 3], [.8, .8, .8], 3, set()), [1, 2])
        self.assertEqual(ds.clip([1, 2], [.95, 1], 3, {2}), [1])
        self.assertEqual(ds.clip([1, 2], [.95, 1], 1, set()), [1])
        self.assertEqual(ds.clip([1], [float("nan")], 1, set()), [])
        self.assertEqual(ds.clip([1], [.05], 1, set()), [])

    def test_depth_and_admission(self):
        gb = v41.GB
        store = NS(cfg={"text_config": {"num_experts_per_tok": 6,
                                       "dspark_target_layer_ids": [37, 38, 39],
                                       "dspark_block_size": 5}},
                   layouts={"l": (384, 1, 1, 1024)}, base=12*gb, mtp_bytes=8*gb,
                   indexed_bytes=511*gb, engram_bytes=202*gb)
        for n in (-1, 6, True, 1.5):
            with self.assertRaises(ValueError):
                v41.check_depth(store, n)
        v41.check_depth(store, 5)
        v41.placement(store, "auto", 30, 30*gb)
        store.mtp_depth = 5
        with self.assertRaises(MemoryError):
            v41.placement(store, "auto", 30, 30*gb)
        self.assertIn("DSpark depth 5", v41.placement(store, "auto", 110, 110*gb).reason)
        store.mtp_bytes = 0
        with self.assertRaises(ValueError):
            v41.check_depth(store, 1)

    def test_draft_budget_keeps_balancing_at_95_slots(self):
        from unittest.mock import patch
        from badger_inference.adapters import deepseek_cache as cache

        for average in range(90, 97):
            self.assertEqual(sum(cache.capacities(average)), 40 * average)
        banks = [NS(expert_bytes=100, capacity=95, plan=NS(count=384), slot_of={},
                    _ahead={}, _resize=Mock()) for _ in range(40)]
        model = NS(layers=[NS(ffn=NS(experts=NS(slots=b))) for b in banks],
                   _config=NS(preserve_mtp=False))
        with patch.dict("os.environ", {"BADGER_DEEPSEEK_BALANCE": "1"}):
            cache.tune(Mock(), model)
            banks[0]._resize.assert_not_called()
            model._config.preserve_mtp = True
            cache.tune(Mock(), model)
        banks[0]._resize.assert_called_once_with(cache.capacities(95)[0])

    def test_context_offset_and_rejection(self):
        ring = NS(offset=0)
        model = NS(make_mtp_cache=lambda: [ring], _config=NS(dspark_block_size=5))
        starts = []

        def append(x, cache, start_offset):
            starts.append(start_offset)
            ring.offset = start_offset + x.shape[1]

        model.dspark_append_context = append
        draft = ds.Draft(np, model, np.ones((1, 128, 1)), 22075, 5)
        draft.append()
        draft.commit(np.arange(6).reshape(1, 6, 1), 22077, 2)
        self.assertEqual(draft.pending.flatten().tolist(), [0, 1])
        draft.append()
        self.assertEqual(starts, [21947, 22075])
        with self.assertRaises(RuntimeError):
            draft.commit(np.zeros((1, 3, 1)), 22078, 2)

    def run_stream(self, lookup, failed=False, measured=False):
        # Target predicts 1, 2, ... through EOS 16. Some drafts are deliberately wrong.
        eye = np.eye(21)
        self.prefix = NS(ids=[], kv=[], heartbeat=Mock(), reset=Mock())
        self.commits, self.rollbacks = [], []

        def forward(x, cache, target_verify, return_dspark_hidden):
            self.assertTrue(return_dspark_hidden)
            self.assertEqual(target_verify, x.shape[1] > 1)
            i = len(self.prefix.ids)
            self.assertEqual(x[0, 0], i+1)
            return eye[np.arange(i+2, i+2+x.shape[1])[None, :]], x[:, :, None]

        def rollback(kv, n, width):
            self.rollbacks.append((n, width))
            return not failed

        forward.mtp_partial_rollback = rollback
        draft = NS(append=Mock(), proposed=0, accepted=0, blocks=0)
        if measured:
            draft.schedule = ds.VerificationSchedule()

        def propose(root, room, stops):
            seq = {1: [2, 3, 19, 20], 4: [], 5: [18]}.get(root, [root+1])
            if measured:
                return draft.schedule.select(seq, [1.] * len(seq), room, stops)
            return [t for t in seq[:room] if t not in stops]

        def commit(rows, offset, n):
            self.commits.extend(rows[0, :n, 0].tolist())
            self.assertEqual(offset, len(self.commits))

        draft.propose, draft.commit = propose, commit
        out = list(alg.tokens(np, forward, self.prefix, eye[1], list(range(1, 16)),
                              32, lookup, {16}, Mock(), neural=draft))
        self.assertEqual(out, list(range(1, 16)))
        self.assertEqual(self.commits, out)
        self.assertEqual(self.prefix.ids, out)
        return draft

    def test_neural_switches_to_lookup(self):
        draft = self.run_stream(15)
        self.assertEqual(self.rollbacks, [(2, 4), (10, 10)])
        self.assertEqual(draft.accepted, 2)

    def test_measured_lookup_rejection_and_zero_draft(self):
        draft = self.run_stream(15, measured=True)
        self.assertEqual(self.rollbacks, [(2, 4), (10, 10)])
        self.assertEqual(draft.schedule.visits, [1, 0, 0, 0, 1, 0])
        self.assertEqual(draft.schedule.labels[(2, 9)], (0, 1))
        self.assertNotIn((3, 9), draft.schedule.labels)

    def test_rejection_and_low_confidence(self):
        self.run_stream(0)
        self.assertEqual(self.rollbacks[:2], [(2, 4), (0, 1)])

    def test_rollback_error_invalidates_prefix(self):
        with self.assertRaisesRegex(RuntimeError, "rollback"):
            self.run_stream(0, failed=True)
        self.prefix.reset.assert_called_once()
        self.assertEqual(self.commits, [])
