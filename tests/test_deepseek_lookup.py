"""Prompt lookup must never publish an unverified continuation."""

from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

import numpy as np

from badger_inference.adapters import deepseek_cache as cache
from badger_inference.adapters import deepseek_lookup as lookup
from badger_inference.adapters.deepseek_metal import row_source


class Decode(unittest.TestCase):
    def simulate(self, source, answer, limit=128, rollback=True):
        # A deterministic target with a distinct next token at each position.
        self.committed = []
        self.prefix = NS(ids=[], kv=[], heartbeat=Mock(), reset=Mock())
        eye = np.eye(100)
        target = [*answer, 99]

        def feed(chunk):
            self.prefix.ids.extend(chunk)
            return eye[target[len(self.prefix.ids)]]

        self.prefix.feed = feed

        def forward(x, cache, target_verify):
            self.assertTrue(target_verify)
            self.assertIs(cache, self.prefix.kv)
            start = len(self.prefix.ids)
            self.assertEqual(x[0, 0], target[start])
            return np.array([[eye[i] for i in (target + [99]*16)[start+1:start+1+x.shape[1]]]])

        def commit(kv, count, length):
            self.committed.append((count, length))
            return rollback

        forward.mtp_partial_rollback = commit
        return list(lookup.tokens(np, forward, self.prefix, eye[target[0]],
                                  source, limit, 15, {99}, Mock()))

    def test_exact_and_output_limit(self):
        seq = list(range(50))
        self.assertEqual(self.simulate(seq, seq, 17), seq[:17])
        self.assertEqual(self.committed, [(12, 12)])
        self.assertEqual(self.prefix.ids, seq[:17])

    def test_rejection_and_eos(self):
        seq = list(range(45))
        answer = seq[:7] + [66, 67]
        self.assertEqual(self.simulate(seq, answer), answer)
        self.assertEqual(self.committed, [(2, 15)])
        self.assertEqual(self.prefix.ids, answer)
        self.assertEqual(self.simulate(seq, seq[:5]), seq[:5])
        self.assertEqual(self.committed, [(0, 15)])

    def test_rollback_failure_invalidates_cache(self):
        with self.assertRaisesRegex(RuntimeError, "rollback"):
            self.simulate(list(range(20)), list(range(7)), rollback=False)
        self.prefix.reset.assert_called_once()

    def test_longest_suffix_and_stop(self):
        seq = [7, 1, 2, 3, 4, 5, 8, 6, 1, 2, 3, 4, 5, 9, 99, 2]
        self.assertEqual(lookup.propose(seq, lookup.index_prompt(seq),
                                        [6, 1, 2, 3, 4, 5], 15, {99}), [9])

    def test_no_match_never_invokes_verifier(self):
        seq = list(range(25))
        self.assertEqual(self.simulate([1, 2, 3], seq), seq)
        self.assertEqual(self.committed, [])


class Experts(unittest.TestCase):
    def test_allocation_conserves_bytes(self):
        for avg in range(96, 129):
            sizes = cache.capacities(avg)
            self.assertEqual(len(sizes), 40)
            self.assertEqual(sum(sizes), avg*40)
            self.assertTrue(all(6 <= n <= 384 for n in sizes))

    def test_coverage_and_residency(self):
        bank = NS(capacity=3, slot_of={2: 0, 8: 1}, _clock=4)
        routes = [0, 0, 0, 1, 2, 3, 4, 4, 4, 5, 6, 7, 7, 7, 8]
        groups = cache.prompt_groups(bank, routes)
        self.assertEqual(groups[0], [2, 8])
        self.assertEqual(groups[-1], [0, 4, 7])
        self.assertEqual(sorted(i for group in groups for i in group), list(range(9)))
        self.assertTrue(all(0 < len(g) <= 3 for g in groups))
        self.assertGreater(bank._uses[4][0], bank._uses[1][0])

    def test_projection_rejects_unknown_or_unmapped_router(self):
        with self.assertRaises(ValueError):
            row_source("unknown")
        src = ("if (ys < uint(NB * TOPK)) { const device float* sc_b = scores; "
               "const uint e = uint(chosen[slot]); float g4[4], u4[4]; }")
        self.assertIn("resident[ys]", row_source(src))
        self.assertNotIn("chosen", row_source(src))
        with self.assertRaises(ValueError):
            row_source(src + "float x = scores[0];")


    def test_overflow_finishes_first_half_before_slot_reuse(self):
        from unittest.mock import patch
        from badger_inference.adapters import deepseek_metal as metal

        events = []
        mx = NS(uint32=np.uint32, float32=np.float32, concatenate=np.concatenate,
                eval=lambda value: events.append("materialized"))
        bank = NS(expert=None, capacity=6, route=Mock())
        moe = NS(experts=NS(slots=bank), shared_experts=None, gate=Mock())
        cfg = NS(n_activated_experts=6, n_routed_experts=384, route_scale=1,
                 dim=4, moe_inter_dim=4)
        dm = Mock()
        dm._gate.return_value = (None, None)
        dm._route_kernel.return_value.return_value = (np.arange(12).reshape(2, 6), None)
        x = np.arange(8).reshape(2, 4)

        def half(mx, dm, kernels, moe, chunk, c):
            events.append(int(chunk[0, 0]))
            return chunk

        original = metal.project_rows
        with patch.object(metal, "project_rows", side_effect=half):
            actual = original(mx, dm, None, moe, x, cfg)
        np.testing.assert_array_equal(actual, x)
        self.assertEqual(events, [0, "materialized", 4])
        bank.route.assert_not_called()

    def test_allocation_is_opt_in(self):
        from unittest.mock import patch

        banks = [NS(_clock=0, expert_bytes=100, plan=NS(count=384), slot_of={}, _ahead={},
                    _resize=Mock(), capacity=105) for _ in range(40)]
        model = NS(layers=[NS(ffn=NS(experts=NS(slots=b))) for b in banks])
        with patch.dict("os.environ", {"BADGER_DEEPSEEK_BALANCE": "0", "BADGER_DEEPSEEK_HOT": "1"}):
            cache.tune(Mock(), model)
        for bank in banks:
            bank._resize.assert_not_called()
        self.assertEqual(model.layers[0].ffn.experts._groups([1, 2]), [[1, 2]])

