from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from badger_inference.adapters import deepseek_prompt as prompt


class PromptBuffers(TestCase):
    def test_mixed_duplicates_and_alternating_halves(self):
        resident = {1: 2, 7: 1}
        ids = np.array([1, 2, 2, 3, 4, 5, 5, 6, 7, 8, 9, 10])
        groups = list(prompt.groups(ids, resident, 2))
        order = np.concatenate([pos for pos, _, _ in groups])
        self.assertEqual(sorted(order), list(range(len(ids))))
        self.assertEqual([missing for _, _, missing in groups],
                         [[], [2, 3], [4, 5], [6, 8], [9, 10]])
        for pos, idx, missing in groups:
            table = missing or {s: e for e, s in resident.items()}
            self.assertEqual([table[i] for i in idx], ids[pos].tolist())

    def test_all_hot_or_all_cold(self):
        ids = np.array([9, 9, 11])
        for resident in ({}, {9: 2, 11: 0}):
            [(pos, local, missing)] = list(prompt.groups(ids, resident, 4))
            self.assertEqual(pos.tolist(), [0, 1, 2])
            self.assertEqual(local.tolist(), [2, 2, 0] if resident else [0, 0, 1])
            self.assertEqual(missing, [] if resident else [9, 11])

    def test_bypass_wide_or_disabled(self):
        with patch.dict("os.environ", {"BADGER_DEEPSEEK_STAGE": "1"}):
            for n in (1, 31, 4097, 20000):
                with prompt.temporary_slots(None, NS(), NS(), n):
                    pass
        with patch.dict("os.environ", {"BADGER_DEEPSEEK_STAGE": "0"}):
            with prompt.temporary_slots(None, NS(), NS(), 2000):
                pass


    def test_interleaved_prompt_order_and_scratch_reuse(self):
        # Simulate a one-value projection. Every output carries its expert ID,
        # making a wrong half, duplicate or permutation observable.
        calls = []
        mx = NS(array=np.array, concatenate=np.concatenate,
                async_eval=lambda out: calls.append("start"),
                eval=lambda out: calls.append("wait"), synchronize=lambda: calls.append("sync"))
        ids = np.array([1, 2, 2, 3, 4, 4, 5, 6, 7, 8], dtype=np.int32)
        x = np.arange(ids.size, dtype=np.float32)
        weights = 2*x+1
        values = np.full(4, -1)
        resident = np.array([7, 1])

        def project(table):
            def f(rows, indices, scores, sorted_indices, input_quantized):
                self.assertTrue(sorted_indices and input_quantized)
                self.assertTrue(np.all(np.diff(indices) >= 0))
                return (rows.reshape(-1) + table[indices]) * scores
            return f

        bank = NS(_badger_layout=[], slot_of={1: 1, 7: 0}, expert=project(resident),
                  expert_bytes=10, hits=0, misses=0, fetched_bytes=0)
        spare = NS(_views_current=lambda: True, capacity=4, expert=project(values))

        def fill(reader, specs, views, jobs):
            calls.append(("read", jobs[0][1]))
            for e, i in jobs:
                values[i] = e

        with patch("badger_inference.adapters.deepseek_overlap.spans", return_value=([], [])), \
                patch("badger_inference.muse_io.read_rows", side_effect=fill):
            [out] = prompt.staged(mx, bank, spare, None, x[:, None], ids, weights, True)
        np.testing.assert_array_equal(out, (x + ids)*weights)
        self.assertEqual([c for c in calls if isinstance(c, tuple)],
                         [("read", 0), ("read", 2), ("read", 0)])
        self.assertEqual(calls[-1], "wait")
        self.assertEqual((bank.hits, bank.misses, bank.fetched_bytes), (2, 6, 60))
        self.assertEqual(bank.slot_of, {1: 1, 7: 0})

