import sys
from concurrent.futures import Future
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

import numpy as np

from badger_inference.ane_trials import RouteTrial, decode, verify


class ANETrials(TestCase):
    def test_verify_commits_first_correction_only(self):
        self.assertEqual(verify([2, 3], [1, 3, 4]), [1])
        self.assertEqual(verify([2, 3], [2, 5, 4]), [2, 5])
        self.assertEqual(verify([2, 3], [2, 3, 4]), [2, 3, 4])
        with self.assertRaises(ValueError):
            verify([2], [2])

    def test_draft_rejection_reuses_branch_and_commits_only_valid_inputs(self):
        target = MagicMock()
        target.pager = None
        target.return_value = np.array([[[0, 1]]])
        first, second = MagicMock(), MagicMock()
        target.language.speculative_verify_logits.side_effect = [
            (None, None, first, np.array([[2, 99]])),
            (None, None, second, np.array([[3, 4]])),
        ]
        draft = (lambda history: 77, lambda history: {2: 3})
        core = SimpleNamespace(array=np.array, argmax=np.argmax, eval=lambda x: None)
        with patch.dict(sys.modules, {"mlx": SimpleNamespace(core=core), "mlx.core": core}):
            result, stats = decode(target, [7, 8, 9, 10], 4, set(), draft)
        self.assertEqual(result, [1, 2, 3, 4])
        first.commit.assert_called_once_with(1)
        second.commit.assert_called_once_with(2)
        self.assertEqual(stats["accepted"], 1)
        self.assertEqual(stats["reused"], 1)

    def test_route_overlap_and_deadline_are_distinct(self):
        probe = object.__new__(RouteTrial)
        probe.samples = []
        for timestamp in (0.1, 0.3):
            future = Future()
            future.set_result((set(range(10)), timestamp))
            probe.samples.append((5, 0, 0.2, future, np.arange(10), np.arange(5, 15)))
        stats = probe.report()
        self.assertEqual(stats["ready"], 1)
        self.assertEqual(stats["matches"], 10)
        self.assertEqual(stats["timely_hits"], 5)
        self.assertEqual(stats["prior_token_hits"], 10)
        self.assertEqual(stats["new_count"], 0)
        self.assertEqual(stats["new_hits"], 0)

    def test_timely_new_experts_exclude_repeated_ids(self):
        probe = object.__new__(RouteTrial)
        probe.samples = []
        for start in (0, 4):
            future = Future()
            future.set_result((set(range(4, 14)), 0.01))
            probe.samples.append((3, 0, 0.02, future, np.arange(10), np.arange(start, start + 10)))
        stats = probe.report()
        self.assertEqual(stats["new_count"], 4)
        self.assertEqual(stats["new_hits"], 4)
        self.assertEqual(stats["median_lead_ms"], 10)
