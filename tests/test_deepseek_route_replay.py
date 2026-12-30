from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

from badger_inference.adapters import deepseek_overlap, deepseek_v41
from examples.replay_deepseek_routes import read_routes, replay


class RouteReplay(TestCase):
    def test_ordered_private_trace_and_no_overwrite(self):
        banks = [NS(route=Mock(), ensure_ids=Mock(), slot_of={2: 0, 4: 1})
                 for _ in range(40)]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'routes.txt'
            with patch.dict('os.environ', BADGER_DEEPSEEK_ROUTE_TRACE=str(path)):
                deepseek_v41.ExpertProfile(banks)
                with banks[0]._route_trace[0]:
                    for bank in banks:
                        deepseek_overlap.fill(bank, [2,4], [2,4], self.fail, self.fail,
                                              None, lambda *args: [0,1])
                self.assertEqual(path.stat().st_mode & 0o077, 0)
                self.assertEqual(read_routes(path), [[[2,4]]] * 40)
                with self.assertRaises(FileExistsError):
                    deepseek_v41.ExpertProfile(banks)

    def test_invalid_trace(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'bad'
            for case in ('1 1', '0 384', '0 1 1', '0 1'):
                path.write_text(case)
                with self.assertRaises(ValueError):
                    read_routes(path)

    def test_holdout_and_shrink(self):
        groups = [[1,2], [1], [1], [2]]
        self.assertEqual(replay(groups, 2, 1, 16, 2, 2), 1)
        self.assertEqual(replay(groups, 2, 2, 16, 2, 2), 0)
        with self.assertRaises(ValueError):
            replay([[1,2]], 1, 1, 16, 0, 0)

    def test_clock_protects_later_hits_and_newly_loaded_slots(self):
        from examples.replay_deepseek_routes import clock_misses
        self.assertEqual(clock_misses([[0, 1], [2, 0], [0, 2]], 2, 1), 1)
        self.assertEqual(clock_misses([[1, 2], [1], [3], [1]], 2, 2), 1)
        self.assertEqual(clock_misses([[0, 1]]*9+[[2, 3], [2, 3]], 2, 9), 2)
        for bad in ([[1, 1]], [[1, 2, 3]]):
            with self.assertRaises(ValueError):
                clock_misses(bad, 2, 0)

    def test_clock_comparison_counts_warmup_and_cost(self):
        from examples.replay_deepseek_routes import compare_clock
        layers = [[[1, 2], [2, 3]] for _ in range(40)]
        result = compare_clock(layers, 119, 1)
        self.assertEqual(result["slots"], 4760)
        self.assertEqual(result["clock_misses"], 40)
        self.assertEqual(result["age5_misses"], 40)
        self.assertEqual(result["clock_saved_GB"], 0)
        with self.assertRaises(ValueError):
            compare_clock(layers, 119, 2)
