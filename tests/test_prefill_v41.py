"""Policy tests for the V4.1 prefill scheduler, without loading any weights."""

import os
import unittest
from unittest.mock import patch

from badger_inference.adapters.deepseek_prefill import keepalive, spans, width


class PrefillPolicy(unittest.TestCase):
    def test_reference_and_override(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(width(40 * 10**9, 512), 512)
            self.assertEqual(width(110 * 10**9, 256), 256)
            self.assertEqual(width(80 * 10**9, 512), 4096)
            self.assertEqual(width(104 * 10**9, 512), 8192)
            self.assertEqual(width(110 * 10**9, 512), 22528)
            self.assertEqual(spans(21960, 22528), [(0, 21960)])
            os.environ["BADGER_DEEPSEEK_BATCH"] = "22528"
            with self.assertRaises(ValueError):
                width(104 * 10**9, 512)
            os.environ["BADGER_DEEPSEEK_BATCH"] = "2048"
            self.assertEqual(width(110 * 10**9, 512), 2048)
            for bad in ("", "zero", "-1", "0", "22529"):
                os.environ["BADGER_DEEPSEEK_BATCH"] = bad
                with self.assertRaises(ValueError):
                    width(110 * 10**9, 512)

    def test_exact_coverage_and_balanced_tail(self):
        for cap in (512, 2048, 4096, 8192):
            for n in (1, 512, 513, cap-1, cap, cap+1, 8195, 21958, 45056):
                plan = spans(n, cap)
                self.assertEqual(plan[0][0], 0)
                self.assertEqual(plan[-1][1], n)
                self.assertEqual(len(plan), (n+cap-1)//cap)
                self.assertTrue(all(0 < end-start <= cap for start, end in plan))
                self.assertEqual([b for a,b in plan[:-1]], [a for a,b in plan[1:]])
                if cap >= 4096 and n > cap:
                    self.assertGreater(plan[-1][1]-plan[-1][0], 128)

    def test_keepalive_cleanup(self):
        with keepalive(None) as errors:
            self.assertIsNone(errors)
        with self.assertRaisesRegex(ValueError, "aborted"):
            with keepalive(lambda: None):
                raise ValueError("aborted")
        with self.assertRaises(BrokenPipeError):
            with keepalive(lambda: None) as errors:
                errors.append(BrokenPipeError())


    def test_prompt_schedule_and_final_projection(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        from badger_inference.adapters.deepseek_prefill import run

        for ced in (True, False):
            mx = MagicMock()
            mx.array.side_effect = lambda ids: ids
            mx.get_peak_memory.return_value = 42
            head = MagicMock()
            model = MagicMock()
            model._config.ced_prefill = ced
            kv = [SimpleNamespace(cache=["state", None])]
            store = SimpleNamespace(reads=0, prefill_width=8192, budget=MagicMock())
            ids = list(range(21957))
            modules = {
                "mlx": SimpleNamespace(core=mx),
                "mlx.core": mx,
                "omlx.patches.deepseek_v41.head": head,
            }
            with patch.dict(sys.modules, modules):
                run(model, kv, ids, store, lambda text: None)
            calls = model.call_args_list
            self.assertEqual([len(c.args[0][0]) for c in calls], [7424, 7424, 7109])
            self.assertEqual([c.kwargs["next_prefill_tokens"] for c in calls], [7424, 7109, 0])
            self.assertTrue(all(c.kwargs["_ced_prefill"] == ced for c in calls))
            self.assertTrue(all(c.kwargs["skip_logits"] for c in calls))
            self.assertTrue(all(c.kwargs["cache"] is kv for c in calls))
            self.assertEqual([v for c in calls for v in c.args[0][0]], ids)
            carries = model.prefetch_engram.call_args_list
            self.assertEqual([c.args[0][0] for c in carries], [ids[7424:14848], ids[14848:], []])
            head.project_logits.assert_called_once()
            self.assertEqual(model.return_value.__getitem__.call_args.args[0][1], slice(-1, None))
            self.assertEqual(mx.eval.call_count, 3)

