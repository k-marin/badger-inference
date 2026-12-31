import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from badger_inference.batching import Request, Scheduler


def reply(uid, token, finish=None):
    return SimpleNamespace(uid=uid, token=token, finish_reason=finish)


class Batching(unittest.TestCase):
    def setUp(self):
        self.engine = Mock()
        self.engine.insert.side_effect = [[0], [1], [2]]
        self.engine.next.return_value = ([], [])
        self.scheduler = Scheduler(lambda: self.engine, 2, Mock())

    def test_refill_and_separate_outputs(self):
        a, b, c = [Request([n], limit) for n, limit in enumerate([2, 4, 1])]
        for job in (a, b, c):
            self.scheduler.waiting.put(job)
        self.engine.next.side_effect = [
            ([], [reply(0, 10), reply(1, 99, "stop")]),
            ([], [reply(2, 30, "length"), reply(0, 11, "length")]),
        ]
        self.scheduler.step()
        self.assertEqual(list(self.scheduler.active), [0])
        self.assertEqual(self.scheduler.waiting.qsize(), 1)
        self.scheduler.step()
        self.assertFalse(self.scheduler.active)
        self.assertEqual([a.output.get_nowait(), a.output.get_nowait()], [10, 11])
        self.assertIsNone(b.output.get_nowait())
        self.assertEqual(c.output.get_nowait(), 30)

    def test_cancel_before_and_after_admission(self):
        jobs = [Request([i], 5) for i in range(4)]
        for job in jobs:
            self.scheduler.waiting.put(job)
        jobs[0].cancelled.set()
        self.scheduler.step()
        jobs[1].cancelled.set()
        self.scheduler.step()
        self.engine.remove.assert_called_once_with([0])
        self.assertEqual(list(self.scheduler.active.values()), jobs[2:])

    def test_failed_batch_frees_all_lanes(self):
        job = Request([1], 5)
        self.scheduler.waiting.put(job)
        self.engine.next.side_effect = MemoryError()
        self.scheduler.step()
        self.assertTrue(job.cancelled.is_set())
        self.assertFalse(self.scheduler.active)
        self.engine.close.assert_called_once()

    def test_limit_eos_and_usage(self):
        for output, limit, expected in [([42, None], 8, [42]), ([12, 13], 2, [12, 13])]:
            def submit(job):
                for item in output:
                    job.output.put(item)
            self.scheduler.waiting.put_nowait = submit
            self.assertEqual(list(self.scheduler.tokens([1, 2, 3], limit)), expected)
            self.assertEqual(self.scheduler.usage()["total_tokens"], 3 + len(expected))

    def test_queue_backpressure(self):
        for _ in range(4):
            self.scheduler.waiting.put_nowait(Request([1], 1))
        with self.assertRaisesRegex(MemoryError, "queue full"):
            next(self.scheduler.tokens([1], 1))


class Planning(unittest.TestCase):
    def test_extra_lanes_and_ane_are_budgeted(self):
        from badger_inference.planning import choose

        store = SimpleNamespace(
            family="qwen3_next", total=10**9, base=10**8, layouts={},
            cfg=dict(num_hidden_layers=48, num_key_value_heads=2, head_dim=256,
                     linear_num_value_heads=32, linear_key_head_dim=128, linear_value_head_dim=128),
        )
        profile = dict(input=32768, output=4096)
        memory = SimpleNamespace(total=128 * 10**9, available=96 * 10**9)
        baseline = choose(store, profile, "resident", 64, memory)
        store.concurrency = 2
        batch = choose(store, profile, "resident", 64, memory)
        self.assertGreater(batch.resident, baseline.resident)
        store.ane_layers = 1
        ane = choose(store, profile, "resident", 64, memory)
        self.assertGreater(ane.resident, batch.resident)
        with self.assertRaisesRegex(MemoryError, "reduce concurrency"):
            choose(store, profile, "resident", 4, memory)
