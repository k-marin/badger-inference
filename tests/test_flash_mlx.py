import unittest
from types import SimpleNamespace

from badger_inference.adapters.flash_mlx import manifest
from badger_inference.adapters.flash_next import PLE, choose_plan
from badger_inference.planning import GB


class FlashMLX(unittest.TestCase):
    def setUp(self):
        self.store = SimpleNamespace(
            total=107 * GB, ple_bytes=32 * GB, index={"mtp.head": (0, 0, GB)},
            cfg={"quantization": {"bits": 4}}, concurrency=2, ane_layers=0,
        )
        self.profile = dict(input=114688, output=16384)

    def plan(self, gb=100):
        return choose_plan(self.store, self.profile, "auto", gb, gb * GB)

    def test_budget_accounts_for_lanes_and_ane(self):
        batch = self.plan()
        self.assertEqual(batch.mode, "flash-mlx")
        self.store.concurrency = 3
        self.assertGreater(self.plan().resident, batch.resident)
        self.store.concurrency = 2
        self.store.ane_layers = 1
        self.assertGreater(self.plan().resident, batch.resident)
        with self.assertRaises(MemoryError):
            self.plan(80)
        self.store.concurrency = 1
        self.assertEqual(self.plan().mode, "flash-mlx")
        self.store.ane_layers = 0
        self.assertEqual(self.plan().mode, "flash-next")

    def test_rejects_paging_and_preload(self):
        self.profile["ple_ram_shards"] = 1
        with self.assertRaisesRegex(ValueError, "preloaded"):
            self.plan()
        self.profile["ple_ram_shards"] = 0
        self.store.cfg["quantization"]["bits"] = 8
        with self.assertRaisesRegex(ValueError, "Q4"):
            self.plan()

    def test_ple_ranges_use_actual_files_and_offsets(self):
        self.store.root = "/tmp/model"
        self.store.files = {"a": SimpleNamespace(fileno=lambda: 3),
                            "b": SimpleNamespace(fileno=lambda: 4)}
        for i in range(128):
            for key, fd, width, dtype in [("weight", 3, 20, "U32"),
                                          ("scales", 4, 5, "BF16"),
                                          ("biases", 4, 5, "BF16")]:
                self.store.index[f"{PLE}{i}.{key}"] = (fd, 200 + i, 0, dtype, (10, width))
        row = manifest(self.store)["shards"][-1]
        self.assertEqual(row["row_start"], 1270)
        self.assertEqual(row["weight"]["offset"], 327)
        self.assertEqual(row["weight"]["file"], "a")
        self.assertEqual(row["scales"]["file"], "b")
