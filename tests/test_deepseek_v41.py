"""Offline tests for the packed V4.1 layout and its memory accounting."""
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from badger_inference.adapters import deepseek_v41 as v41
from badger_inference.listing import precision


class DeepSeek41(unittest.TestCase):
    def setUp(self):
        folder = MagicMock(spec=Path)
        folder.__truediv__.return_value.is_file.return_value = True
        text = dict(n_routed_experts=8, num_experts_per_tok=2, hidden_size=64,
                    moe_intermediate_size=32, num_hidden_layers=1, engram_layer_ids=[0],
                    engram_num_embeddings=[64], engram_head_dim=32)
        self.bank = "language_model.layers.0.ffn.experts"
        self.table = "language_model.layers.0.engram.embed"
        q = {}
        table = dict(mode="mxfp8", group_size=32, weight_file="shard", scale_file="shard",
                     weight_key=self.table + ".weight", scale_key=self.table + ".scales")
        cfg = dict(model_type="deepseek_v41", text_config=text,
                   omlx_deepseek_v41=dict(version=1, engram_in_index=True,
                                          engram_tables={self.table: table}, quantized_modules=q))
        index = {
            self.table + ".weight": (7, 0, 2048, "F8_E4M3", (64, 32)),
            self.table + ".scales": (7, 0, 64, "F8_E8M0", (64, 1)),
            "language_model.embed.weight": (7, 0, 4096, "BF16", (32, 64)),
            "language_model.mtp.0.head.weight": (7, 0, 512, "BF16", (4, 64)),
        }
        for w, n, d in (("w1", 32, 64), ("w2", 64, 32), ("w3", 32, 64)):
            name = self.bank + "." + w
            q[name] = dict(mode="mxfp4", bits=4)
            index[name + ".weight"] = (7, 0, 8192, "U32", (8, n, d // 8))
            index[name + ".scales"] = (7, 0, 512, "U8", (8, n, d // 32))
        shard = MagicMock()
        shard.fileno.return_value = 7
        self.store = SimpleNamespace(
            index=index, indexed_bytes=sum(v[2] for v in index.values()), root=folder,
            cfg=cfg, files={"shard": shard},
        )

    def test_header_accounting(self):
        s = v41.validate(self.store)
        self.assertEqual((s.base, s.engram_bytes, s.mtp_bytes), (4096, 2112, 512))
        self.assertEqual(s.layouts[self.bank], (8, 64, 32, 3264))
        self.assertEqual(precision(s.cfg), "4b")
        self.assertEqual(v41.placement(s, "auto", 100, 100 * v41.GB).mode, "hybrid")
        with self.assertRaises(MemoryError):
            v41.placement(s, "hybrid", 10, 10 * v41.GB)
        with self.assertRaises(ValueError):
            v41.placement(s, "resident", 100, 100 * v41.GB)

    def test_refuse_unindexed_engram(self):
        desc = self.store.cfg["omlx_deepseek_v41"]["engram_tables"][self.table]
        desc["weight_file"] = "../other"
        with self.assertRaisesRegex(ValueError, "indexed shard"):
            v41.validate(self.store)

    def test_refuse_wrong_expert_packing(self):
        self.store.index.pop(self.bank + ".w3.scales")
        with self.assertRaisesRegex(ValueError, "w3.scales"):
            v41.validate(self.store)
