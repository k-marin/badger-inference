import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from badger_inference.adapters import ADAPTERS, vlm
from badger_inference.checkpoint import Store
from badger_inference.onboard import suggest


class TestVLM(unittest.TestCase):
    def test_projection_names(self):
        idx = {
            "language_model.model.layers.1.self_attn.forget_gate.f_b_proj.weight": 1,
            "language_model.model.layers.1.self_attn.conv1d.weight": 2,
            "vision_model.weights": 3,
            "language_model.mtp.0.weight": 4,
        }
        self.assertEqual(
            vlm.text_index("glm5_next", idx),
            {
                "model.layers.1.self_attn.f_b_proj.weight": 1,
                "model.layers.1.self_attn.qkv_conv.conv.weight": 2,
            },
        )
        self.assertEqual(
            vlm.text_index("deepseek_v4", {"mtp.0.w": 1, "model.embed": 2}), {"model.embed": 2}
        )
        with self.assertRaises(ValueError):
            vlm.text_index("glm5_next", {"language_model.model.a": 1, "model.a": 2})

    def test_quantization(self):
        s = Store.__new__(Store)
        s.family = "deepseek_v4"
        s.cfg = {"quantization": {"mode": "mxfp8", "bits": 8, "group_size": 32}}
        self.assertEqual(s.quant("model.layers.0.attn.wkv")["mode"], "mxfp8")
        with self.assertRaises(ValueError):
            s.quant("model.layers.0.ffn.switch_mlp.up_proj")
        s.family = "glm5_next"
        s.index = {}
        s.cfg = {
            "quantization": {
                "bits": 2,
                "group_size": 64,
                "language_model.model.layers.3.mlp.switch_mlp.up_proj": {"bits": 3},
            }
        }
        self.assertEqual(s.quant("model.layers.3.mlp.switch_mlp.up_proj")["bits"], 3)
        self.assertEqual(s.quant("model.layers.4.mlp.switch_mlp.up_proj")["bits"], 2)
        self.assertEqual(
            vlm.sources(s, "attn.qkv_proj"), ["attn.q_proj", "attn.k_proj", "attn.v_proj"]
        )

    @patch("badger_inference.onboard.next_port", return_value=18103)
    def test_setup(self, _):
        s = SimpleNamespace(
            root=Path("/tmp/GLM 5.3").resolve(),
            adapter=ADAPTERS["glm5_next"],
            cfg={"text_config": {"max_position_embeddings": 4096}},
        )
        alias, p = suggest(s, {})
        self.assertEqual(alias, "glm-5-3")
        self.assertEqual(p["input"] + p["output"], 4096)
        self.assertEqual(p["batch"], 512)
        with self.assertRaises(ValueError):
            suggest(s, {alias: p})
        s.adapter = ADAPTERS["mixtral"]
        with self.assertRaises(ValueError):
            suggest(s, {})
