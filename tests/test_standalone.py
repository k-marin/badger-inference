import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from badger_inference import config, download
from badger_inference.adapters import deepseek_portable as portable
from badger_inference.adapters import dsml


class Standalone(unittest.TestCase):
    def test_starter_profile_names(self):
        import json
        examples = json.loads(config.EXAMPLES.read_text())
        for short in ("qwen-coder", "muse-spark"):
            full = config.resolve_alias(short, examples)
            self.assertEqual(full, "-".join(Path(examples[full]["path"]).parts[-2:]))
            self.assertEqual(config.resolve_alias(short, [short, full]), short)
            self.assertEqual(config.resolve_alias(short, ["qwen-coder-fast"]), short)

    def test_flash_shortcut_only_selects_jundot_q4(self):
        q4 = "Jundot-Qwen3.8-Flash-Next-oQ4e-mtp"
        q8 = "mlx-community-Qwen3.8-Flash-Next-oQ8e-mtp"
        self.assertEqual(config.resolve_alias("flash-next", [q4, q8]), q4)
        self.assertEqual(config.resolve_alias("flash-next", [q8]), "flash-next")
        self.assertEqual(config.resolve_alias("flash-next", ["flash-next", q4]), "flash-next")
        self.assertEqual(config.resolve_alias(q8, [q4, q8]), q8)

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.models = self.root / "models"
        self.omlx = self.root / "omlx"
        self.enterContext(patch.object(config, "ROOT", self.models))
        self.enterContext(patch.object(config, "OMLX_ROOT", self.omlx))
        self.enterContext(patch.object(download, "ROOT", self.models))
        self.enterContext(patch.dict(os.environ, BADGER_INCLUDE_OMLX="1"))
        self.fetch = self.enterContext(patch("huggingface_hub.snapshot_download"))

    def test_discovery(self):
        for path in (self.models, self.omlx):
            path.mkdir()
            (path / "config.json").write_text("{}")
        self.assertEqual(list(config.discover()), [self.models, self.omlx])
        os.environ["BADGER_INCLUDE_OMLX"] = "0"
        self.assertEqual(list(config.discover()), [self.models])
        self.assertEqual(list(config.discover(self.omlx)), [self.omlx])

    def test_download(self):
        def fetch(local_dir, **options):
            self.assertEqual(options["revision"], "abc123")
            self.assertNotIn("*.py", options["allow_patterns"])
            local_dir.mkdir()
            (local_dir / "config.json").write_text("{}")
            (local_dir / "model.safetensors").touch()

        self.fetch.side_effect = fetch
        self.assertEqual(download.download("Org/Test", "abc123"), self.models / "Org/Test")
        with self.assertRaises(ValueError):
            download.download("Org/Test")
        self.fetch.assert_called_once()

    def test_reject_paths_and_clean_partial_download(self):
        self.models.mkdir()
        (self.models / "Link").symlink_to(self.root)
        for repo in ("../Test", "Org/..", "Org/Test/More", "/Test", "Link/Test"):
            with self.assertRaises(ValueError):
                download.download(repo)
        self.fetch.assert_not_called()
        with self.assertRaises(ValueError):
            download.download("Org/Test")
        self.assertEqual(list((self.models / "Org").iterdir()), [])

    def test_cache_bound(self):
        store = SimpleNamespace(layouts={"p": (3, 1, 1, 8)}, tensor=Mock())
        bank = portable.Bank(store, "p", 2)
        first = bank.row(0)
        bank.row(1)
        self.assertIs(bank.row(0), first)
        bank.row(2)
        self.assertEqual(list(bank.slot_of), [0, 2])
        self.assertEqual((bank.hits, bank.misses), (1, 3))
        with self.assertRaises(IndexError):
            bank.row(3)

    def test_typed_parameters(self):
        block = ('<｜DSML｜ invoke name="read"><｜DSML｜ parameter name="lines" string="false">'
                 '[1,2]</｜DSML｜ parameter></｜DSML｜ invoke>')
        self.assertEqual(dsml.parse_tool_call(block)[0]["arguments"], '{"lines": [1, 2]}')

    def test_grouped_mxfp4_matches_individual_experts(self):
        import mlx.core as mx
        import numpy as np

        rng = np.random.default_rng(42)
        matrices = {}
        for proj in ("w1", "w2", "w3"):
            source = mx.array(rng.normal(size=(3, 64, 64)).astype(np.float32) / 8)
            packed, scales = mx.quantize(source, group_size=32, bits=4, mode="mxfp4")
            matrices[proj] = {"weight": np.asarray(packed), "scales": np.asarray(scales)}

        def tensor(key, i):
            _, proj, field = key.split(".")
            return matrices[proj][field][i]

        bank = portable.Bank(SimpleNamespace(layouts={"p": (3, 64, 64, 0)}, tensor=tensor), "p", 2)
        routed = portable.Routed(bank, lambda up, gate, score: up * gate * score)
        x = mx.array(rng.normal(size=(1, 3, 64)).astype(np.float32))
        ids = mx.array([[[2, 0], [0, 2], [1, 0]]], mx.uint32)
        scores = mx.array([[[0.1, 0.9], [0.4, 0.6], [0.5, 0.5]]])
        actual = routed(x, ids, scores)
        for j, pair in enumerate(ids.tolist()[0]):
            for k, expert in enumerate(pair):
                def project(proj, value):
                    w = mx.array(matrices[proj]["weight"][expert])
                    scales = mx.array(matrices[proj]["scales"][expert])
                    return mx.quantized_matmul(value, w, scales, group_size=32, bits=4, mode="mxfp4")
                value = x[:, j]
                expected = project("w2", project("w3", value) * project("w1", value) * scores[0, j, k])
                np.testing.assert_allclose(np.asarray(actual[:, j, k]), np.asarray(expected),
                                           rtol=1e-4, atol=1e-5)
