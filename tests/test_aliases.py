import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from badger_inference import onboard
from badger_inference.adapters import ADAPTERS


class ModelAliases(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.library = self.home / ".omlx" / "models"
        self.enterContext(patch.object(onboard, "ROOT", self.library))
        self.enterContext(patch.object(onboard, "next_port", return_value=18199))

    def suggest(self, path, override=None):
        model = SimpleNamespace(root=path, adapter=ADAPTERS["qwen3_next"], cfg={})
        alias, profile = onboard.suggest(model, {}, override)
        self.assertEqual(profile["path"], str(path))
        return alias

    def test_publisher_disambiguates_identical_download_names(self):
        name = "Qwen3-Coder-Next-8bit"
        for publisher in ("NexVeridian", "lmstudio-community"):
            self.assertEqual(self.suggest(self.library / publisher / name), f"{publisher}-{name}")

    def test_precision_and_variant_tags(self):
        path = self.library / "Jundot" / "GLM-5.3-Flash-oQ2.5e-mtp"
        self.assertEqual(self.suggest(path), "Jundot-GLM-5.3-Flash-oQ2.5e-mtp")
        self.assertEqual(self.suggest(path, "my-model"), "my-model")

    def test_local_conversion_and_unrelated_folder(self):
        name = "OBadger-Qwen3-Coder-Next-4bit"
        self.assertEqual(self.suggest(self.home / "models" / name), name)
        self.assertEqual(self.suggest(self.home / "downloads" / "My Model"), "my-model")

    def test_preserve_precision_on_long_names(self):
        path = self.library / "Publisher" / ("Model" * 20 + "-4bit")
        with self.assertRaisesRegex(ValueError, "--alias"):
            self.suggest(path)
        self.assertEqual(self.suggest(path, "Publisher-Model-4bit"), "Publisher-Model-4bit")
