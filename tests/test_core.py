import json
import struct
import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from badger_inference import budget, config, vscode
from badger_inference.checkpoint import KEYS, Store


class Core(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.profile = dict(
            path=str(self.root), ram_gb=40, batch=2048, port=18100, input=8192, output=512
        )

    def test_duplicate_port(self):
        with self.assertRaises(ValueError):
            config.validate_profiles({"one": self.profile, "two": self.profile})

    def test_vscode(self):
        path = self.root / "providers.json"
        other = {"name": "other", "settings": ["unchanged"]}
        config.save(path, [other])
        original = path.read_bytes()
        with patch.object(vscode, "HOME", self.root):
            vscode.register("demo", self.profile, True, dry=True, path=path)
            self.assertFalse((self.root / "demo.key").exists())
            self.assertEqual(original, path.read_bytes())
            vscode.register("demo", self.profile, True, path=path)
            data = json.loads(path.read_text())
            self.assertEqual(data[0], other)
            self.assertEqual(
                data[1]["models"][0]["requestHeaders"]["X-Badger-Key"], vscode.token("demo")
            )
            self.assertEqual(
                vscode.register("demo", self.profile, True, path=path), "Already registered"
            )
            self.assertEqual(next((self.root / "backups").glob("*")).read_bytes(), original)
            vscode.register("demo", self.profile, True, remove=True, path=path)
            self.assertEqual(json.loads(path.read_text()), [other])

    def test_vscode_group_migration(self):
        path = self.root / "picker.json"
        other = {"name": "Other", "models": []}
        with patch.object(vscode, "HOME", self.root):
            vscode.register("one", self.profile, True, path=path)
            first = json.loads(path.read_text())[0]
            key = vscode.token("one")
            legacy = dict(first, name="Badger / one", apiKey=key)
            config.save(path, [other, legacy])
            second = dict(self.profile, port=18101)
            vscode.register("two", second, False, path=path)
            unchanged, group = json.loads(path.read_text())
            self.assertEqual(unchanged, other)
            self.assertEqual(group["name"], "Badger")
            one, two = group["models"]
            self.assertEqual(one, legacy["models"][0])
            self.assertNotEqual(one["requestHeaders"], two["requestHeaders"])
            self.assertNotEqual(group["apiKey"], key)
            self.assertNotEqual(one["url"], two["url"])
            vscode.register("two", second, True, path=path)
            self.assertEqual(len(json.loads(path.read_text())[1]["models"]), 2)
            vscode.register("two", second, True, remove=True, path=path)
            self.assertEqual(json.loads(path.read_text())[1]["models"], [one])

    def test_vscode_unrelated_provider_collision(self):
        path = self.root / "picker.json"
        config.save(path, [{"name": "Badger", "vendor": "other"}])
        original = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "different configuration"):
            vscode.register("demo", self.profile, True, path=path)
        self.assertEqual(original, path.read_bytes())

    def make_shard(self):
        config.save(
            self.root / "config.json",
            dict(
                model_type="qwen3_moe",
                num_experts=3,
                num_hidden_layers=1,
                quantization=dict(bits=4, group_size=32),
            ),
        )
        config.save(self.root / "tokenizer.json", {})
        head = {}
        payload = bytearray()
        for name in KEYS:
            w = name.endswith("weight")
            offset = len(payload)
            for i in range(3):
                payload.extend(bytes([i]) * (512 if w else 64))
            head["model.layers.0.mlp.switch_mlp." + name] = dict(
                dtype="U32" if w else "BF16",
                shape=[3, 32, 4 if w else 1],
                data_offsets=[offset, len(payload)],
            )
        raw = json.dumps(head).encode()
        (self.root / "model.safetensors").write_bytes(
            struct.pack("<Q", len(raw)) + raw + payload
        )

    def test_rows(self):
        self.make_shard()
        store = Store(self.root)
        self.addCleanup(store.close)
        store.validate()
        self.assertEqual(next(iter(store.layouts.values())), (3, 32, 32, 1920))
        key = store.prefixes[0] + KEYS[0]
        self.assertEqual(store.tensor(key, 1).tobytes(), bytes([1]) * 512)
        with self.assertRaises(IndexError):
            store.tensor(key, 3)
        store.cfg["quantization"]["bits"] = 2
        with self.assertRaises(ValueError):
            store.validate()

    def test_pressure(self):
        with (
            patch.object(budget, "profiles", return_value={"demo": self.profile}),
            patch.object(budget, "pressure", return_value=1) as pressure,
            patch.object(
                budget.psutil,
                "virtual_memory",
                return_value=SimpleNamespace(available=80 * budget.G),
            ),
            patch.object(budget.psutil, "swap_memory", return_value=SimpleNamespace(used=0)),
        ):
            b = budget.Budget("demo", 40, 15 * 2**20, 256, 10 * budget.G, False)
            b.pages = [
                SimpleNamespace(row_size=b.row_size, cache=OrderedDict.fromkeys(range(100)))
                for _ in range(62)
            ]
            b.tick(force=True)
            high = b.pages[0].cap
            self.profile["ram_gb"] = 32
            b.tick(force=True)
            self.assertLess(b.pages[0].cap, high)
            pressure.return_value = 2
            b.tick(force=True)
            cap = b.pages[0].cap
            b.tick(force=True)
            self.assertEqual(b.pages[0].cap, cap)
            pressure.return_value = 4
            b.tick(force=True)
            self.assertLess(b.pages[0].cap, cap)

    def test_metal_reserved_capacity_counts_once(self):
        with (
            patch.object(budget, "profiles", return_value={"demo": self.profile}),
            patch.object(budget, "pressure", return_value=1),
            patch.object(budget.psutil, "virtual_memory",
                         return_value=SimpleNamespace(available=80 * budget.G)),
            patch.object(budget.psutil, "swap_memory", return_value=SimpleNamespace(used=0)),
        ):
            b = budget.Budget("demo", 40, budget.GB, 64, 10 * budget.GB, False)
            b.pages = [SimpleNamespace(row_size=budget.GB, cache={}, capacity=20)]
            b.metal_rows = True
            b.tick(active=30 * budget.GB, force=True)
            self.assertEqual(b.pages[0].cap, 28)
            b.tick(active=32 * budget.GB, force=True)
            self.assertEqual(b.pages[0].cap, 26)
