import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from badger_inference import listing


class ListingTest(unittest.TestCase):
    def test_list(self):
        root = Path("/tmp/library").resolve()
        model = root / "publisher" / "Large-Coder"
        data = {"coder": {"path": str(model)}}
        with (
            patch.object(listing, "profiles", return_value=data),
            patch.object(listing, "describe", return_value=("84.7", "8b", "compatible", "")),
            patch.object(listing, "server_state", return_value="stopped"),
            patch.object(
                listing, "discover", return_value=[model, root / "publisher" / "Small"]
            ),
            redirect_stdout(StringIO()) as output,
        ):
            listing.show(root)
            self.assertIn("./badger serve coder --vscode", output.getvalue())
            self.assertIn("publisher/Small", output.getvalue())
            self.assertIn("publisher/Large-Coder", output.getvalue())
            self.assertEqual(output.getvalue().count("Large-Coder"), 1)
            self.assertIn("alias: coder", listing.unknown("Large-Coder", data))

    def test_nested_downloads(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "publisher" / "nested" / "model"
            (model / "circuits").mkdir(parents=True)
            (model / "config.json").touch()
            (model / "circuits" / "extra.safetensors").touch()
            self.assertEqual(list(listing.discover(root)), [model])

    def test_size_order(self):
        root = Path("/tmp/library").resolve()
        with (
            patch.object(
                listing, "profiles", return_value={"alias": {"path": str(root / "mid")}}
            ),
            patch.object(listing, "server_state", return_value="stopped"),
            patch.object(listing, "discover", return_value=[root / "small", root / "large"]),
            patch.object(
                listing,
                "describe",
                side_effect=[
                    ("84.7", "8b", "compatible", ""),
                    ("16.8", "4b", "inspect only", ""),
                    ("128.5", "4b", "inspect only", ""),
                ],
            ),
            redirect_stdout(StringIO()) as out,
        ):
            listing.show(root, by_size=True)
            text = out.getvalue()
            self.assertLess(text.index("128.5"), text.index("84.7"))
            self.assertLess(text.index("84.7"), text.index("16.8"))

    def test_mixed_precision(self):
        self.assertEqual(
            listing.precision(dict(quantization=dict(bits=4, layer=dict(bits=2)))), "2/4b"
        )
