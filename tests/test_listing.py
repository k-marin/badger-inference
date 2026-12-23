import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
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
            self.assertEqual(output.getvalue().count("Large-Coder"), 1)
            self.assertIn("alias: coder", listing.unknown("Large-Coder", data))

    def test_mixed_precision(self):
        self.assertEqual(
            listing.precision(dict(quantization=dict(bits=4, layer=dict(bits=2)))), "2/4b"
        )
