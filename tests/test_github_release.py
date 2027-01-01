import runpy
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
skill = runpy.run_path(str(ROOT / ".agents/skills/github-release/scripts/next_version.py"))
next_version = skill["next_version"]
prefix = skill["PREFIX"]


class GitHubRelease(unittest.TestCase):
    def test_initial_and_numeric(self):
        self.assertEqual(next_version([]), "0.1.0")
        self.assertEqual(next_version([prefix + "0.4"]), "0.4.1")
        refs = [prefix + v for v in ["0.4.9", "0.4.10", "0.4.beta", "1.0.0/test"]]
        self.assertEqual(next_version(refs), "0.4.11")
        self.assertEqual(next_version(refs + ["refs/tags/v0.4.12-alpha"]), "0.4.13")
        self.assertEqual(next_version(refs, "minor"), "0.5.0")
        self.assertEqual(next_version(refs, "major"), "1.0.0")

    def test_limit(self):
        with self.assertRaises(ValueError):
            next_version([prefix + "1.0.1000"])
