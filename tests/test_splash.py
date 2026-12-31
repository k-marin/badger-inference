import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from badger_inference import splash
from badger_inference.__main__ import parser


class SplashTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        for file in ("engine/splash", "python/bin/python3", "install/launcher.py", "config.json"):
            path = self.root / file
            path.parent.mkdir(exist_ok=True, parents=True)
            path.touch()
        (self.root / "release.json").write_text(json.dumps(dict(version="1.9.3", commit=splash.RELEASE)))
        digest = self.enterContext(patch("badger_inference.splash.hashlib.sha256"))
        digest.return_value.hexdigest.return_value = (
            "2409575986f9ea24d455343eb469c0e6940def5edab1d1be503bb8eb4cc3b1b9")
        self.store = SimpleNamespace(root=self.root, dflash2=self.root / "model.safetensors")

    def parse(self, *flags):
        return parser().parse_args(["serve", "flash-next", "--dflash2", str(self.root),
                                    "--splash-runtime", str(self.root), *flags])

    def test_incompatible(self):
        for flags in (["--swift"], ["--cache-dir", "/tmp/cache"],
                      ["--persistent-cache", "--max-cache-disk", "0"], ["--splash-api", "--compact-agent"],
                      ["--vision"], ["--activations", "int8"], ["--verify-rows", "measured"], ["--decode-gap", "10"], ["--gpu-share", "0"]):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                splash.configure(self.parse(*flags), self.store, 0)
        (self.root / "release.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "1.9.3"):
            splash.configure(self.parse(), self.store, 0)

    def test_shared_cache_and_memory_controls(self):
        flags = ["--ple-memory", "1G", "--expert-memory", "32G", "--state-format", "bf16",
                 "--cached-states", "exact", "--max-cache-disk", "4G", "--idle-release", "15m",
                 "--cache-dir", str(self.root), "--persistent-cache"]
        for frontend in ([], ["--splash-api"]):
            splash.configure(self.parse(*frontend, *flags), self.store, 0)
            options = self.store.splash_options
            self.assertEqual(options.count("--persistent-cache"), 1)
            for key, value in zip(flags[:-1:2], flags[1::2]):
                expected = str(self.root.resolve()) if key == "--cache-dir" else value
                self.assertEqual(options[options.index(key) + 1], expected)
        with self.assertRaisesRegex(ValueError, "require --splash-runtime"):
            splash.configure(parser().parse_args(["serve", "flash-next", "--ple-memory", "1G"]),
                             self.store, 0)

    def test_full_api_auth_and_limits(self):
        args = self.parse("--splash-api", "--persistent-cache", "--gpu-share", "70",
                          "--max-concurrent-requests", "2", "--decode-gap", "10", "--kv-format", "bf16")
        splash.configure(args, self.store, 0)
        with patch.object(os, "execve") as launch:
            splash.serve_api(args, self.store, "flash-next", dict(input=50000, output=1024, port=1234),
                             95, "private")
        _, command, env = launch.call_args.args
        self.assertNotIn("private", command)
        self.assertEqual(env["SPLASH_API_KEY"], "private")
        for option, expected in [("--max-context", "51024"), ("--host", "127.0.0.1"),
                                 ("--gpu-share", "70"), ("--kv-format", "bf16"), ("--decode-gap", "10"),
                                 ("--max-concurrent-requests", "2")]:
            self.assertEqual(command[command.index(option) + 1], expected)
        self.assertIn("--persistent-cache", command)
        self.assertIn("--offline", command)

    def test_native_stream_passes_request_and_drains_on_cancel(self):
        from badger_inference.swift import SplashWorker

        store = SimpleNamespace(root=self.root, splash=self.root, splash_options=[],
                                dflash2=self.store.dflash2, mtp_depth=0)
        with patch("badger_inference.swift.subprocess.Popen") as launch:
            proc = launch.return_value
            proc.poll.return_value = None
            proc.stdout.readline.side_effect = ["ready 42", "prefill 2", "99", "101", "done",
                                                "prefill 1", "98", "done"]
            worker = SplashWorker(store, "flash-next", SimpleNamespace(gb=95), 512, False, 65536)
            stream = worker.tokens([14, 15], 32, [248044])
            self.assertEqual(next(stream), 99)
            stream.close()
            self.assertEqual(proc.stdin.write.call_args.args[0], "cancel\n")
            self.assertEqual(list(worker.tokens([18], 16, [])), [98])
            self.assertEqual(store.budget.worker_pid, 42)
            self.assertIn("65536", launch.call_args.args[0])
            self.assertIn("95000000000", launch.call_args.args[0])

    def test_shortcut_and_override_are_exclusive(self):
        args = parser().parse_args(["serve", "flash-next", "--splash"])
        self.assertEqual(args.splash_runtime.name, "splash-1.9.3-arm64-macos26")
        with self.assertRaisesRegex(ValueError, "concurrent"):
            splash.configure(self.parse("--max-concurrent-requests", "2"), self.store, 0)
        with self.assertRaisesRegex(ValueError, "require --splash-runtime"):
            splash.configure(parser().parse_args(["serve", "flash-next", "--splash-api"]), self.store, 0)
