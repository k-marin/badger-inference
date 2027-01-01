"""Badger must never route requests through the old external engine."""
import io
from contextlib import redirect_stderr
from unittest import TestCase

from badger_inference.__main__ import parser
from badger_inference.manager import launch


class NativeOnly(TestCase):
    def test_removed_options_fail_before_loading(self):
        cli = parser()
        for cmd in (["plan", "test"], ["run", "test", "hello"], ["serve", "test"]):
            for option in ("--splash", "--splash-api", "--splash-runtime=/tmp/test"):
                with self.subTest(cmd=cmd, option=option), redirect_stderr(io.StringIO()), \
                        self.assertRaises(SystemExit) as error:
                    cli.parse_args([*cmd, option])
                self.assertEqual(error.exception.code, 2)

    def test_stale_manager_settings_are_rejected(self):
        for option in ("--splash", "--splash-api", "--splash-runtime=/tmp/test"):
            with self.assertRaises(ValueError):
                launch("test", {"args": [option]})
