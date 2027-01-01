import unittest
from unittest.mock import Mock, patch

from badger_inference.adapters import dsml, qwen

from badger_inference.__main__ import _compact_agent, parser


class CompactAgentTests(unittest.TestCase):
    def setUp(self):
        self.cli = parser()

    def test_supported_servers(self):
        for family in ("qwen4_exp", "qwen3_next", "deepseek_v41", "muse_spark"):
            for flags, expected in [
                ([], True),
                (["--vscode"], True),
                (["--compact-agent"], True),
                (["--no-compact-agent"], False),
            ]:
                with self.subTest(family=family, flags=flags):
                    args = self.cli.parse_args(["serve", "model", *flags])
                    self.assertIs(_compact_agent(args, family), expected)

    def test_unsupported_server(self):
        for flags in ([], ["--no-compact-agent"]):
            args = self.cli.parse_args(["serve", "model", *flags])
            self.assertFalse(_compact_agent(args, "deepseek_v4"))
        args = self.cli.parse_args(["serve", "model", "--compact-agent"])
        with self.assertRaisesRegex(ValueError, "--compact-agent requires"):
            _compact_agent(args, "deepseek_v4")

    def test_non_server_commands(self):
        for argv in (["plan", "model"], ["run", "model", "hello"]):
            self.assertFalse(_compact_agent(self.cli.parse_args(argv), "qwen4_exp"))

    @patch.dict("os.environ", BADGER_AGENT_DOM_HELPER="", BADGER_AGENT_JSDOM="")
    def test_quality_guidance_across_adapters(self):
        task = (
            "Create index.html, styles.css and script.js. Include a FAQ, navigation "
            "and animated SVG icons. Verify all interactions."
        )
        schema = dict(type="object", properties={
            "path": {"type": "string"}, "file_text": {"type": "string"},
        })
        body = dict(messages=[dict(role="user", content=task)], tools=[
            dict(type="function", function=dict(name=name, parameters=schema))
            for name in ("create", "view", "bash", "custom_verifier")
        ])
        for adapter, options, web in (
            (qwen, {"flash": True}, "0"), (qwen, {}, "0"),
            (dsml, {}, "0"), (dsml, {}, "1"),
        ):
            with self.subTest(adapter=adapter, options=options, web=web), patch.dict(
                "os.environ", BADGER_DEEPSEEK_WEB=web
            ):
                chat = Mock()
                chat.apply_chat_template.return_value = [1]
                baseline = adapter.prepare(chat, body, **options)
                standard = chat.apply_chat_template.call_args.args[0]
                self.assertFalse(any("Group related edits" in m["content"] for m in standard))
                result = adapter.prepare(chat, body, compact=True, **options)
                self.assertEqual(result[1:], baseline[1:])
                messages = chat.apply_chat_template.call_args.args[0]
                self.assertEqual(messages[-1], dict(role="user", content=task))
                guide = " ".join(m["content"] for m in messages if m["role"] == "system")
                self.assertIn("Group related edits", guide)
                self.assertIn("exact paths", guide)
                self.assertIn("design", guide)
                self.assertIn("accessibility", guide)
                self.assertIn("all requested behavior", guide)
                self.assertNotRegex(
                    guide, r"(?i)\d+ (?:source |short )?(?:tokens|lines|words)|"
                    r"single (?:short |self-contained )?|one self-contained|no CSS"
                )

    @patch.dict("os.environ", BADGER_AGENT_DOM_HELPER="", BADGER_AGENT_JSDOM="",
                BADGER_DEEPSEEK_WEB="0", BADGER_DEEPSEEK_VERIFY_GUIDE="0")
    def test_default_guidance_is_independent_of_task(self):
        tasks = (
            "Create index.html, styles.css and script.js with a FAQ and SVG icons.",
            "Fix a concurrency bug in a Swift package and run its tests.",
            "Review a SQL migration without changing files.",
            "Refactor a Python CLI and preserve its output format.",
        )
        for adapter, options in ((qwen, {"flash": True}), (qwen, {}), (dsml, {})):
            for name in ("create", "edit"):
                with self.subTest(adapter=adapter, options=options, tool=name):
                    chat = Mock()
                    chat.apply_chat_template.return_value = [1]
                    tool = dict(type="function", function=dict(name=name, parameters={
                        "type": "object", "properties": {"path": {"type": "string"}},
                    }))
                    prefix = None
                    for task in tasks:
                        body = dict(messages=[dict(role="user", content=task)], tools=[tool])
                        adapter.prepare(chat, body, compact=True, **options)
                        messages = chat.apply_chat_template.call_args.args[0]
                        self.assertEqual(messages[-1], dict(role="user", content=task))
                        guidance = [m["content"] for m in messages if m["role"] == "system"]
                        if prefix is None:
                            prefix = guidance
                        self.assertEqual(guidance, prefix)
                        text = " ".join(guidance)
                        self.assertIn("Group related edits", text)
                        self.assertNotRegex(text, r"(?i)\b(faqs?|navigation|svg|css|html|pricing|playwright)\b")
                        if name == "edit":
                            self.assertNotIn("use create", text)
