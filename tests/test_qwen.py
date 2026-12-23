import json
import unittest
from unittest.mock import Mock

from badger_inference.adapters import qwen


class TestQwen(unittest.TestCase):
    def setUp(self):
        self.tools = {
            "view": dict(
                name="view",
                parameters={
                    "type": "object",
                    "required": ["path"],
                    "properties": {"path": {"type": "string"}, "line": {"type": "integer"}},
                },
            )
        }
        self.xml = "<function=view>\n<parameter=path>\n007\n</parameter>\n<parameter=line>\n12\n</parameter>\n</function>"

    def test_schema(self):
        call = qwen.parse(self.xml, self.tools)
        self.assertEqual(json.loads(call["function"]["arguments"]), dict(path="007", line=12))
        for invalid in (
            self.xml.replace("view", "other"),
            self.xml.replace("12", "no"),
            self.xml[:-1],
        ):
            with self.assertRaises(ValueError):
                qwen.parse(invalid, self.tools)

    def test_split(self):
        self.assertEqual(qwen.split("Read\n<tool_"), ("Read\n", None))
        self.assertEqual(qwen.split("Read\n<tool_call>" + self.xml), ("Read\n", self.xml))
        self.assertIsNone(qwen.split("```xml\n<tool_call>\n```")[1])

    def test_result(self):
        chat = Mock()
        chat.apply_chat_template.return_value = [1]
        call = qwen.parse(self.xml, self.tools)
        body = dict(
            messages=[
                dict(role="user", content="read"),
                dict(role="assistant", content=None, tool_calls=[call]),
                dict(role="tool", tool_call_id=call["id"], content="OK"),
            ],
            tools=[dict(type="function", function=self.tools["view"])],
        )
        qwen.prepare(chat, body)
        messages = chat.apply_chat_template.call_args.args[0]
        self.assertEqual(messages[-2]["tool_calls"][0]["function"]["arguments"]["line"], 12)
        self.assertEqual(messages[-1]["name"], "view")

    def test_retry_keeps_tool_allowlist(self):
        chat = Mock()
        chat.apply_chat_template.return_value = [1]
        body = dict(
            messages=[dict(role="user", content="read")],
            tools=[dict(type="function", function=self.tools["view"])],
        )
        _, _, available = qwen.prepare(chat, body, retry=True)
        self.assertEqual(set(available), {"view"})
        self.assertIn("view", chat.apply_chat_template.call_args.args[0][-1]["content"])
        self.assertEqual(body["messages"][0]["content"], "read")
        with self.assertRaises(qwen.InvalidCall):
            qwen.parse(self.xml.replace("view", "other"), available)

    def test_compact_agent_preserves_tools_and_user_text(self):
        chat = Mock()
        chat.apply_chat_template.return_value = [1]
        body = dict(
            messages=[dict(role="user", content="Create a project")],
            tools=[dict(type="function", function=self.tools["view"])],
        )
        normal = qwen.prepare(chat, body)
        original = chat.apply_chat_template.call_args.args[0]
        self.assertEqual(qwen.prepare(chat, body, compact=True), normal)
        changed = chat.apply_chat_template.call_args.args[0]
        self.assertNotEqual(original[0], changed[0])
        self.assertEqual(original[1:], changed[3:])
        self.assertEqual([m["role"] for m in changed], ["system", "system", "system", "user"])
        body["messages"].insert(0, {"role": "system", "content": "Workspace rules"})
        qwen.prepare(chat, body, compact=True)
        revised = chat.apply_chat_template.call_args.args[0]
        self.assertEqual(changed[0], revised[0])
        self.assertTrue(revised[1]["content"].startswith("Workspace rules"))
        self.assertEqual(body["messages"][0]["content"], "Workspace rules")
        body["tool_choice"] = "none"
        qwen.prepare(chat, body)
        standard = chat.apply_chat_template.call_args
        qwen.prepare(chat, body, compact=True)
        self.assertEqual(chat.apply_chat_template.call_args, standard)
