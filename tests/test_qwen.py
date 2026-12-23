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
