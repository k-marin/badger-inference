import json
import unittest
from unittest.mock import Mock

from badger_inference.adapters import ADAPTERS, qwen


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

    def test_flash_thinking_opt_in(self):
        chat = Mock()
        chat.apply_chat_template.return_value = [1]
        body = dict(messages=[dict(role="user", content="hello")])
        for with_tools in (False, True):
            if with_tools:
                body["tools"] = [dict(type="function", function=self.tools["view"])]
            qwen.prepare(chat, body, flash=True)
            self.assertFalse(chat.apply_chat_template.call_args.kwargs["enable_thinking"])
            for effort in ("low", "medium", "xhigh"):
                qwen.prepare(chat, body, flash=True, compact=True, effort=effort)
                kwargs = chat.apply_chat_template.call_args.kwargs
                self.assertTrue(kwargs["enable_thinking"])
                self.assertEqual(kwargs["reasoning_effort"], effort)
        with self.assertRaises(ValueError):
            qwen.prepare(chat, body, flash=True, effort="invalid")
        body["tool_choice"] = "required"
        chat.encode.return_value = [2]
        ids, _, _ = qwen.prepare(chat, body, flash=True, effort="xhigh")
        self.assertFalse(chat.apply_chat_template.call_args.kwargs["enable_thinking"])
        self.assertEqual(ids, [1, 2])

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

    def test_flash_retry_reports_declared_type_without_rejected_values(self):
        chat = Mock()
        chat.apply_chat_template.return_value = [1]
        body = dict(messages=[dict(role="user", content="Read the note")],
                    tools=[dict(type="function", function=self.tools["view"])])
        with self.assertRaises(qwen.InvalidArguments) as rejected:
            qwen.parse(self.xml.replace("12", "PRIVATE_VALUE"), self.tools)
        qwen.prepare(chat, body, flash=True, retry=rejected.exception)
        feedback = chat.apply_chat_template.call_args.args[0][-1]["content"]
        self.assertIn('"line":"integer"', feedback)
        self.assertNotIn("Missing required keys", feedback)
        self.assertNotIn("PRIVATE_VALUE", feedback)

    def test_split(self):
        self.assertEqual(qwen.split("Read\n<tool_"), ("Read\n", None))
        self.assertEqual(qwen.split("Read\n<tool_call>" + self.xml), ("Read\n", self.xml))
        self.assertIsNone(qwen.split("```xml\n<tool_call>\n```")[1])

    def test_flash_tools_and_history(self):
        self.assertTrue(ADAPTERS["qwen4_exp"].tools)
        chat = Mock()
        chat.apply_chat_template.return_value = [1]
        chat.encode.return_value = [2]
        body = dict(
            messages=[
                dict(role="system", content="Workspace"),
                dict(role="developer", content="Read only"),
                dict(role="user", content="Read the note"),
            ],
            tools=[dict(type="function", function=self.tools["view"])],
            tool_choice=dict(type="function", function=dict(name="view")),
        )
        ids, choice, available = qwen.prepare(chat, body, flash=True)
        self.assertEqual((ids, choice, set(available)), ([1, 2], ("required",), {"view"}))
        chat.encode.assert_called_once_with(qwen.OPEN, add_special_tokens=False)
        args = chat.apply_chat_template.call_args
        self.assertEqual([m["role"] for m in args.args[0]], ["system", "user"])
        self.assertTrue(args.args[0][0]["content"].startswith("Workspace\n\nRead only"))
        self.assertIn('{"view":["path"]}', args.args[0][0]["content"])
        self.assertEqual(args.kwargs["tools"][0]["function"]["name"], "view")
        call = qwen.parse(self.xml, available)
        body["messages"].extend(
            [
                dict(role="assistant", content=None, tool_calls=[call]),
                dict(role="tool", tool_call_id=call["id"], content="SAMPLE"),
            ]
        )
        body["tool_choice"] = "none"
        _, choice, available = qwen.prepare(chat, body, flash=True)
        self.assertEqual((choice, available), (("none",), {}))
        args = chat.apply_chat_template.call_args
        self.assertEqual(args.kwargs["tools"], [])
        self.assertNotIn("Required names", args.args[0][0]["content"])
        self.assertEqual(args.args[0][-1]["name"], "view")
        self.assertIn("directly in chat", args.args[0][0]["content"])
        body["messages"][-1]["tool_call_id"] = "missing"
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            qwen.prepare(chat, body, flash=True)

    def test_flash_plain_prompt_and_retry(self):
        chat = Mock()
        chat.apply_chat_template.return_value = [5]
        body = dict(messages=[dict(role="user", content="create todo html js")])
        self.assertEqual(qwen.prepare(chat, body, flash=True), ([5], ("auto",), {}))
        self.assertEqual(chat.apply_chat_template.call_args.args[0], body["messages"])
        qwen.prepare(chat, body, retry=True, flash=True)
        self.assertIn("No tools", chat.apply_chat_template.call_args.args[0][0]["content"])

    def test_flash_streamed_xml(self):
        preface = "I will create a todo app.\n\n"
        payload = "<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>"
        for size in range(1, len(qwen.OPEN)):
            visible, pending = qwen.split(preface + qwen.OPEN[:size])
            self.assertEqual((visible, pending), (preface, None))
        visible, call = qwen.split(preface + qwen.OPEN + payload + qwen.CLOSE)
        self.assertEqual(visible, preface)
        with self.assertRaisesRegex(qwen.InvalidCall, "Unavailable"):
            qwen.parse(call.split(qwen.CLOSE)[0], self.tools)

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

    def test_flash_retry_keeps_history_prefix(self):
        chat = Mock()
        chat.apply_chat_template.return_value = [1]
        body = dict(messages=[
            dict(role="user", content="read"),
            dict(role="assistant", tool_calls=[dict(id="one", function=dict(
                name="view", arguments=dict(path="file")))]),
            dict(role="tool", tool_call_id="one", content="result"),
        ], tools=[dict(type="function", function=self.tools["view"])])
        for compact in (False, True):
            qwen.prepare(chat, body, flash=True, compact=compact)
            first = chat.apply_chat_template.call_args
            qwen.prepare(chat, body, flash=True, compact=compact, retry=True)
            retry = chat.apply_chat_template.call_args
            self.assertEqual(first.kwargs, retry.kwargs)
            self.assertEqual(first.args[0], retry.args[0][:-1])
            self.assertIn("path", retry.args[0][-1]["content"])
            self.assertEqual(len(body["messages"]), 3)

    def test_compact_write_feedback_uses_confirmed_sources(self):
        def write(path, source, outcome="Wrote file successfully."):
            args = json.dumps(dict(filePath=path, content=source))
            call = dict(id=path, function=dict(name="write", arguments=args))
            return [dict(role="assistant", tool_calls=[call]),
                    dict(role="tool", tool_call_id=path, content=outcome)]

        task = dict(role="user", content="Build a shopping cart.")
        markup = (
            '<section class="item" data-unit-cost="2"><button data-unit-cost="2"></button></section>'
            '<section class="item sale"><button data-unit-cost="3"></button></section>'
            '<script src="./cart.js" defer></script>'
        )
        source = """document.querySelectorAll('.item').forEach((row) => {
            const cost = Number(row.dataset.unitCost);
            show(cost);
        });"""
        page = write("shop/main.html", markup)
        script = write("shop/cart.js", source)
        chat = Mock()
        chat.apply_chat_template.return_value = [1]
        chat.encode.return_value = [2]

        def prepare(history, *, compact=True, choice="auto", retry=False):
            body = dict(messages=[task, *history], tool_choice=choice,
                        tools=[dict(type="function", function=dict(name="write"))])
            before = json.dumps(body)
            qwen.prepare(chat, body, flash=True, compact=compact, retry=retry)
            self.assertEqual(before, json.dumps(body))
            return chat.apply_chat_template.call_args.args[0]

        history = page + write("shop/layout.css", "body{}") + script
        messages = prepare(history)
        self.assertEqual(messages[1], task)
        note = messages[-1]["content"]
        self.assertTrue(note.startswith("Wrote file successfully."))
        self.assertIn("data-unit-cost", note)
        self.assertIn("1 of 2", note)
        self.assertIn("NaN", note)
        self.assertEqual(prepare(history, retry=True)[:-1], messages)
        self.assertEqual(prepare(script + page)[-1]["content"], note)
        read = [dict(role="assistant", tool_calls=[dict(
            id="peek", function=dict(name="read", arguments=dict(filePath="shop/main.html"))
        )]), dict(role="tool", tool_call_id="peek", content="...")]
        self.assertEqual(prepare(page + read + script)[-1]["content"], note)
        self.assertEqual(prepare(history + read)[:-2], messages)
        for options in (dict(compact=False), dict(choice="required"), dict(choice="none")):
            self.assertEqual(prepare(history, **options)[-1]["content"], script[-1]["content"])

        corrected = markup.replace('class="item sale"', 'class="item sale" data-unit-cost="3"')
        for case in (
            write("shop/main.html", corrected) + script,
            write("shop/main.html", markup, "Write failed") + script,
            page + write("other/cart.js", source),
            page + write("shop/unused.js", source),
            page + write("shop/cart.js", "// " + source),
            page + write("shop/cart.js", source.replace("unitCost", "unitCost ?? 0")),
            page + write("shop/cart.js", source.replace("const cost", "if (!row.dataset.unitCost) return; const cost")),
            page + [dict(role="user", content="New task")] + script,
            page + [dict(role="assistant", tool_calls=[dict(
                        id="fix", function=dict(name="edit", arguments=dict(filePath="shop/main.html"))
                    )]),
                    dict(role="tool", tool_call_id="fix", content="Edited")] + script,
        ):
            with self.subTest(case=case):
                self.assertEqual(prepare(case)[-1]["content"], case[-1]["content"])

    def test_flash_compact_preserves_subscription_and_tools(self):
        from pathlib import Path
        prompt = (Path(__file__).resolve().parents[1] / "docs/benchmark-pricing-page.txt").read_text()
        chat = Mock()
        chat.apply_chat_template.return_value = [1]
        body = dict(messages=[dict(role="system", content="Workspace rules"),
                              dict(role="user", content=prompt)],
                    tools=[dict(type="function", function=self.tools["view"])])
        qwen.prepare(chat, body, flash=True)
        standard = chat.apply_chat_template.call_args
        qwen.prepare(chat, body, flash=True, compact=True)
        compact = chat.apply_chat_template.call_args
        self.assertEqual(compact.kwargs, standard.kwargs)
        self.assertEqual(compact.args[0][1:], [dict(role="user", content=prompt)])
        self.assertEqual(compact.args[0][0]["role"], "system")
        system = compact.args[0][0]["content"]
        self.assertTrue(system.startswith(standard.args[0][0]["content"]))
        self.assertIn("all requested behavior", system)
        import tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            "os.environ", BADGER_AGENT_JSDOM=tmp, BADGER_AGENT_DOM_HELPER=""
        ):
            qwen.prepare(chat, body, compact=True, flash=True)
            self.assertNotIn(tmp, chat.apply_chat_template.call_args.args[0][0]["content"])
            (Path(tmp) / "package.json").write_text("{}")
            qwen.prepare(chat, body, compact=True, flash=True)
            self.assertIn(tmp, chat.apply_chat_template.call_args.args[0][0]["content"])
            helper = Path(tmp) / "open.cjs"
            helper.touch()
            with patch.dict("os.environ", BADGER_AGENT_DOM_HELPER=str(helper)):
                qwen.prepare(chat, body, compact=True, flash=True)
                instructions = chat.apply_chat_template.call_args.args[0][0]["content"]
                self.assertIn(str(helper), instructions)
                self.assertEqual(instructions.count(tmp), 1)
            qwen.prepare(chat, body, flash=True)
            self.assertEqual(chat.apply_chat_template.call_args, standard)
        self.assertNotIn("single self-contained", system)
        self.assertEqual(body["messages"][0]["content"], "Workspace rules")
        body["tool_choice"] = "none"
        qwen.prepare(chat, body, flash=True)
        standard = chat.apply_chat_template.call_args
        qwen.prepare(chat, body, flash=True, compact=True)
        self.assertEqual(standard, chat.apply_chat_template.call_args)
