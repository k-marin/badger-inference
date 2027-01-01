"""Exercise V4.1 editor framing without loading a checkpoint or executing any tool."""

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from badger_inference.adapters import ADAPTERS, dsml

TOOL = dict(
    name="create",
    parameters={
        "type": "object",
        "properties": {"path": {"type": "string"}, "file_text": {"type": "string"}},
        "required": ["path", "file_text"],
        "additionalProperties": False,
    },
)
TOOLS = {"create": TOOL}
ARGS = dict(path="/tmp/example/index.html", file_text='<div id="app">✓</div>\n')
CALL = dict(name="create", arguments=json.dumps(ARGS))
BLOCK = (
    '<｜DSML｜ invoke name="create">\n'
    '<｜DSML｜ parameter name="path" string="true">/tmp/example/index.html</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="file_text" string="true">'
    + ARGS["file_text"]
    + '</｜DSML｜ parameter>\n</｜DSML｜ invoke>'
)
REPLY = dsml.OPEN + "\n" + BLOCK + "\n" + dsml.CLOSE


class TestDSML(unittest.TestCase):
    def setUp(self):
        self.chat = Mock()
        self.chat.apply_chat_template.return_value = [12, 13]
        self.body = {
            "messages": [dict(role="user", content="Create an example")],
            "tools": [dict(type="function", function=TOOL)],
        }

    @patch.dict("os.environ", BADGER_DEEPSEEK_WEB="1")
    def test_web_compact_preserves_task_and_tool_history(self):
        task = "Create three files: index.html, styles.css and script.js"
        self.body["messages"][0]["content"] = task
        for name in ("bash", "view", "other"):
            self.body["tools"].append(dict(type="function", function=dict(TOOL, name=name)))
        _, _, tools = dsml.prepare(self.chat, self.body, compact=True)
        self.assertEqual(set(tools), {"create", "view", "bash", "other"})
        self.assertEqual(self.chat.apply_chat_template.call_args.args[0][-1]["content"], task)
        self.assertIn("other", dsml.prepare(self.chat, self.body)[2])
        self.body["messages"].extend([
            dict(role="assistant", content=None, tool_calls=[dict(id="a", function=dict(CALL, name="other"))]),
            dict(role="tool", tool_call_id="a", content="ok"),
        ])
        self.assertIn("other", dsml.prepare(self.chat, self.body, compact=True)[2])

    def test_agent_history_and_schema(self):
        self.assertTrue(ADAPTERS["deepseek_v41"].tools)
        self.body["messages"].extend([
            dict(role="assistant", content=None, tool_calls=[dict(id="a", function=CALL)]),
            dict(role="tool", tool_call_id="a", content="created"),
        ])
        ids, choice, tools = dsml.prepare(self.chat, self.body)
        self.assertEqual((ids, choice), ([12, 13], ("auto",)))
        args, kwargs = self.chat.apply_chat_template.call_args
        self.assertFalse(kwargs["enable_thinking"])
        self.assertEqual(kwargs["tools"][0]["function"], tools["create"])
        messages = args[0]
        self.assertEqual(messages[-2]["tool_calls"][0]["function"]["arguments"], ARGS)
        self.assertEqual(messages[-1]["tool_call_id"], "a")
        self.assertEqual(messages[-1]["content"], "created")
        self.body["messages"][-1]["tool_call_id"] = "unknown"
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            dsml.prepare(self.chat, self.body)

    @patch.dict("os.environ", BADGER_DEEPSEEK_WEB="0")
    def test_compact_keeps_schema_and_client_instructions(self):
        self.body["messages"].insert(0, dict(role="system", content="Keep every file"))
        _, _, tools = dsml.prepare(self.chat, self.body, compact=True)
        messages = self.chat.apply_chat_template.call_args.args[0]
        self.assertIn("readable code", messages[2]["content"])
        self.assertIn("one complete file per response", messages[2]["content"])
        self.assertEqual([messages[1], messages[3]], self.body["messages"])
        self.assertEqual(tools["create"]["parameters"], TOOL["parameters"])
        dsml.prepare(self.chat, self.body)
        self.assertNotIn("readable code", self.chat.apply_chat_template.call_args.args[0][0]["content"])

    def test_file_boundary_needs_a_complete_first_invocation(self):
        first = "Creating.\n\n" + dsml.OPEN + "\n" + BLOCK
        self.assertEqual(dsml.file_boundary(first, TOOLS), "\n" + dsml.CLOSE)
        self.assertEqual(dsml.file_boundary(first + "\n", TOOLS), dsml.CLOSE)
        for text in (first[:-1], first.replace('name="create"', 'name="view"'),
                     "```xml\n" + first, first + "\n" + BLOCK, first + "\n<",
                     first.replace("</｜DSML｜ parameter>", "")):
            self.assertEqual(dsml.file_boundary(text, TOOLS), "")

    def test_system_boundary(self):
        prefix = [3] * 4096
        self.assertEqual(dsml.system_end(prefix + [7, 9, 7], 7), 4097)
        for ids in (prefix, prefix+[7], [3, 7, 8], [7]+prefix):
            self.assertEqual(dsml.system_end(ids, 7), 0)
        self.assertEqual(dsml.system_end(prefix, None), 0)
        self.assertEqual(dsml.system_end(prefix * 5 + [7, 9], 7), 12288)
        self.assertEqual(dsml.system_end(prefix * 5 + [7, 9], 7, 22528), 20481)

    def test_slot_source_fails_closed(self):
        from badger_inference.adapters.deepseek_metal import slot_source
        body = "float g4[4], u4[4]; uint e = uint(chosen[slot]);"
        self.assertIn("uint(resident[slot])", slot_source(body))
        for bad in ("", body + "chosen[1]", body + "scores[0]", body.replace("slot", "id")):
            with self.assertRaises(ValueError):
                slot_source(bad)


    def test_tool_choice(self):
        self.body["tool_choice"] = "none"
        self.assertFalse(dsml.prepare(self.chat, self.body)[2])
        self.body["tool_choice"] = dict(type="function", function={"name": "create"})
        self.assertEqual(dsml.prepare(self.chat, self.body)[1], ("required",))
        self.body["tool_choice"]["function"]["name"] = "shell"
        with self.assertRaisesRegex(ValueError, "Unknown"):
            dsml.prepare(self.chat, self.body)

    def test_pseudo_shell_never_executes_or_leaks(self):
        for tools in ({}, TOOLS, {"bash": {"name": "bash"}}):
            result = "".join(dsml.response(iter("Checking.\n\n<bash>\nls -la\n</bash>"), tools))
            self.assertTrue(result.startswith("Checking."))
            self.assertNotIn("<bash>", result)
            self.assertNotIn("ls -la", result)
            self.assertIn("tool", result)

    def test_code_examples_and_plain_text(self):
        text = "Example\n```xml\n" + REPLY + "\n<bash>ls</bash>\n```\nDone."
        self.assertEqual("".join(dsml.response(iter(text), TOOLS)), text)
        self.assertEqual(list(dsml.response(["text", None], {})), ["text", None])

    def test_truncated_and_disabled_calls(self):
        for pieces, tools in (([dsml.OPEN, BLOCK], TOOLS), ([REPLY], {}),
                              ([dsml.OPEN, BLOCK, None], TOOLS)):
            text = "".join(dsml.response(pieces, tools))
            self.assertNotIn("DSML", text)
            self.assertIn("tool", text)
        with self.assertRaises(dsml.InvalidCall):
            list(dsml.response([BLOCK, None], TOOLS, required=True))

    def test_output_limit_is_distinct_from_invalid_syntax(self):
        log = Mock()
        text = "".join(dsml.response([dsml.OPEN, BLOCK[:-20], None], TOOLS, limit=12288, log=log))
        self.assertIn("output limit of 12,288 tokens", text)
        self.assertIn("No call", text)
        self.assertNotIn(ARGS["path"], text + str(log.call_args))
        self.assertNotIn("output limit", "".join(dsml.response([dsml.OPEN, BLOCK[:-20]], TOOLS)))

    def test_real_parser(self):
        self.assertEqual(json.loads(dsml.parse(BLOCK, TOOLS)[0]["function"]["arguments"]), ARGS)
        self.assertEqual(len(dsml.parse(BLOCK + BLOCK, TOOLS)), 2)
        for bad in (BLOCK[:-1], BLOCK + "junk", BLOCK.replace('name="path"', 'name="file_text"')):
            with self.assertRaises(dsml.InvalidCall):
                dsml.parse(bad, TOOLS)

    def test_parser_contract(self):
        parser = Mock(return_value=[CALL])
        with patch.object(dsml, "parse_tool_call", parser):
            output = list(dsml.response(iter("Creating.\n\n" + REPLY), TOOLS))
            self.assertEqual("".join(output[:-1]), "Creating.\n\n")
            self.assertEqual(parser.call_args.args[0].strip(), BLOCK)
            self.assertEqual(json.loads(output[-1]["function"]["arguments"]), ARGS)
            self.assertTrue(output[-1]["id"].startswith("call_"))
            calls = list(dsml.response([BLOCK, dsml.CLOSE], TOOLS, required=True))
            self.assertEqual(calls[0]["function"]["name"], "create")

    def test_reject_entire_batch_on_bad_call(self):
        parser = Mock()
        with patch.object(dsml, "parse_tool_call", parser):
            for invalid in (dict(CALL, name="bash"), dict(CALL, arguments="{}"),
                            dict(CALL, arguments='{"path":1,"file_text":"x"}')):
                parser.return_value = [CALL, invalid]
                output = list(dsml.response([REPLY], TOOLS))
                self.assertTrue(all(isinstance(piece, str) for piece in output))
            parser.return_value = [CALL, CALL]
            with self.assertRaises(dsml.InvalidCall):
                dsml.parse(BLOCK, TOOLS, parallel=False)
            first, second = dsml.parse(BLOCK, TOOLS)
            self.assertNotEqual(first["id"], second["id"])


class FileDecoding(unittest.TestCase):
    def setUp(self):
        try:
            from badger_inference import server
        except ModuleNotFoundError as exc:
            if exc.name not in ("mlx", "mlx_lm"):
                raise
            self.skipTest("requires MLX runtime")
        self.server = server
        store = SimpleNamespace(family="deepseek_v41", reads=0, hits=0,
                                budget=SimpleNamespace(mode="resident", tick=Mock(), live=True))
        worker = Mock()
        worker.proc.pid = os.getpid()
        self.consumed = []
        self.first = "Creating.\n\n" + dsml.OPEN + "\n" + BLOCK

        def stream(*args, **kwargs):
            for char in self.first + "\n" + BLOCK + "\n" + dsml.CLOSE:
                self.consumed.append(char)
                yield ord(char)

        worker.tokens.side_effect = stream
        tok = Mock()
        tok.decode.side_effect = lambda ids, **kw: "".join(map(chr, ids))
        tok.encode.side_effect = lambda text, **kw: SimpleNamespace(ids=list(map(ord, text)))
        self.parser = Mock(return_value=[CALL])
        self.enterContext(patch.object(dsml, "parse_tool_call", self.parser))
        self.enterContext(patch.multiple(server, store=store, worker=worker, tok=tok, meter=None,
                                         stops={0}, log=Mock(), create=True))

    def decode(self, compact=True, limit=1024):
        return list(self.server.chat_response({}, [1], limit, ("auto",), TOOLS, compact))

    def test_compact_finishes_first_file_before_sampling_second(self):
        output = self.decode(limit=len(self.first + "\n" + dsml.CLOSE))
        self.assertEqual("".join(self.consumed), self.first)
        self.assertEqual(self.parser.call_args.args[0].strip(), BLOCK)
        self.assertEqual("".join(output[:-1]), "Creating.\n\n")
        self.assertEqual(json.loads(output[-1]["function"]["arguments"]), ARGS)

    def test_no_dispatch_on_invalid_arguments_or_short_budget(self):
        self.assertIn("output limit", "".join(self.decode(limit=len(self.first) + 1)))
        self.parser.assert_not_called()
        self.parser.return_value = [dict(CALL, arguments="{}")]
        self.assertIn("Invalid tool request", "".join(self.decode()))

    def test_standard_keeps_parallel_calls(self):
        self.parser.return_value = [CALL, CALL]
        output = self.decode(compact=False)
        self.assertEqual(self.parser.call_args.args[0].strip(), BLOCK + "\n" + BLOCK)
        self.assertEqual(sum(isinstance(x, dict) for x in output), 2)


@patch.dict("os.environ", BADGER_DEEPSEEK_WEB="1", BADGER_DEEPSEEK_VERIFY_GUIDE="1")
class PricingReview(unittest.TestCase):
    def setUp(self):
        from pathlib import Path
        task = (Path(__file__).resolve().parents[1]/"docs/benchmark-pricing-page.txt").read_text()
        self.history = [dict(role="user", content=task)]
        self.body = dict(messages=self.history, tools=[
            dict(type="function", function=dict(TOOL, name=name))
            for name in ("create", "view", "bash")])

    def render(self):
        chat = Mock()
        chat.apply_chat_template.return_value = [1]
        dsml.prepare(chat, self.body, compact=True)
        return chat.apply_chat_template.call_args.args[0][2:]

    def batch(self, name, *paths):
        calls = [dict(id=f"{len(self.history)}-{i}", function=dict(name=name,
                 arguments={"path": "/tmp/" + path})) for i, path in enumerate(paths)]
        self.history.append(dict(role="assistant", content="", tool_calls=calls))
        for call in reversed(calls):
            self.history.append(dict(role="tool", tool_call_id=call["id"], content="result"))

    def test_stable_replay_and_no_split_groups(self):
        self.batch("create", "index.html", "styles.css", "script.js")
        first = self.render()
        self.assertIn("focused pass", first[-1]["content"])
        self.assertEqual([m["role"] for m in first[-4:-1]], ["tool"]*3)
        for i in range(9):
            self.batch("view", "styles.css")
        replay = self.render()
        self.assertEqual(first, replay[:len(first)])
        self.assertEqual(sum(m["role"] == "system" for m in replay), 2)
        self.assertEqual(sum(m["role"] == "tool" for m in replay), 12)
        self.assertFalse(any(m["role"] == "system" for m in self.history))
        self.history.append(dict(role="user", content="Explain the plans"))
        self.assertFalse(any(m["role"] == "system" for m in self.render()))

    def test_no_verification_for_create_only(self):
        self.history[0]["content"] = "Create index.html, styles.css and script.js. Do not verify."
        self.batch("create", "index.html", "styles.css", "script.js")
        self.assertEqual(self.render()[-1]["role"], "tool")

    def test_review_once_per_phase_even_if_checks_fail(self):
        self.batch("create", "index.html", "styles.css", "script.js")
        self.batch("bash", "check")
        self.history[-1]["content"] = "Failed"
        self.batch("bash", "retry")
        self.batch("view", "styles.css")
        self.batch("view", "styles.css")
        self.batch("bash", "combined")
        result = self.render()
        self.assertEqual(sum("combined command" in m["content"] for m in result), 2)
        self.assertIn("Failed", [m["content"] for m in result])
        self.assertIn("concrete failure", result[-1]["content"])
