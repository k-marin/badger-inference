import json
import unittest
from unittest.mock import Mock

from badger_inference.adapters import deepseek_agent as agent

try:
    from mlx_vlm.models.deepseek_v4 import encoding_dsv4
except ImportError:
    encoding_dsv4 = None


@unittest.skipIf(encoding_dsv4 is None, "Requires the installed V4 runtime")
class Agent(unittest.TestCase):
    def setUp(self):
        self.tools = {"create": dict(name="create", description="Write file", parameters={
            "type": "object", "required": ["path"], "properties": {"path": {"type": "string"}}})}
        self.frame = (agent.OPEN + '\n<｜DSML｜invoke name="create">\n'
                      '<｜DSML｜parameter name="path" string="true">index.html</｜DSML｜parameter>\n'
                      '</｜DSML｜invoke>\n' + agent.CLOSE)

    def test_stream_and_result_history(self):
        call, = agent.response(iter(self.frame), self.tools)
        self.assertEqual(json.loads(call["function"]["arguments"]), {"path": "index.html"})
        tok = Mock()
        agent.prepare(tok, dict(messages=[
            dict(role="user", content="Create index.html"),
            dict(role="assistant", content="", tool_calls=[call]),
            dict(role="tool", tool_call_id=call["id"], content="Created successfully")],
            tools=[dict(type="function", function=self.tools["create"])]))
        prompt = tok.encode.call_args.args[0]
        self.assertIn("Created successfully", prompt)
        self.assertIn('string="true">index.html', prompt)

    def test_reject_invalid_call(self):
        for text in [self.frame[:-1], self.frame.replace("create", "shell"),
                     self.frame.replace("path", "filename")]:
            with self.assertRaises(ValueError):
                list(agent.response(iter(text), self.tools))

    def test_example_stays_text(self):
        text = "```\n" + self.frame + "\n```"
        self.assertEqual(list(agent.response(iter(text), self.tools)), [text])

    def test_create_only_excludes_shell(self):
        self.tools["create"]["parameters"]["properties"]["file_text"] = {"type": "string"}
        tok = Mock()
        _, _, tools = agent.prepare(tok, dict(messages=[dict(role="user",
            content="Create three files. No commands, no testing.")],
            tools=[dict(type="function", function=self.tools["create"]),
                   dict(type="function", function={"name": "bash"})]))
        self.assertEqual(list(tools), ["create"])

    def test_single_write_returns_before_the_second_file(self):
        def pieces():
            yield self.frame.split(agent.CLOSE)[0]
            self.fail("Wait for the editor after one complete invocation")
        call, = agent.response(pieces(), self.tools, single_create=True)
        self.assertEqual(call['function']['name'], 'create')

    def test_loop_stops_without_emitting_a_call(self):
        with self.assertRaisesRegex(ValueError, "Repetitive"):
            list(agent.response([agent.OPEN, ("repeated line " * 20 + "\n") * 8], self.tools))

    def test_duplicate_create_blocked_within_turn(self):
        call, = agent.response(iter(self.frame), self.tools)
        history = [dict(role="assistant", tool_calls=[call]),
                   dict(role="tool", content="Created")]
        with self.assertRaises(ValueError):
            agent.prevent_duplicate(dict(messages=history), call)
        history.append(dict(role="user", content="New task"))
        agent.prevent_duplicate(dict(messages=history), call)
