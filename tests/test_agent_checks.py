import json
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, patch

from badger_inference.adapters import agent_checks, dsml, qwen


def call(command="make test", **args):
    return dict(id="one", type="function", function=dict(
        name="bash", arguments=json.dumps(dict(command=command, **args))))


def history(result="PASS", task="Stop on PASS. Repair before rerunning with --retry."):
    return dict(messages=[
        dict(role="user", content=task),
        dict(role="assistant", content="", tool_calls=[call()]),
        dict(role="tool", tool_call_id="one", content=result),
    ], tools=[dict(type="function", function=dict(name="bash"))])


class AgentChecks(unittest.TestCase):
    def test_redundant_verification(self):
        for outcome in ["PASS", "tests complete\nPASS all\n<shellId: 1 completed with exit code 0>",
                        "FAIL missing value", "FAIL\n<shellId: 0 completed with exit code 1>"]:
            for cmd in ("make test", "make test --retry"):
                self.assertTrue(agent_checks.redundant(history(outcome), call(cmd, description="again")))

    def test_ambiguous_or_different_requests_pass_through(self):
        for outcome in ("", "timeout", "PASS\nFAIL", "PASS but failed", "PASS\n<shellId: 2 completed with exit code 1>"):
            self.assertFalse(agent_checks.redundant(history(outcome), call()))
        for cmd in ("make test unit", "make test | head", "make lint"):
            self.assertFalse(agent_checks.redundant(history(), call(cmd)))
        self.assertFalse(agent_checks.redundant(history(), call(cwd="/elsewhere")))
        for task in ("Run tests twice.", "Run twice. Stop on PASS.", "Do not stop on PASS."):
            self.assertFalse(agent_checks.redundant(history(task=task), call()))
        self.assertFalse(agent_checks.redundant(history("FAIL", "Retry flaky tests"), call()))
        self.assertFalse(agent_checks.redundant(dict(history(), tool_choice="required"), call()))

    def test_denial_and_scope(self):
        body = history("The user denied permission.")
        body["messages"][1]["tool_calls"] = [call("inspect", description="original")]
        self.assertTrue(agent_checks.redundant(body, call("inspect", description="new")))
        self.assertFalse(agent_checks.redundant(body, call("inspect other")))
        body["messages"].append(dict(role="user", content="Try it now"))
        self.assertFalse(agent_checks.redundant(body, call("inspect")))

    def test_repair_parallel_and_mismatched_results(self):
        body = history("FAIL")
        body["messages"].extend([dict(role="assistant", tool_calls=[
            dict(id="fix", function=dict(name="edit", arguments={}))]),
            dict(role="tool", tool_call_id="fix", content="edited")])
        self.assertFalse(agent_checks.redundant(body, call("make test --retry")))
        body = history()
        body["messages"][1]["tool_calls"].append(call("other"))
        self.assertFalse(agent_checks.redundant(body, call()))
        body = history()
        body["messages"][-1]["tool_call_id"] = "different"
        self.assertFalse(agent_checks.redundant(body, call()))

    def test_direct_edit_guidance_requires_editor_and_compact_mode(self):
        from badger_inference.adapters.protocol import DIRECT_EDIT
        chat = Mock()
        chat.apply_chat_template.return_value = [1]
        for tool, compact, expected in [("view", True, False), ("edit", False, False),
                                        ("apply_patch", True, True), ("edit", True, True)]:
            body = history()
            body["messages"] = [dict(role="system", content="Client rules"), body["messages"][0]]
            body["tools"][0]["function"]["name"] = tool
            qwen.prepare(chat, body, compact=compact, flash=True)
            system = chat.apply_chat_template.call_args.args[0][0]["content"]
            self.assertTrue(system.startswith("Client rules"))
            self.assertEqual(DIRECT_EDIT in system, expected)

    def test_stable_schema_order_and_suffix_feedback(self):
        for adapter, opts in [(qwen, {"flash": True}), (qwen, {}), (dsml, {})]:
            chat = Mock()
            chat.apply_chat_template.return_value = [1]
            body = history()
            body["tools"].append(dict(type="function", function=dict(name="apply")))
            original = deepcopy(body)
            adapter.prepare(chat, body, compact=True, **opts)
            baseline = chat.apply_chat_template.call_args
            self.assertEqual(body, original)
            body["tools"].reverse()
            adapter.prepare(chat, body, compact=True, **opts)
            self.assertEqual(baseline, chat.apply_chat_template.call_args)
            if adapter is qwen:
                adapter.prepare(chat, body, compact=True, retry=qwen.RepeatedCall(), **opts)
                revised = chat.apply_chat_template.call_args
                self.assertEqual(revised.args[0][:-1], baseline.args[0])
                self.assertIn("duplicate call", revised.args[0][-1]["content"])
                self.assertEqual(revised.kwargs, baseline.kwargs)


try:
    from badger_inference import server
except ModuleNotFoundError as exc:
    if exc.name not in ("mlx", "mlx_lm"):
        raise
    server = None


@unittest.skipIf(server is None, "requires MLX runtime")
class DispatchTests(unittest.TestCase):
    def setUp(self):
        context = patch.object(server, "store", SimpleNamespace(family="qwen4_exp"), create=True)
        context.start()
        self.addCleanup(context.stop)

    def test_compact_duplicate_is_never_dispatched_and_repair_can_run(self):
        body = history("FAIL no such column")
        edit = dict(id="two", type="function", function=dict(name="edit", arguments="{}"))
        tools = {"edit": {}, "bash": {}}
        closed = []

        def duplicate():
            try:
                yield call("make test --retry")
            finally:
                closed.append(True)

        def repair():
            self.assertEqual(closed, [True])
            yield edit

        with patch.object(server, "generate", side_effect=[duplicate(), repair()]) as generate, \
             patch.object(server, "prepare", return_value=([2], ("auto",), tools)) as prepare, \
             patch.object(server, "INPUT", 20, create=True):
            result = list(server.chat_response(body, [1], 10, ("auto",), tools, compact=True))
            self.assertEqual(result, [edit])
            self.assertIsInstance(prepare.call_args.kwargs["retry"], server.qwen.RepeatedCall)
            self.assertTrue(generate.call_args.kwargs["agent"])

    def test_compact_duplicate_budget_and_opt_out(self):
        tools = {"bash": {}}
        with patch.object(server, "generate", side_effect=lambda *a, **kw: (x for x in [call()])) as gen, \
             patch.object(server, "prepare", return_value=([2], ("auto",), tools)), \
             patch.object(server, "INPUT", 20, create=True):
            output = list(server.chat_response(history(), [1], 10, ("auto",), tools, compact=True))
            self.assertEqual(gen.call_count, 2)
            self.assertIn("skipped", "".join(output))
            for mode, compact in (("required", True), ("auto", False)):
                result = list(server.chat_response(history(), [1], 10, (mode,), tools, compact))
                self.assertEqual(result, [call()])
