"""Conservative, request-local checks for compact agent tool dispatch."""

import json
import re

from .protocol import clean

_SHELL = {"bash", "shell", "run_command", "run_in_terminal", "execute_command"}
_CHECK = re.compile(r"(?i)\b(?:verify|verifier|validate|check|test|pytest|unittest|vitest|jest)\b")
_STOP = re.compile(r"(?i)\bstop (?:on|after|when|once) (?:a |the |it |tests? |checks? )?(?:pass(?:es|ed)?|success)\b")
_REPEAT = re.compile(r"(?i)\b(?:twice|thrice|repeat|multiple times|\d+ times|never stop|not stop|don't stop)\b")
_REPAIR = re.compile(r"(?is)\b(?:repair|fix|change|edit)\b.{0,160}\b(?:retry|rerun)\b")


def _arguments(function):
    args = function.get("arguments")
    return json.loads(args) if isinstance(args, str) else args


def redundant(body, proposed):
    """Catch immediate repeats after a denial or a constrained check.

    A new user message, another action (including a repair), parallel tools,
    or an ambiguous result invalidates the evidence. Never execute shell text.
    """
    messages = body.get("messages", [])
    if len(messages) < 3 or body.get("tool_choice", "auto") not in (None, "auto"):
        return False
    assistant, result = messages[-2:]
    calls = assistant.get("tool_calls") or []
    if (assistant.get("role") != "assistant" or result.get("role") != "tool"
            or len(calls) != 1 or not result.get("tool_call_id")
            or calls[0].get("id") != result["tool_call_id"]):
        return False
    old = calls[0]["function"]
    new = proposed.get("function", {})
    if old["name"] != new.get("name"):
        return False
    before, after = _arguments(old), _arguments(new)
    if not isinstance(before, dict) or not isinstance(after, dict):
        return False
    outcome = clean(result.get("content") or "").strip()
    denied = outcome in (
        "The user rejected this tool call. User feedback: The user denied permission.",
        "The user denied permission.",
    )
    if old["name"] not in _SHELL:
        return denied and before == after
    # Keep working directory, environment, timeout and execution options in the key.
    ignored = {"command", "description", "explanation"}
    if any(before.get(k) != after.get(k) for k in (before.keys() | after.keys()) - ignored):
        return False
    command, candidate = before.get("command"), after.get("command")
    if not isinstance(command, str) or not isinstance(candidate, str):
        return False
    if denied:
        return candidate == command
    if not _CHECK.search(command) or re.search(r"[\n;&|`<>]", command):
        return False
    task = next((clean(m.get("content") or "") for m in reversed(messages[:-2])
                 if m.get("role") == "user"), "")
    if candidate not in (command, command.removesuffix(" --retry") + " --retry"):
        return False
    # Require an explicit verdict. A zero exit code alone is not proof of a pass.
    if _REPEAT.search(task):
        return False
    if re.search(r"(?im)^FAIL\b", outcome):
        if re.search(r"(?im)^PASS\b", outcome):
            return False
        return bool("--retry" in task and _REPAIR.search(task))
    return bool(_STOP.search(task) and re.search(r"(?im)^PASS\b", outcome)
                and not re.search(r"(?i)\b(?:fail(?:ed)?|error|blocked|exit code [1-9]\d*)\b", outcome))
