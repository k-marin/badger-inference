"""Conservative, request-local checks for compact agent tool dispatch."""

import json
import re

from .protocol import clean

_SHELL = {"bash", "shell", "run_command", "run_in_terminal", "execute_command"}
_CHECK = re.compile(r"(?i)\b(?:verify|verifier|validate|check|test|pytest|unittest|vitest|jest)\b")
_STOP = re.compile(r"(?i)\bstop (?:on|after|when|once) (?:a |the |it |tests? |checks? )?(?:pass(?:es|ed)?|success)\b")
_REPEAT = re.compile(r"(?i)\b(?:twice|thrice|repeat|multiple times|\d+ times|never stop|not stop|don't stop)\b")
_REPAIR = re.compile(r"(?is)\b(?:repair|fix|change|edit)\b.{0,160}\b(?:retry|rerun)\b")
_RETRY_LIMITS = {f"the {word} failed retry": n for n, word in
                 enumerate(("first", "second", "third", "fourth", "fifth"), 1)}


def _arguments(function):
    args = function.get("arguments")
    return json.loads(args) if isinstance(args, str) else args


def _last_call(body):
    """Only consider a single call paired with its immediately following result."""
    messages = body.get("messages", [])
    if len(messages) < 3 or body.get("tool_choice", "auto") not in (None, "auto"):
        return None
    assistant, result = messages[-2:]
    calls = assistant.get("tool_calls") or []
    if (assistant.get("role") != "assistant" or result.get("role") != "tool"
            or len(calls) != 1 or not result.get("tool_call_id")
            or calls[0].get("id") != result["tool_call_id"]):
        return None
    return calls[0]["function"], result.get("content") or ""


def _task(body):
    return next((clean(m.get("content") or "") for m in reversed(body["messages"][:-2])
                 if m.get("role") == "user"), "")


def _command_task(content):
    # OpenCode can quote a multiline positional argument and escape every
    # double quote inside it. Decode only for matching, never for execution.
    task = clean(content).strip()
    if task.startswith('"') and task.endswith('"') and '\\"' in task:
        task = task[1:-1].replace('\\"', '"')
    return task


def premature_check(body, proposed):
    """Protect an explicitly one-shot final check before work has even begun.

    A permission denial can list the allowed check as the only shell command.
    That is not evidence that any requested file was created. Leave existing
    projects, baseline tests and ambiguous histories alone.
    """
    function = proposed.get("function", {})
    if function.get("name") not in _SHELL or body.get("tool_choice", "auto") not in (None, "auto"):
        return False
    args = _arguments(function)
    command = args.get("command") if isinstance(args, dict) else None
    if not isinstance(command, str) or not _CHECK.search(command) or "\n" in command:
        return False
    messages = body.get("messages", [])
    for i in range(len(messages) - 1, -1, -1):
        if messages[i]["role"] == "user":
            break
    else:
        return False
    if i != len(messages) - 1:
        # Require a single, explicitly denied first action. Any other history
        # could include a file change or a request for an actual retry.
        last = _last_call(body)
        if (i != len(messages) - 3 or not last or last[0]["name"] not in _SHELL
                or "prevents you from using this specific tool call" not in clean(last[1])):
            return False
    task = _command_task(messages[i].get("content") or "")
    before, sep, after = task.partition("\n" + command + "\n")
    return bool(sep and re.match(r"(?i)^(?:please )?(?:create|build|make)\b", before)
                and re.search(r"(?i)\bcreate\b.{0,50}\bfiles?\b", before)
                and re.search(r"(?i)\brun (?:exactly )?this command once:?\s*$", before)
                and not re.search(r"(?i)\b(?:baseline|before|preflight|first run)\b", before)
                and command + " --retry" in after.splitlines() and _REPAIR.search(after))


def terminal_report(body):
    """Enforce an explicit stop instruction for a user-specified check.

    Trust neither an exit code nor a model's claim of success. Require the
    command on a line of its own and an unambiguous tool verdict. A failed
    retry must identify its number so truncated history cannot exhaust a budget.
    """
    previous = _last_call(body)
    if not previous or previous[0]["name"] not in _SHELL:
        return None
    function, outcome = previous
    args = _arguments(function)
    command = args.get("command") if isinstance(args, dict) else None
    if not isinstance(command, str) or not _CHECK.search(command) or re.search(r"[\n;&|`<>]", command):
        return None
    task = _command_task(_task(body))
    if _REPEAT.search(task) or command.removesuffix(" --retry") not in task.splitlines():
        return None
    outcome = clean(outcome).strip()
    stops = re.findall(r"(?im)(?:^|[.!?]\s+)stop on ([^.!?]{1,96})(?:[.!?]|$)", task)
    verdicts = re.findall(r"(?m)^(PASS|FAIL|BLOCKED)\b(.*)$", outcome)
    if len(stops) != 1 or len(verdicts) != 1:
        return None
    conditions = set(re.split(r",\s*(?:or\s+)?|\s+or\s+", stops[0].lower()))
    limits = conditions - {"pass", "blocked"}
    if len(limits) > 1 or not limits.issubset(_RETRY_LIMITS):
        return None
    status, tail = verdicts[0]
    count = re.fullmatch(r" retries (0|[1-9]\d{0,2})(?: report .+)?", tail)
    retry = command.endswith(" --retry")
    if retry and "--retry" not in task:
        return None
    if count and (int(count[1]) > 0) != retry:
        return None
    if status == "FAIL":
        if not count or not limits or int(count[1]) != _RETRY_LIMITS[limits.pop()]:
            return None
    elif status.lower() not in conditions:
        return None
    elif status == "PASS" and ((tail and not count) or re.search(
            r"(?i)\b(?:fail(?:ed|ures?)?|errors?|blocked|exit code [1-9]\d*)\b", outcome)):
        return None
    retries = f" ({count[1]} {'retry' if count[1] == '1' else 'retries'})" if count else ""
    report = f"Verification reported {status}{retries}. No further tool ran."
    if status != "PASS":
        # Quote only the relevant diagnostics, never replay arbitrary shell output.
        errors = [line for line in outcome.splitlines() if re.search(r"\b(?:FAIL|BLOCKED)\b", line)
                  and not line.startswith("FAIL retries ")]
        if errors:
            report += "\n\n" + "\n".join("    " + line[:240] for line in errors[:8])
    return report


def redundant(body, proposed):
    """Catch immediate repeats after a denial or a constrained check.

    A new user message, another action (including a repair), parallel tools,
    or an ambiguous result invalidates the evidence. Never execute shell text.
    """
    previous = _last_call(body)
    if not previous:
        return False
    old, outcome = previous
    new = proposed.get("function", {})
    if old["name"] != new.get("name"):
        return False
    before, after = _arguments(old), _arguments(new)
    if not isinstance(before, dict) or not isinstance(after, dict):
        return False
    outcome = clean(outcome).strip()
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
    task = _task(body)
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
