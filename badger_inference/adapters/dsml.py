"""DeepSeek V4.1 editor protocol. The client alone executes validated calls."""

import json
import os
import re

from . import protocol

OPEN = "<｜DSML｜ calls>"
CLOSE = "</｜DSML｜ calls>"
_INVOKE_END = "</｜DSML｜ invoke>"
# Tags copied from a shell transcript are never executable instructions.
_UNSUPPORTED = ("<bash>", "<tool_call>", "<function=", "<｜DSML｜ invoke")
_FRAME = re.compile(r"(?m)^[ \t]*(" + "|".join(map(re.escape, (OPEN, *_UNSUPPORTED))) + ")")


class InvalidCall(ValueError):
    pass


class TruncatedCall(InvalidCall):
    pass


def system_end(ids, marker, cap=12288):
    """Bound the anchor before workspace-specific context in long editor prompts."""
    if marker is None:
        return 0
    try:
        end = ids.index(marker) + 1
    except ValueError:
        return 0
    # Stop before the user at the latest. The first 12K commonly holds
    # shared tool schemas. Actual reuse always requires exact equality.
    return min(end, cap) if 512 <= end < len(ids) else 0


def system_cuts(early, end):
    """Avoid a second prefill for a short, volatile system tail."""
    if 0 < early < end:
        return (early, end) if end - early >= 1024 else (early,)
    return (end,)


def verification_guidance(messages, start, task):
    """Replay stable reminders at completed tool groups, never in a call/result pair."""
    expected = set(re.findall(r"(?i)\b[\w-]+\.(?:html|css|js)\b", task))
    result = messages[:start + 1]
    pending = {}
    written = set()
    attempted = set()
    reads = {}
    planned = False
    reminded = False
    review_due = False
    check_returned = False
    due = False
    for msg in messages[start + 1:]:
        result.append(msg)
        for call in msg.get("tool_calls", []):
            pending[call["id"]] = call["function"]
        if msg["role"] != "tool":
            continue
        func = pending.pop(msg["tool_call_id"], None)
        if not func:
            continue
        args = func["arguments"]
        if review_due and func["name"] in ("bash", "run_in_terminal"):
            check_returned = True
        path = args.get("path") or args.get("filePath")
        if isinstance(path, str) and path:
            if func["name"] == "create":
                written.add(path)
                attempted.add(os.path.basename(path))
            elif func["name"] in ("view", "read_file") and path in written:
                reads[path] = reads.get(path, 0) + 1
                if reads[path] == 2 and not reminded:
                    due = True
        if pending:
            continue
        if check_returned:
            result.append(dict(role="system", content=(
                "Review the actual tool results now. If the requested checks passed, give the "
                "final response now. Do not repeat checks already covered by a combined command. "
                "Report unavailable checks honestly. Continue only for a concrete failure, "
                "missing deliverable or outstanding required check that can still be performed.")))
            check_returned = review_due = False
        if due:
            result.append(dict(role="system", content=(
                "Repeated file inspection detected. Use the code and results already in context. "
                "Read more only for a specific unresolved issue. Finish remaining requested checks "
                "and report verified results and limitations briefly.")))
            review_due = True
            reminded = True
            due = False
        elif expected <= attempted and not planned:
            result.append(dict(role="system", content=(
                "Check the editor results for failures and missing files first. Once the requested "
                "writes succeed, group related checks into one focused pass where possible. "
                "Test interactions directly when permitted. Avoid rereading generated files in "
                "sections or repeating denied checks. Respect user constraints and approvals. "
                "Stop when done and distinguish observed results from untested behavior.")))
            review_due = True
            planned = True
    return result


def prepare(chat, body, *, compact=False):
    messages, choice, tools = protocol.normalize(body)
    if compact:
        tools = dict(sorted(tools.items()))
    # Streamed DSML includes a blank line before the calls block. The
    # template inserts that delimiter again when replaying tool history.
    for i, msg in enumerate(messages):
        if (msg.get("role") == "assistant" and msg.get("tool_calls")
                and isinstance(msg.get("content"), str) and msg["content"].endswith("\n\n")):
            messages[i] = dict(msg, content=msg["content"][:-2])
    if tools:
        guide = (
            "Use only the available functions via the native DSML calls format. "
            "Never print pseudo-calls such as shell tags. Wait for the editor's result "
            "before reporting success. Respect refusals and the user's constraints."
        )
        focused = False
        if compact and "create" in tools and os.getenv("BADGER_DEEPSEEK_WEB") == "1":
            request = protocol.creation_request(body, tools, application=True)
            if request and request[1] == "create":
                task = protocol.request_text(body["messages"][request[0]])
                focused = all(re.search(r"(?i)\b[\w-]+\." + ext + r"\b", task)
                              for ext in ("html", "css", "js"))
        if focused:
            if (os.getenv("BADGER_DEEPSEEK_VERIFY_GUIDE") == "1"
                    and not protocol.only_new_files(body, request)
                    and re.search(r"(?i)\b(?:verify|test|check)\b", task)
                    and not re.search(r"(?i)\b(?:do not|don't|never|no)\b[^.\n]*\b(?:verify|test|check)\b", task)):
                messages = verification_guidance(messages, request[0], task)
            guide += (" Use create with absolute paths for new files. Respect existing work. "
                      "Use view to check the workspace if necessary.")
        elif "create" in tools and not compact:
            guide += (
                " For a new, small standalone web app in an empty workspace, prefer one "
                "self-contained index.html in the workspace root unless directed otherwise. "
                "Use create with an absolute path and the complete contents. Prefer view "
                "to shell commands for directory listings. Keep the implementation concise. "
                "After a successful creation report the result briefly unless more is needed."
            )
        if body.get("parallel_tool_calls") is False:
            guide += " Call only one function per response."
        # Keep tool schemas in the initial system message. Preserve client instructions.
        messages.insert(0, dict(role="system", content=guide))
        if compact:
            # Keep this hint near the task, after long tool definitions. Never
            # change user text or insert a message between a call and its result.
            first = next((i for i, msg in enumerate(messages) if msg["role"] != "system"),
                         len(messages))
            hint = protocol.COMPACT_GUIDANCE
            if any(protocol.creation_schemas(tools)):
                hint += (
                    " For authorized new files, use the file creation tool with an absolute path."
                    " Create one complete file per response. Close the DSML calls block immediately"
                    " after that file. Wait for the editor result, then continue with the remaining"
                    " files. Do not repeat successful writes."
                )
            if focused:
                hint += " Check actual results against independent expected values when verifying."
            messages.insert(first, dict(role="system", content=hint))
    elif any(m["role"] == "system" for m in messages):
        guide = (
            "No tools are available this turn. Provide requested code directly in chat. "
            "Do not simulate calls or claim to have changed the workspace."
        )
        messages.insert(0, dict(role="system", content=guide))
    ids = chat.apply_chat_template(
        messages, tools=[dict(type="function", function=f) for f in tools.values()],
        tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False,
    )
    return list(ids), (choice,), tools


def split(text):
    """Hold partial line-start tags. Fenced code stays text, even if it contains DSML."""
    for match in _FRAME.finditer(text):
        before = text[:match.start()]
        if before.count("```") % 2 or before.count("~~~") % 2:
            continue
        if match[1] != OPEN:
            raise InvalidCall("Unsupported tool syntax")
        return before, text[match.end():]
    tail = text.rsplit("\n", 1)[-1].lstrip(" \t")
    if tail and any(tag.startswith(tail) for tag in (OPEN, *_UNSUPPORTED)):
        return text[:-len(tail)], None
    return text, None


def file_boundary(text, names):
    """Constrain the next decoder tokens only after a complete first file invocation."""
    if not text.endswith((_INVOKE_END, _INVOKE_END + "\n")):
        return ""
    _, block = split(text)
    if not block or not any(block.lstrip().startswith(f'<｜DSML｜ invoke name="{name}">\n')
                            for name in names):
        return ""
    if block.count("<｜DSML｜ invoke") != 1 or block.count(_INVOKE_END) != 1:
        return ""
    if not block.rstrip().endswith("</｜DSML｜ parameter>\n" + _INVOKE_END):
        return ""
    return CLOSE if text.endswith("\n") else "\n" + CLOSE


_INVOKE = re.compile(r'<｜DSML｜ invoke name="([^"<>\s]+)">')
_PARAMETER = re.compile(r'<｜DSML｜ parameter name="([^"<>]+)" string="(true|false)">')
_END_PARAM = "</｜DSML｜ parameter>"


def parse_tool_call(block):
    """Read complete DSML frames, preserving raw strings including code and newlines."""
    calls = []
    pos = 0
    while pos < len(block):
        if block[pos].isspace():
            pos += 1
            continue
        invoke = _INVOKE.match(block, pos)
        if not invoke:
            raise ValueError("Expected invocation")
        pos = invoke.end()
        args = {}
        while True:
            while pos < len(block) and block[pos].isspace():
                pos += 1
            if block.startswith(_INVOKE_END, pos):
                pos += len(_INVOKE_END)
                break
            param = _PARAMETER.match(block, pos)
            if not param or param[1] in args:
                raise ValueError("Invalid or duplicate parameter")
            end = block.find(_END_PARAM, param.end())
            if end < 0:
                raise ValueError("Unterminated parameter")
            raw = block[param.end():end]
            if "<｜DSML｜" in raw or "</｜DSML｜" in raw:
                raise ValueError("Nested DSML frame")
            args[param[1]] = raw if param[2] == "true" else json.loads(raw)
            pos = end + len(_END_PARAM)
        calls.append(dict(name=invoke[1], arguments=json.dumps(args, allow_nan=False)))
    return calls


def parse(block, tools, *, parallel=True):
    """Validate the entire native block before exposing even the first call."""
    if not tools:
        raise InvalidCall("No tools available")

    try:
        calls = parse_tool_call(block)
        if not calls or (len(calls) > 1 and not parallel):
            raise ValueError("Invalid invocation count")
        result = []
        for call in calls:
            name = call["name"]
            args = json.loads(call["arguments"])
            if name not in tools or not isinstance(args, dict):
                raise ValueError("Unavailable function or invalid arguments")
            result.append(protocol.validated(name, args, tools[name]["parameters"]))
        return result
    except (ValueError, TypeError, KeyError, AssertionError) as exc:
        raise InvalidCall("Invalid DeepSeek function or arguments") from exc


def response(pieces, tools, *, required=False, parallel=True, limit=None, log=None):
    """Turn streamed text deltas into text or validated OpenAI calls."""
    pending = "" if required else None
    buffered = ""
    sent = 0
    try:
        for piece in pieces:
            if piece is None:
                if pending is not None:
                    raise TruncatedCall("Output limit reached inside a tool request")
                yield None
                return
            if pending is None:
                buffered += piece
                visible, pending = split(buffered)
                if len(visible) > sent:
                    yield visible[sent:]
                    sent = len(visible)
                if pending is None:
                    continue
            else:
                pending += piece
            if CLOSE in pending:
                block, _, tail = pending.partition(CLOSE)
                if tail.strip():
                    raise InvalidCall("Unexpected content after DSML")
                yield from parse(block, tools, parallel=parallel)
                return
        if pending is not None:
            raise InvalidCall("Incomplete DSML")
        if sent < len(buffered):
            yield buffered[sent:]
    except InvalidCall as error:
        if log:
            log("Rejected DeepSeek tool response", str(error))
        if required:
            raise
        if tools and isinstance(error, TruncatedCall):
            cap = f" of {limit:,} tokens" if limit is not None else ""
            yield (f"\n\nDeepSeek reached the output limit{cap} before finishing the tool request. "
                   "No call from this response was sent to the editor. Try a smaller file or edit.")
        elif tools:
            yield "\n\nInvalid tool request. The editor did not run that call."
        else:
            yield "\n\nNo tools were available. Use Agent mode to make workspace changes."
