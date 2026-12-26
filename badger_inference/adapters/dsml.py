"""DeepSeek V4.1 editor protocol. The client alone executes validated calls."""

import json
import re

from . import protocol

OPEN = "<｜DSML｜ calls>"
CLOSE = "</｜DSML｜ calls>"
# Tags copied from a shell transcript are never executable instructions.
_UNSUPPORTED = ("<bash>", "<tool_call>", "<function=", "<｜DSML｜ invoke")
_FRAME = re.compile(r"(?m)^[ \t]*(" + "|".join(map(re.escape, (OPEN, *_UNSUPPORTED))) + ")")


class InvalidCall(ValueError):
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


def prepare(chat, body, *, compact=False):
    messages, choice, tools = protocol.normalize(body)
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
        if "create" in tools:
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
        if compact and "create" in tools:
            # Keep this hint near the task, after long tool definitions. Never
            # change user text or insert a message between a call and its result.
            first = next((i for i, msg in enumerate(messages) if msg["role"] != "system"),
                         len(messages))
            hint = (
                "Compact mode. Follow the user and workspace instructions first. "
                "For a simple standalone web exercise use a single short index.html "
                "unless otherwise requested. Use native HTML controls and plain JS. "
                "Use the smallest complete implementation, aiming for 15 short lines "
                "and under 250 tokens of readable code if feasible. No CSS or optional "
                "features unless requested. Use safe DOM text and persist user data "
                "locally where relevant. If a new file can be created safely at a known "
                "path, call create directly. After success reply in 10 words or fewer "
                "unless the user asks for details. Never omit requested functionality or required checks."
            )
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


def parse(block, tools, *, parallel=True):
    """Validate the entire native block before exposing even the first call."""
    if not tools:
        raise InvalidCall("No tools available")
    from omlx.patches.deepseek_v41.tool_parser import parse_tool_call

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


def response(pieces, tools, *, required=False, parallel=True):
    """Turn streamed text deltas into text or validated OpenAI calls."""
    pending = "" if required else None
    buffered = ""
    sent = 0
    try:
        for piece in pieces:
            if piece is None:
                if pending is not None:
                    raise InvalidCall("Truncated DSML")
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
    except InvalidCall:
        if required:
            raise
        if tools:
            yield "\n\nInvalid tool request. The editor did not run that call."
        else:
            yield "\n\nNo tools were available. Use Agent mode to make workspace changes."
