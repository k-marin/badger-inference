"""V4 native DSML. Only the editor executes validated tool calls."""
import json
import re

from . import protocol

OPEN = "<｜DSML｜tool_calls>"
CLOSE = "</｜DSML｜tool_calls>"


def prepare(tok, body):
    from mlx_vlm.models.deepseek_v4.encoding_dsv4 import encode_messages

    messages, choice, tools = protocol.normalize(body)
    for message in messages:
        for call in message.get("tool_calls", []):
            f = call["function"]
            f["arguments"] = json.dumps(f["arguments"], ensure_ascii=False)
    guide = ("Use only the supplied tools in native DSML format. For workspace changes "
             "call the editor tools directly, without a preamble. Wait for results before "
             "claiming success. Respect denied calls and user constraints. Never simulate tools.")
    request = protocol.creation_request(body, tools)
    if request:
        index, name, path, contents = request
        task = protocol.request_text(body["messages"][index])
        if protocol.only_new_files(body, request) or re.search(
            r"(?i)\b(?:no (?:shell )?commands|(?:do not|don't|never) run (?:shell )?commands)\b", task
        ):
            tools = {name: tools[name]}
            guide += " " + protocol.file_guide(request)
        guide += (f" For requested new files use {name} with the absolute workspace {path} "
                  f"and complete {contents}. Use one call per file. Continue until all "
                  "requested files are created. Never repeat a successful creation.")
    messages.insert(0, dict(role="system", content=guide, tools=[
        dict(type="function", function=f) for f in tools.values()]))
    text = encode_messages(messages, thinking_mode="chat")
    required = choice == "required"
    if required:
        text += "\n\n" + OPEN + "\n"
    return tok.encode(text, add_special_tokens=False).ids, (choice,), tools


def parse(block, tools, parallel):
    from mlx_vlm.models.deepseek_v4.encoding_dsv4 import parse_message_from_completion_text

    parsed = parse_message_from_completion_text("\n\n" + block, "chat")
    calls = parsed["tool_calls"]
    if not calls or (not parallel and len(calls) > 1):
        raise ValueError("Invalid tool call count")
    result = []
    for call in calls:
        f = call["function"]
        name = f["name"]
        args = json.loads(f["arguments"])
        if name not in tools or not isinstance(args, dict):
            raise ValueError("Invalid tool or arguments")
        result.append(protocol.validated(name, args, tools[name]["parameters"]))
    return result


def response(pieces, tools, required=False, parallel=True, single_create=False):
    # Hold the protocol until the complete frame and all schemas are valid.
    text = OPEN + "\n" if required else ""
    pending = required
    next_check = 768
    for piece in pieces:
        if piece is None:
            if not pending and not required:
                yield text
                yield None
                return
            raise ValueError("Incomplete V4 tool call")
        text += piece
        if len(text) >= next_check:
            next_check = len(text) + 128
            if repeating(text):
                raise ValueError("Repetitive V4 tool call")
        if not pending and OPEN in text:
            before, _, rest = text.partition(OPEN)
            if not before.split("\n")[-1].strip() and before.count("```") % 2 == 0 and before.count("~~~") % 2 == 0:
                pending = True
                text = OPEN + rest
        # Only for explicit creation tasks. End this turn at the first
        # complete invocation and let the editor return its actual result.
        end = "</｜DSML｜invoke>"
        if pending and single_create and end in text:
            frame = text.partition(end)[0] + end + "\n" + CLOSE
            yield from parse(frame, tools, False)
            return
        if pending and CLOSE in text:
            if text.partition(CLOSE)[2].strip():
                raise ValueError("Unexpected trailing tool content")
            try:
                calls = parse(text.rstrip(), tools, parallel)
            except (ValueError, KeyError, AssertionError, TypeError, IndexError) as exc:
                raise ValueError("Invalid V4 tool call. No action taken.") from exc
            yield from calls
            return
    if pending or required:
        raise ValueError("Incomplete V4 tool call")
    if text:
        yield text

def repeating(text):
    """Reject exact long cycles, allowing short patterns common in source code."""
    if len(text) < 768:
        return False
    for period in range(96, min(1024, len(text)//4) + 1):
        if text[-period:] * 4 == text[-4*period:]:
            return True
    return False

def prevent_duplicate(body, tool):
    """Block repeat creates within a single user turn. Never overwrite on retry."""
    if tool["function"]["name"] not in ("create", "create_file"):
        return
    def path(f):
        args = f["arguments"]
        if isinstance(args, str):
            args = json.loads(args)
        return args.get("path") or args.get("filePath")
    target = path(tool["function"])
    for message in reversed(body["messages"]):
        if message["role"] == "user" and not protocol.editor_reminder(message):
            break
        for prev in message.get("tool_calls") or []:
            f = prev["function"]
            if target and f["name"] in ("create", "create_file") and path(f) == target:
                raise ValueError("Repeated create request")
