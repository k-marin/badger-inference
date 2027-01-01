"""Stateless Responses transport for Badger's local Qwen4 text and function calls."""

import json
import time
import uuid

PATH = "/v1/responses"


def _text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(
        isinstance(part, dict) and part.get("type") in ("input_text", "output_text")
        and isinstance(part.get("text"), str) for part in content
    ):
        return "".join(part["text"] for part in content)
    raise ValueError("Only text content is supported")


def as_chat(body):
    """Translate the public request without moving or flattening chat history."""
    if body.get("previous_response_id") or body.get("conversation") or body.get("store"):
        raise ValueError("Local responses are stateless. Send the full input history with store=false.")
    if body.get("background") or body.get("service_tier") not in (None, "auto", "default"):
        raise ValueError("Background requests and hosted service tiers are unavailable")
    if (body.get("text") or {}).get("format", {}).get("type", "text") != "text":
        raise ValueError("Only text output is supported")
    messages = []
    if body.get("instructions"):
        messages.append(dict(role="system", content=_text(body["instructions"])))
    items = body["input"]
    if isinstance(items, str):
        items = [dict(role="user", content=items)]
    if not isinstance(items, list) or not items:
        raise ValueError("Expected a string or nonempty input array")
    for item in items:
        kind = item.get("type", "message")
        if kind == "message":
            if item["role"] not in ("system", "developer", "user", "assistant"):
                raise ValueError("Unsupported message role")
            messages.append(dict(role=item["role"], content=_text(item["content"])))
        elif kind == "function_call":
            if not messages or messages[-1]["role"] != "assistant":
                messages.append(dict(role="assistant", content=""))
            function = dict(name=item["name"], arguments=item["arguments"])
            messages[-1].setdefault("tool_calls", []).append(
                dict(type="function", id=item["call_id"], function=function))
        elif kind == "function_call_output":
            messages.append(dict(role="tool", tool_call_id=item["call_id"], content=_text(item["output"])))
        else:
            raise ValueError("Unsupported Responses input item")
    out = dict(body, messages=messages, tools=[])
    for tool in body.get("tools") or []:
        if tool.get("type") != "function":
            raise ValueError("Only client-side function tools are supported")
        out["tools"].append(dict(type="function", function=tool))
    choice = body.get("tool_choice")
    if isinstance(choice, dict):
        if choice.get("type") != "function":
            raise ValueError("Unsupported tool choice")
        out["tool_choice"] = dict(type="function", function=dict(name=choice["name"]))
    if body.get("max_output_tokens") is not None:
        if type(body["max_output_tokens"]) is not int or body["max_output_tokens"] < 1:
            raise ValueError("Expected a positive max_output_tokens")
        out["max_completion_tokens"] = body["max_output_tokens"]
    return out


class Output:
    def __init__(self, model, write=None):
        self.write = write
        self.sequence = 0
        self.items = []
        self.message = None
        self.data = dict(id="resp_" + uuid.uuid4().hex, object="response", created_at=int(time.time()),
                         model=model, status="in_progress", output=self.items, error=None,
                         incomplete_details=None, usage=None, store=False)
        self.event("created", response=self.data)
        self.event("in_progress", response=self.data)

    def event(self, kind, **fields):
        if self.write:
            name = "response." + kind
            data = json.dumps(dict(type=name, sequence_number=self.sequence, **fields))
            self.sequence += 1
            self.write(f"event: {name}\ndata: {data}\n\n".encode())

    def _add(self, item):
        self.items.append(item)
        self.event("output_item.added", output_index=len(self.items) - 1, item=item)

    def text(self, delta):
        if not self.message:
            self.message = dict(type="message", id="msg_" + uuid.uuid4().hex, role="assistant",
                                status="in_progress", content=[])
            self._add(self.message)
            self.part = dict(type="output_text", text="", annotations=[])
            self.message["content"].append(self.part)
            self.ref = dict(item_id=self.message["id"], output_index=len(self.items) - 1, content_index=0)
            self.event("content_part.added", **self.ref, part=self.part)
        self.part["text"] += delta
        self.event("output_text.delta", **self.ref, delta=delta, logprobs=[])

    def _close(self, status="completed"):
        if self.message:
            self.message["status"] = status
            self.event("output_text.done", **self.ref, text=self.part["text"], logprobs=[])
            self.event("content_part.done", **self.ref, part=self.part)
            self.event("output_item.done", output_index=len(self.items) - 1, item=self.message)
            self.message = None

    def call(self, call):
        self._close()
        fn = call["function"]
        item = dict(type="function_call", id="fc_" + uuid.uuid4().hex, status="in_progress",
                    call_id=call["id"], name=fn["name"], arguments="")
        self._add(item)
        ref = dict(item_id=item["id"], output_index=len(self.items) - 1)
        item.update(status="completed", arguments=fn["arguments"])
        self.event("function_call_arguments.delta", **ref, delta=item["arguments"])
        self.event("function_call_arguments.done", **ref, arguments=item["arguments"], name=item["name"])
        self.event("output_item.done", output_index=len(self.items) - 1, item=item)

    def finish(self, usage, limited):
        status = "incomplete" if limited else "completed"
        self._close(status)
        if limited:
            self.data["incomplete_details"] = dict(reason="max_output_tokens")
        self.data.update(status=status, usage=dict(
            input_tokens=usage["prompt_tokens"], output_tokens=usage["completion_tokens"],
            total_tokens=usage["total_tokens"],
            input_tokens_details=usage.get("prompt_tokens_details", dict(cached_tokens=0)),
            output_tokens_details=usage.get("completion_tokens_details", {})))
        self.event(status, response=self.data)
        return self.data

    def fail(self, reason):
        self.data.update(status="failed", error=dict(code="server_error", message=reason))
        self.event("failed", response=self.data)
