"""Exercise the local editor protocol. All file operations are simulated in memory."""

import http.client
import json
import os
from pathlib import Path

home = Path(os.environ.get("BADGER_HOME", "~/.config/badger-inference")).expanduser()
model = "staccs-Muse-Spark-Open-816B-A42B-lecore-mlx"
port = json.loads((home / "models.json").read_text())[model]["port"]
key = (home / (model + ".key")).read_text().strip()
paths = {"/workspace/" + name + ".txt" for name in ("red", "green", "blue")}
messages = [
    dict(role="system", content="You are a coding agent. Current working directory: /workspace"),
    dict(
        role="user",
        content=(
            "Create exactly three files named red.txt, green.txt and blue.txt. "
            "Put just the word hello in each. Do not run commands or verify. "
            "Stop after creating the files."
        ),
    ),
]


def tool(name, description, fields):
    return dict(
        type="function",
        function=dict(
            name=name,
            description=description,
            parameters=dict(
                type="object",
                properties={field: dict(type="string") for field in fields},
                required=fields,
                additionalProperties=False,
            ),
        ),
    )


tools = [
    tool("create", "Create a new file using an absolute path.", ["path", "file_text"]),
    tool("view", "Read a file.", ["path"]),
    tool("bash", "Run a command.", ["command"]),
]
body = dict(model=model, messages=messages, tools=tools, tool_choice="auto", max_tokens=256)
for turn in range(4):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(body),
            {"X-Badger-Key": key, "Content-Type": "application/json"},
        )
        response = conn.getresponse()
        if response.status != 200:
            raise SystemExit(f"HTTP {response.status}")
        choice = json.load(response)["choices"][0]
    finally:
        conn.close()
    reply = choice["message"]
    calls = reply.get("tool_calls", [])
    if not paths:
        if calls or choice["finish_reason"] != "stop":
            raise SystemExit("Expected a final reply without further calls")
        print("PASS. Three simulated calls, then stop. No files written.")
        break
    if choice["finish_reason"] != "tool_calls" or len(calls) != 1:
        raise SystemExit(f"Missing call on turn {turn + 1}")
    call = calls[0]
    if call["function"]["name"] != "create":
        raise SystemExit("Unexpected function")
    args = json.loads(call["function"]["arguments"])
    if args["path"] not in paths or args["file_text"].strip() != "hello":
        raise SystemExit("Wrong path, duplicate or unexpected payload")
    paths.remove(args["path"])
    print("Simulated", args["path"], flush=True)
    messages.append(reply)
    messages.append(
        dict(role="tool", tool_call_id=call["id"], content="File created at " + args["path"])
    )
