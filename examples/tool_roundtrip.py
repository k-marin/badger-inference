"""Live local Badger test. The lookup is simulated, no external tool runs."""

import argparse
import http.client
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("alias", nargs="?", default="staccs-Muse-Spark-Open-816B-A42B-lecore-mlx")
alias = parser.parse_args().alias
home = Path(os.environ.get("BADGER_HOME", "~/.config/badger-inference")).expanduser()
port = json.loads((home / "models.json").read_text())[alias]["port"]
key = (home / (alias + ".key")).read_text().strip()


def post(data):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=1800)
    c.request(
        "POST",
        "/v1/chat/completions",
        json.dumps(data),
        {"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    r = c.getresponse()
    if r.status != 200:
        raise SystemExit((r.status, r.read()))
    return r


request = dict(
    model=alias,
    messages=[
        dict(
            role="user",
            content="Use lookup_status for ticket 37. Reply with just the returned status word.",
        )
    ],
    stream=True,
    max_tokens=70,
    tools=[
        dict(
            type="function",
            function=dict(
                name="lookup_status",
                description="Look up a ticket status by ticket number.",
                parameters=dict(
                    type="object",
                    properties={"ticket": {"type": "integer"}},
                    required=["ticket"],
                    additionalProperties=False,
                ),
            ),
        )
    ],
    tool_choice="auto",
)
call = None
for line in post(request):
    if line.startswith(b"data: [DONE]"):
        break
    if line.startswith(b"data: "):
        item = json.loads(line[6:])
        if "error" in item:
            raise SystemExit(item["error"])
        delta = item["choices"][0]["delta"]
        if "tool_calls" in delta:
            call = delta["tool_calls"][0]
assert call and call["function"]["name"] == "lookup_status"
assert json.loads(call["function"]["arguments"]) == {"ticket": 37}
print("Received lookup_status for ticket 37", flush=True)
call.pop("index")
request["messages"].extend(
    [
        dict(role="assistant", content=None, tool_calls=[call]),
        dict(role="tool", tool_call_id=call["id"], content='{"status":"violet"}'),
    ]
)
request.update(stream=False, max_tokens=12)
answer = json.load(post(request))["choices"][0]["message"]["content"]
print(answer)
assert "violet" in answer.lower()
