"""Local smoke test. No credentials in the output, command line or repository."""

import argparse
import http.client
import json
import os
import time
from pathlib import Path

home = Path(os.environ.get("BADGER_HOME", "~/.config/badger-inference")).expanduser()
parser = argparse.ArgumentParser()
parser.add_argument("model")
parser.add_argument("prompt", nargs="?", default="What is 6 times 7? Reply with digits only.")
parser.add_argument("--stream", action="store_true")
parser.add_argument("--tokens", type=int, default=16)
args = parser.parse_args()
p = json.loads((home / "models.json").read_text())[args.model]
key = (home / (args.model + ".key")).read_text().strip()
body = dict(
    model=args.model,
    stream=args.stream,
    max_tokens=args.tokens,
    messages=[dict(role="user", content=args.prompt)],
)
client = http.client.HTTPConnection("127.0.0.1", p["port"], timeout=1800)
start = time.monotonic()
client.request(
    "POST",
    "/v1/chat/completions",
    json.dumps(body),
    {"X-Badger-Key": key, "Content-Type": "application/json"},
)
r = client.getresponse()
if r.status != 200:
    raise SystemExit((r.status, r.read()))
if args.stream:
    for line in r:
        if line.startswith(b"data: [DONE]"):
            break
        if line.startswith(b"data: "):
            item = json.loads(line[6:])
            if "error" in item:
                raise SystemExit(item["error"])
            print(item["choices"][0]["delta"].get("content", ""), end="", flush=True)
    else:
        raise SystemExit("Stream ended before [DONE]")
    print()
else:
    print(json.load(r)["choices"][0]["message"]["content"])
print(f"Elapsed {time.monotonic() - start:.1f} s")
