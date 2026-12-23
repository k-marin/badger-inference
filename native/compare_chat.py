"""Time streamed text from oMLX or a local Badger Qwen Coder profile."""

import argparse
import http.client
import json
import statistics
import time
from pathlib import Path

from tokenizers import Tokenizer

a = argparse.ArgumentParser()
a.add_argument("engine", choices=["omlx", "swift"])
a.add_argument("output", type=Path)
a.add_argument("--long", action="store_true")
a.add_argument("--alias", default="qwen-coder")
a.add_argument("--lookup", type=int, default=0, choices=range(257), metavar="0..256")
a.add_argument("--edits", action="store_true")
a.add_argument(
    "--complete", action="store_true", help="Allow full-file edits up to 2048 tokens"
)
args = a.parse_args()
if args.complete and not args.edits:
    a.error("--complete requires --edits")
if args.lookup and args.engine != "swift":
    a.error("--lookup requires Swift")
home = Path.home()
folder = home / ".omlx/models/NexVeridian/Qwen3-Coder-Next-8bit"
om = args.engine == "omlx"
base = home / ".config/badger-inference"
if not om:
    profile = json.loads((base / "models.json").read_text())[args.alias]
    folder = Path(profile["path"]).expanduser()
tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
model = folder.name if om else args.alias
key = (
    json.loads((home / ".omlx/settings.json").read_text())["auth"]["api_key"]
    if om
    else (base / (model + ".key")).read_text().strip()
)


def run(prompt, n):
    c = http.client.HTTPConnection("127.0.0.1", 8000 if om else profile["port"], timeout=180)
    payload = dict(
        model=model,
        messages=[dict(role="user", content=prompt)],
        stream=True,
        temperature=0,
        max_tokens=n,
    )
    if not om:
        payload["badger_lookup"] = args.lookup
    headers = {"Authorization": "Bearer " + (key or ""), "Content-Type": "application/json"}
    start = time.perf_counter()
    c.request("POST", "/v1/chat/completions", json.dumps(payload), headers)
    res = c.getresponse()
    if res.status != 200:
        raise RuntimeError(res.status, res.read()[:180])
    parts = []
    times = []
    reason = None
    done = False
    for line in res:
        if not line.startswith(b"data:"):
            continue
        if line[5:].strip() == b"[DONE]":
            done = True
            break
        packet = json.loads(line[5:])
        if "error" in packet:
            raise RuntimeError(packet["error"])
        for item in packet.get("choices", []):
            reason = item.get("finish_reason") or reason
            text = item.get("delta", {}).get("content")
            if text:
                times.append(time.perf_counter() - start)
                parts.append(text)
    elapsed = time.perf_counter() - start
    c.close()
    assert done and len(times) > 1
    text = "".join(parts)
    count = len(tok.encode(text, add_special_tokens=False).ids)
    first = len(tok.encode(parts[0], add_special_tokens=False).ids)
    return dict(
        ttft=times[0],
        elapsed=elapsed,
        visible=count,
        chunks=len(times),
        first=first,
        tps=(count - first) / (times[-1] - times[0]),
        reason=reason,
        text=text,
    )


prompts = [
    "Implement an LRU cache in Swift with a dictionary and doubly linked list. Include unit tests, complexity analysis and a usage example.",
    "Write a Python parser for CSV with quoted fields, escaped quotes and multiline values. Include detailed comments and a test suite.",
    "Implement a concurrent bounded queue in Swift using actors. Include cancellation handling, documentation, examples and unit tests.",
]
if args.long:
    context = "Read the following generated Swift definitions.\n" + "".join(
        f"func scale{i}(x: Int) -> Int {{ return x * {i} }}\n" for i in range(1030)
    )
    prompts = [
        context
        + "Write XCTest cases for scale37, scale78 and scale91. Include full Swift code and edge cases."
    ]
if args.edits:
    root = Path(__file__).resolve().parent
    if root.name == "native":
        root = root.parent
    prompts = []
    for filename, instruction in [
        ("badger_inference/config.py", "Rename validate_id to validate_alias throughout."),
        ("badger_inference/planning.py", "Rename usable to available_bytes throughout."),
        (
            "badger_inference/swift.py",
            "Increase the initial worker startup tuning limit MLX_MAX_MB_PER_BUFFER to 8192.",
        ),
    ]:
        source = (root / filename).read_text()
        prompts.append(
            f"{instruction} Preserve all other code and whitespace. Return the entire modified file in one Python code block without commentary.\n```python\n{source}\n```"
        )
rows = []
for i, prompt in enumerate(
    ["Write a Swift merge sort implementation with tests."]
    + prompts * (1 if args.complete else 3)
):
    row = run(prompt, 32 if not i else (2048 if args.complete else 128 if args.long else 256))
    row.update(prompt=prompt, index=i, lookup=args.lookup)
    print(
        i,
        {
            k: round(v, 3) if type(v) == float else v
            for k, v in row.items()
            if k not in ("text", "prompt")
        },
        flush=True,
    )
    rows.append(row)
    args.output.write_text(json.dumps(rows, indent=2))
print({k: statistics.median(r[k] for r in rows[1:]) for k in ("tps", "elapsed", "ttft")})
