"""Benchmark the local Badger Swift Q8 server with prompt lookup disabled."""

import argparse
import http.client
import json
import time
from pathlib import Path

from tokenizers import Tokenizer

a = argparse.ArgumentParser()
a.add_argument("output", type=Path)
a.add_argument("--alias", default="NexVeridian-Qwen3-Coder-Next-8bit")
a.add_argument("--width", type=int, choices=range(257), metavar="0..256", required=True)
a.add_argument("--controls", action="store_true")
a.add_argument("--reference", type=Path)
args = a.parse_args()
base = Path.home() / ".config/badger-inference"
model = args.alias
profile = json.loads((base / "models.json").read_text())[model]
folder = Path(profile["path"]).expanduser()
key = (base / (model + ".key")).read_text().strip()
tok = Tokenizer.from_file(str(folder / "tokenizer.json"))


def run(prompt, n):
    c = http.client.HTTPConnection("127.0.0.1", profile["port"], timeout=180)
    payload = dict(
        model=model,
        messages=[dict(role="user", content=prompt)],
        stream=True,
        temperature=0,
        max_tokens=n,
    )
    payload.update(badger_lookup=0, badger_pattern=args.width)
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


tasks = [
    [
        "swift",
        "Write a Swift enum named InputChannel with Int raw values for hardware input channels 0 through 63. Use one explicit case per line named channel0 through channel63 and assign each its matching decimal integer. Return only code.",
        960,
    ],
    [
        "sql",
        "Create PostgreSQL DDL for a wide table of hourly measurements with one numeric(10,2) column per hour, hour_00 through hour_23, each NOT NULL DEFAULT 0, and a primary key on sensor_id and recorded_date. Output only the complete SQL.",
        960,
    ],
    [
        "c",
        "Write a C header declaring 48 external interrupt handlers IRQ0_Handler through IRQ47_Handler with void arguments and void returns. Explicit prototypes required for the vendor tool. Only code.",
        960,
    ],
    [
        "python",
        "Write a Python IntEnum named Register with 48 explicit members REG_0 through REG_47 assigned decimal values 0 through 47. Output only Python code.",
        960,
    ],
]
if args.controls:
    tasks += [
        [
            "lru",
            "Implement an LRU cache in Swift with a dictionary and doubly linked list. Include unit tests, complexity analysis and a usage example.",
            256,
        ],
        [
            "csv",
            "Write a Python parser for CSV with quoted fields, escaped quotes and multiline values. Include detailed comments and a test suite.",
            256,
        ],
        [
            "queue",
            "Implement a concurrent bounded queue in Swift using actors. Include cancellation handling, documentation, examples and unit tests.",
            256,
        ],
        ["todo", "create todo app html js", 512],
    ]
ref = json.loads(args.reference.read_text()) if args.reference else {}
rows = {}
for name, prompt, n in tasks:
    r = run(prompt, n)
    end_rate = r["visible"] / r["elapsed"]
    rows[name] = dict(r, prompt=prompt, limit=n, width=args.width, end_rate=end_rate)
    print(name, r["visible"], round(r["tps"], 2), round(end_rate, 2), r["reason"], flush=True)
args.output.write_text(json.dumps(rows, indent=2))
for name, r in rows.items():
    if r["reason"] != ("stop" if r["limit"] == 960 else "length"):
        raise SystemExit(f"Unexpected finish for {name}")
    if args.reference and any(
        ref[name][k] != r[k] for k in ("prompt", "limit", "text", "reason")
    ):
        raise SystemExit(f"Reference mismatch for {name}")
