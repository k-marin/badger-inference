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
a.add_argument("--repeats", type=int, default=3)
a.add_argument("--controls", action="store_true")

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
    payload.update(badger_lookup=0, badger_pattern=0)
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


prompts = json.loads(Path(__file__).with_name("prompts.json").read_text())
rows = []
for i in range(args.repeats):
    for name in ["todo", "lru", "csv", "queue"] if args.controls else ["todo"]:
        prompt = prompts[name]
        n = 4096 if name == "todo" else 512
        r = run(prompt, n)
        rows.append(dict(name=name, prompt=prompt, limit=n, **r))
        args.output.write_text(json.dumps(rows, indent=2))
        print(
            i + 1,
            name,
            r["visible"],
            round(r["tps"], 2),
            round(r["visible"] / r["elapsed"], 2),
            r["reason"],
            flush=True,
        )
        if name == "todo" and (r["reason"] != "stop" or "</html>" not in r["text"].lower()):
            raise RuntimeError("Incomplete HTML response")
