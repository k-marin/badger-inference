"""Benchmark the local Flash Next alias with three streaming coding prompts."""

import os, http.client, json, time, sys, statistics, pathlib
from pathlib import Path
from tokenizers import Tokenizer

if len(sys.argv) != 3 or int(sys.argv[2]) < 1:
    raise SystemExit("Usage: bench.py OUTPUT_PREFIX POSITIVE_REPEAT_COUNT")
name = sys.argv[1]
model = "flash-next"
base = Path(os.environ.get("BADGER_HOME", "~/.config/badger-inference")).expanduser()
profile = json.loads((base / "models.json").read_text())[model]
tok = Tokenizer.from_file(str(Path(profile["path"]).expanduser() / "tokenizer.json"))
key = (base / (model + ".key")).read_text().strip()
port = profile["port"]


def run(prompt, n):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    data = dict(
        model=model,
        messages=[dict(role="user", content=prompt)],
        stream=True,
        temperature=0,
        max_tokens=n,
    )
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    t = time.perf_counter()
    c.request("POST", "/v1/chat/completions", json.dumps(data), headers)
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(r.status, r.read()[:300])
    times = []
    pieces = []
    reason = None
    think = 0
    done = False
    for line in r:
        if not line.startswith(b"data:"):
            continue
        if line[5:].strip() == b"[DONE]":
            done = True
            break
        p = json.loads(line[5:])
        if "error" in p:
            raise RuntimeError(p["error"])
        for a in p.get("choices", []):
            reason = a.get("finish_reason") or reason
            d = a.get("delta", {})
            txt = d.get("content")
            think += len(d.get("reasoning_content") or "")
            if txt:
                times.append(time.perf_counter() - t)
                pieces.append(txt)
    elapsed = time.perf_counter() - t
    c.close()
    if not done or not pieces:
        raise ValueError((done, think, reason))
    count = lambda x: len(tok.encode(x, add_special_tokens=False).ids)
    out = "".join(pieces)
    total = count(out)
    after_first = total - count(pieces[0])
    duration = times[-1] - times[0]
    return dict(
        visible=total,
        after_first=after_first,
        stream_seconds=duration,
        ttft=times[0],
        elapsed=elapsed,
        tps=after_first / duration if duration > 0 else 0,
        reason=reason,
        thinking_chars=think,
        text=out,
    )


tasks = {
    "todo": "create todo app html js. Return the complete standalone HTML in chat only. No tools or file edits.",
    "swift": "Implement an LRU cache in Swift with a dictionary and doubly linked list. Include unit tests, complexity analysis and a usage example.",
    "csv": "Write a Python parser for CSV with quoted fields, escaped quotes and multiline values. Include detailed comments and a test suite.",
}
if os.environ.get("BADGER_BENCH_COPY") == "1":
    source = "".join(
        f"def scale_{i}(value: int) -> int:\n    return value * {i} + {i + 1}\n\n"
        for i in range(1, 24)
    )
    tasks = {
        "copy": "Copy the following Python source verbatim. Output only the code starting "
                "with the first def, without Markdown or explanations.\n\n" + source,
        "edit": "Change only scale_5 to add 900 instead of 6. Return all the source code "
                "starting with the first def, without Markdown or explanations.\n\n" + source,
    }

print(
    "warmup",
    run("What is six times seven? Reply in digits only.", 32)["text"][:80],
    flush=True,
)
rows = []
for i in range(int(sys.argv[2])):
    for k, v in tasks.items():
        a = run(v, 384)
        if k in ("copy", "edit"):
            expected = source if k == "copy" else source.replace(" * 5 + 6", " * 5 + 900")
            if (a["visible"] != 384 or not expected.startswith(a["text"])
                    or (k == "edit" and " * 5 + 900" not in a["text"])):
                actual = a["text"]
                offset = next((j for j, (left, right) in enumerate(zip(expected, actual))
                               if left != right), min(len(expected), len(actual)))
                reason = (f"first difference at character {offset}, "
                          f"expected {expected[offset:offset+40]!r}, got {actual[offset:offset+40]!r}"
                          if not expected.startswith(actual) else "text matches the source prefix")
                raise ValueError(f"{k} failed with {a['visible']}/384 visible tokens, {reason}")
        rows.append(dict(task=k, repeat=i + 1, **a))
        print(
            k,
            a["visible"],
            round(a["tps"], 2),
            round(a["elapsed"], 3),
            a["reason"],
            a["thinking_chars"],
            flush=True,
        )
        pathlib.Path(name + ".json").write_text(json.dumps(rows, indent=2))
print("median", statistics.median(x["tps"] for x in rows))

# Compute throughput from observed token counts and durations. Equal weighting
# of per-run rates would overstate the effect of faster requests.
seconds = sum(r["stream_seconds"] for r in rows)
if seconds:
    print("pooled", round(sum(r["after_first"] for r in rows) / seconds, 2))
print("runs at or above 150 tokens/s", sum(r["tps"] >= 150 for r in rows), "of", len(rows))
