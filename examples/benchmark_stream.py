"""Measure visible local SSE output only. Use a Python with tokenizers."""
import argparse
import http.client
import json
import os
import statistics
import time
from pathlib import Path

from tokenizers import Tokenizer


def stream(alias, profile, key, tok, prompt, limit, *, lookup=None, dspark=None):
    body = dict(model=alias, stream=True, max_tokens=limit, temperature=0,
                messages=[dict(role="user", content=prompt)])
    if lookup is not None:
        body["badger_lookup"] = lookup
    if dspark is not None:
        body["badger_mtp_depth"] = dspark
    client = http.client.HTTPConnection("127.0.0.1", profile["port"], timeout=1800)
    chunks = []
    reason = None
    start = time.perf_counter()
    try:
        client.request("POST", "/v1/chat/completions", json.dumps(body),
                       {"X-Badger-Key": key, "Content-Type": "application/json"})
        response = client.getresponse()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}")
        for line in response:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                break
            item = json.loads(line[5:])
            if "error" in item:
                raise RuntimeError("Server returned an SSE error")
            choice = item["choices"][0]
            reason = choice.get("finish_reason") or reason
            piece = choice.get("delta", {}).get("content")
            if piece:
                chunks.append((time.perf_counter(), piece))
        else:
            raise RuntimeError("Stream ended without [DONE]")
        elapsed = time.perf_counter() - start
    finally:
        client.close()
    if not chunks or reason not in ("stop", "length"):
        raise RuntimeError(f"No complete text stream, finish reason {reason}")
    first, head = chunks[0]
    duration = chunks[-1][0] - first
    text = "".join(piece for _, piece in chunks)
    count = len(tok.encode(text, add_special_tokens=False).ids)
    rest = count - len(tok.encode(head, add_special_tokens=False).ids)
    valid = duration > 0 and rest > 0
    return text, dict(visible=count, after_first=rest, ttft=first-start, elapsed=elapsed,
                      stream_seconds=duration, tps=rest/duration if valid else None, reason=reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("alias")
    parser.add_argument("--prompt", action="append", help="repeat for a rotation of tasks")
    parser.add_argument("--tokens", type=int, default=28)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--compare-dspark", type=int, choices=range(1, 6), metavar="DEPTH",
                        help="compare greedy and DSpark 1..5 on one V4.1 server with lookup off")
    parser.add_argument("--show", action="store_true", help="also print model text")
    args = parser.parse_args()
    if min(args.tokens, args.repeats) < 1:
        parser.error("Positive tokens and repeats required")
    base = Path(os.environ.get("BADGER_HOME", "~/.config/badger-inference")).expanduser()
    profile = json.loads((base / "models.json").read_text())[args.alias]
    tok = Tokenizer.from_file(str(Path(profile["path"]).expanduser() / "tokenizer.json"))
    key = (base / (args.alias + ".key")).read_text().strip()
    prompts = args.prompt or [
        "Write a Swift function that returns the sum of two Int arguments. Return only the code.",
        "Write a Swift function that reverses a string. Return only the code.",
    ]
    if args.compare_dspark:
        paired = {0: [], args.compare_dspark: []}
        for r in range(args.repeats):
            for n, prompt in enumerate(prompts, start=1):
                order = (0, args.compare_dspark)
                if (r + n - 1) % 2:
                    order = order[::-1]
                reference = None
                for depth in order:
                    text, row = stream(args.alias, profile, key, tok, prompt, args.tokens,
                                       lookup=0, dspark=depth)
                    if reference is not None and (text, row["reason"]) != reference:
                        raise ValueError(f"Different responses for task {n} on repeat {r+1}")
                    reference = text, row["reason"]
                    print(json.dumps(dict(repeat=r+1, task=n, depth=depth, **row)), flush=True)
                    if args.show:
                        print(text, flush=True)
                    if row["tps"] is not None:
                        paired[depth].append(row["tps"])
        for depth, rates in paired.items():
            print(json.dumps(dict(depth=depth, measured=len(rates),
                                  median=statistics.median(rates) if rates else None)))
        return
    rows = []
    seen = {}
    for r in range(args.repeats):
        for n, prompt in enumerate(prompts, start=1):
            text, result = stream(args.alias, profile, key, tok, prompt, args.tokens)
            same = seen.get(prompt) == text if prompt in seen else None
            seen.setdefault(prompt, text)
            print(json.dumps(dict(repeat=r+1, task=n, matches_first=same, **result)), flush=True)
            if args.show:
                print(text, flush=True)
            if result["tps"] is not None:
                rows.append(result)
    if rows:
        pooled = sum(x["after_first"] for x in rows) / sum(x["stream_seconds"] for x in rows)
        print(json.dumps(dict(measured=len(rows), pooled=pooled,
                              median=statistics.median(x["tps"] for x in rows))))


if __name__ == "__main__":
    main()
