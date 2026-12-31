"""Summarize the timing lines from one Flash Next run. No prompt text is read out."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

LINE = re.compile(
    r"Flash profile \| (\d+) rounds \| draft ([\d.]+) ms \| verify ([\d.]+) ms "
    r"\| other ([\d.]+) ms \| budget at (?:150|200) t/s [\d.]+ ms \| emitted (\d+) "
    r"\| accepted histogram (\[[0-9, ]+\])"
)


def aggregate(lines, minimum=0):
    count = rounds = emitted = 0
    times = {"draft": 0.0, "verify": 0.0, "other": 0.0}
    histogram = Counter()
    for line in lines:
        m = LINE.search(line)
        if not m:
            continue
        n, tokens = int(m[1]), int(m[5])
        if tokens < minimum:
            continue
        bins = json.loads(m[6])
        if n < 1 or sum(bins) != n:
            raise ValueError("Inconsistent verification round count")
        histogram.update(dict(enumerate(bins)))
        count += 1
        rounds += n
        emitted += tokens
        for i, key in enumerate(times, start=2):
            times[key] += n * float(m[i])
    if not rounds:
        raise ValueError(
            "No matching rounds. Set BADGER_PROFILE=1 and use MTP depth 2 to 6."
        )
    return count, rounds, emitted, times, histogram


def request_totals(lines):
    """Count server requests separately from the 8192-token Swift chunks."""
    requests = output = peak = 0
    prefill = 0.0
    for line in lines:
        if m := re.search(r"Accepted (\d+) input tokens, output limit", line):
            requests += 1
            peak = max(peak, int(m[1]))
        elif m := re.search(r"Streaming usage sent \d+ input (\d+) output", line):
            output += int(m[1])
        elif m := re.search(r"Flash prefill ([\d.]+)s for", line):
            prefill += float(m[1])
    return requests, peak, output, prefill


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument(
        "--min-tokens",
        type=int,
        default=0,
        help="minimum emitted tokens after first token per Swift chunk",
    )
    args = parser.parse_args()
    try:
        with args.log.open(errors="replace") as lines:
            count, rounds, tokens, times, histogram = aggregate(lines, args.min_tokens)
            lines.seek(0)
            requests, peak, output, prefill = request_totals(lines)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    elapsed = sum(times.values())
    if elapsed <= 0:
        parser.error("No positive durations recorded")
    if requests:
        print(f"Full log: {requests} requests, peak input {peak}, "
              f"reported streaming output {output}, prefill {prefill:.2f}s")
    print(f"{count} Swift chunks, {rounds} verification rounds, {tokens} tokens after first")
    print(f"Pooled worker decode {1000 * tokens / elapsed:.2f} tokens/s")
    for key, ms in times.items():
        print(f"{key:>7} {ms / rounds:7.3f} ms/round  {100 * ms / elapsed:5.1f}%")
    print(
        f"Observed {elapsed / rounds:.3f} ms/round, budget at 200 tokens/s {1000 * tokens / (rounds * 200):.3f} ms"
    )
    print("Accepted drafts per round and counts", dict(sorted(histogram.items())))


if __name__ == "__main__":
    main()
