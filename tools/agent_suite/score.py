"""Create and score a paired campaign. One row per scheduled attempt."""
import argparse
import csv
import math
import statistics
import sys
from pathlib import Path

CASES = ("subscription", "swift-cache", "python-ledger", "js-pool", "sql-retention")
ENGINES = ("badger", "omlx")
FIELDS = ("case", "pair", "engine", "result", "seconds", "approval_seconds", "output_tokens",
          "decode_tps", "repairs", "evidence")


def template(pairs):
    if pairs < 1:
        raise ValueError("pairs must be positive")
    for i in range(pairs):
        for j in range(len(CASES)):
            case = CASES[(i + j) % len(CASES)]
            for engine in ENGINES[::1 if (i + CASES.index(case)) % 2 == 0 else -1]:
                yield dict(case=case, pair=i+1, engine=engine)


def summarize(rows):
    runs = {}
    for row in rows:
        key = row["case"], int(row["pair"]), row["engine"]
        if key in runs or key[0] not in CASES or key[1] < 1 or key[2] not in ENGINES:
            raise ValueError(f"duplicate or unknown run {key}")
        status = row["result"].strip().upper()
        if status not in {"PASS", "FAIL", "INCOMPLETE", "TIMEOUT", "BLOCKED", "INTERRUPTED"}:
            raise ValueError(f"missing or invalid outcome {key}")
        if not row["evidence"].strip():
            raise ValueError(f"link evidence for {key}")
        elapsed = float(row["seconds"])
        wait = float(row["approval_seconds"])
        if not (math.isfinite(elapsed) and 0 <= wait <= elapsed and (status != "PASS" or elapsed > wait)):
            raise ValueError(f"invalid timing {key}")
        runs[key] = status, elapsed, elapsed - wait
    pairs = max((key[1] for key in runs), default=0)
    if not pairs or len(runs) != 2 * len(CASES) * pairs:
        raise ValueError("missing paired rows, retain every attempt")
    lines = ["| Case | Badger passes | oMLX passes | Paired passes | Badger median s | oMLX median s | Median oMLX / Badger |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    ratios, wins = [], [0, 0, 0]
    for case in CASES:
        group = [[runs[case, i, engine] for engine in ENGINES] for i in range(1, pairs+1)]
        passed = [[a[1], b[1]] for a, b in group if a[0] == b[0] == "PASS"]
        counts = [sum(pair[j][0] == "PASS" for pair in group) for j in range(2)]
        summary = "— | — | —"
        if passed:
            a, b = zip(*passed)
            ratio = statistics.median(y/x for x, y in passed)
            ratios.append(ratio)
            for x,y in passed:
                wins[0 if x < y else 1 if y < x else 2] += 1
            summary = f"{statistics.median(a):.2f} | {statistics.median(b):.2f} | {ratio:.3f}×"
        lines.append(f"| {case} | {counts[0]}/{pairs} | {counts[1]}/{pairs} | {len(passed)} | {summary} |")
    lines += ["", f"Paired wall-time wins — Badger {wins[0]}, oMLX {wins[1]}, ties {wins[2]}."]
    for engine in ENGINES:
        data = [v for key,v in runs.items() if key[2] == engine]
        counts = {s: sum(v[0] == s for v in data) for s in sorted(set(v[0] for v in data))}
        lines.append(f"- {engine} — " + ", ".join(f"{k} {v}" for k,v in counts.items()) +
                     f". All attempts took {sum(v[1] for v in data):.2f}s, "
                     f"{sum(v[2] for v in data):.2f}s excluding approvals.")
    if len(ratios) == len(CASES) and sum(wins) == pairs * len(CASES):
        lines.append(f"\nEqual-weight geometric mean of case ratios = {statistics.geometric_mean(ratios):.3f}×.")
    else:
        lines.append("\nFull-suite speed ratio withheld because some attempts did not pass.")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--template", type=int, metavar="PAIRS")
    group.add_argument("--score", type=Path, metavar="RESULTS.csv")
    args = parser.parse_args()
    try:
        if args.template is not None:
            writer = csv.DictWriter(sys.stdout, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(template(args.template))
        else:
            with args.score.open(newline="") as handle:
                print(summarize(csv.DictReader(handle)))
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        parser.error(str(error))
