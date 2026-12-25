"""Summarize serial Badger V4.1 requests from a BADGER_PROFILE=1 server log."""
import argparse
from pathlib import Path
import re
from statistics import median


def requests(lines):
    """Keep request boundaries even for cancelled or incomplete generations."""
    row = None
    for line in lines:
        if line.startswith("Accepted "):
            row = dict(prompt=0.0, prefill=0.0, cached=0)
        if row is None:
            continue
        if line.startswith("Prefix reuse "):
            row["cached"] = int(line.split()[2])
        elif line.startswith("V4.1 prefill "):
            row["prefill"] += float(line.split(" in ")[1].split("s")[0])
        elif line.startswith("V4.1 prompt "):
            row["prompt"] += float(line.split(" in ")[1].split("s")[0])
        elif line.startswith("V4.1 profile |"):
            match = re.search(r"first ([\d.]+)s \| (\d+) after first in ([\d.]+)s .*? (\d+) reads", line)
            if match:
                first, count, elapsed, misses = match.groups()
                row.update(first=float(first), count=int(count), elapsed=float(elapsed), misses=int(misses))
        elif line.startswith("V4.1 split |"):
            row["read"] = float(line.split(" read ")[1])
            row["rows"] = int(line.split("|")[1].split()[0])
        elif line.startswith("Streaming usage sent "):
            if row.get("count") and row.get("elapsed") and "read" in row:
                yield row
            row = None


def summarize(rows):
    count = sum(r["count"] for r in rows)
    if not count:
        raise ValueError("No matching completed streams with V4.1 split timings")
    return dict(
        requests=len(rows),
        after_first=count,
        read_ms_per_token=sum(r["read"] * r["count"] for r in rows) / count,
        misses_per_token=sum(r["misses"] for r in rows) / count,
        demand_rows_per_token=sum(r["rows"] for r in rows) / count,
        decode_tps=count / sum(r["elapsed"] for r in rows),
        median_first_s=median(r["first"] for r in rows),
        median_prompt_outside_prefill_s=median(r["prompt"] - r["prefill"] for r in rows),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--cached", type=int, help="Keep only requests with this exact prefix reuse")
    args = parser.parse_args()
    with args.log.open() as stream:
        rows = [r for r in requests(stream) if args.cached is None or r["cached"] == args.cached]
    try:
        result = summarize(rows)
    except ValueError as error:
        parser.error(str(error))
    for key, value in result.items():
        print(key, round(value, 4))


if __name__ == "__main__":
    main()
