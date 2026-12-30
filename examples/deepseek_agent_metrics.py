"""Summarize one isolated Badger V4.1 profiling log per Agent benchmark."""
import argparse
import json
from pathlib import Path
import re


def summarize(text):
    calls = re.findall(
        r"V4\.1 profile \| first ([\d.]+)s \| (\d+) after first in ([\d.]+)s "
        r"\| [\d.]+ t/s \| (\d+) reads \| (\d+) hits", text)
    inputs = re.findall(r"Accepted (\d+) input tokens, output limit (\d+) tools (\d+)", text)
    if not calls or len(calls) != len(inputs) or len(calls) != text.count("Streaming usage sent"):
        raise ValueError("Expected one complete, profiled stream for each accepted request")
    times = [float(c[0]) for c in calls]
    counts = [int(c[1]) for c in calls]
    decode = [float(c[2]) for c in calls]
    main = counts.index(max(counts))
    reads, hits = map(int, calls[main][3:])
    if not counts[main] or not decode[main] or reads + hits == 0:
        raise ValueError("No measured expert decode")
    return dict(
        requests=len(calls), first_input=int(inputs[0][0]), tools=int(inputs[0][2]),
        first_token_s=times[0], total_output=sum(counts)+len(counts),
        model_s=round(sum(times)+sum(decode), 2),
        weighted_decode_tps=round(sum(counts)/sum(decode), 2),
        longest_output=counts[main]+1, longest_tps=round(counts[main]/decode[main], 2),
        longest_hit_pct=round(100*hits/(reads+hits), 2),
        longest_misses_per_token=round(reads/counts[main], 2),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    for path in parser.parse_args().logs:
        print(json.dumps(dict(log=path.name, **summarize(path.read_text()))))
