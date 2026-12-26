"""Compare eviction and allocation using local DeepSeek verification routes."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from badger_inference.adapters.deepseek_cache import (
    LEARNING_GROUPS, MissWindow, capacities, learned_layout, pressure_layout,
)


def read_routes(path):
    layers = [[] for _ in range(40)]
    with path.open() as stream:
        for n, line in enumerate(stream):
            layer, *ids = map(int, line.split())
            if (layer != n % 40 or not ids or len(ids) != len(set(ids))
                    or not all(0 <= v < 384 for v in ids)):
                raise ValueError(f"Invalid route on line {n+1}")
            layers[layer].append(ids)
    if len({len(t) for t in layers}) != 1:
        raise ValueError("Incomplete verification group")
    return layers


def replay(trace, old, new, life, resize, start, window=None):
    """Count routed misses, simulating decayed frequency with stable LRU ties."""
    resident, scores, last = {}, {}, {}
    cap, misses = old, 0

    def rank(v):
        return math.log(scores[v]) + math.log(2) / life * last[v]

    for i, group in enumerate(trace):
        if i == resize:
            cap = new
            for v in sorted(resident, key=rank)[:max(0, len(resident)-new)]:
                del resident[v]
        if len(group) > cap:
            raise ValueError("Route exceeds the simulated bank")
        incoming = []
        for v in group:
            scores[v] = 1 + scores.get(v, 0) * 2**((last.get(v, i)-i)/life)
            last[v] = i
            if v in resident:
                resident[v] = resident.pop(v)
            else:
                incoming.append(v)
        if window is not None:
            window.observe(incoming)
        count = len(resident) + len(incoming) - cap
        if count > 0:
            candidates = (v for v in resident if last[v] != i)
            for v in sorted(candidates, key=rank)[:count]:
                del resident[v]
                if window is not None:
                    window.evict(v)
        resident.update(dict.fromkeys(incoming))
        if i >= start:
            misses += len(incoming)
    return misses


def compare(layers, resize, start):
    if not LEARNING_GROUPS <= resize <= start < len(layers[0]):
        raise ValueError("Need the training prefix, resize boundary and held-out groups")
    base = capacities(110)
    counts = [Counter(i for group in t[:LEARNING_GROUPS] for i in group) for t in layers]
    learned = learned_layout(base, capacities(100), counts)
    windows = [MissWindow() for _ in layers]
    for trace, n, window in zip(layers, base, windows, strict=True):
        replay(trace[:resize], n, n, 16, resize, 0, window)
    pressure = pressure_layout(base, capacities(100), windows)
    for label, layout, life in [('fixed', base, 16), ('uniform', [110]*40, 16),
                                ('learned', learned, 16), ('short', base, 8),
                                ('pressure', pressure, 16), ('pressure-short', pressure, 8),
                                ('candidate', pressure, 12.8), ('intermediate', base, 12.8), ('aggressive', base, 4),
                                ('long', base, 32), ('original', base, 64)]:
        misses = sum(replay(t, a, b, life, resize, start)
                     for t, a, b in zip(layers, base, layout, strict=True))
        yield dict(policy=label, half_life=life, slots=sum(layout), misses=misses,
                   logical_GB=round(misses*18800640/1e9, 3))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('trace', type=Path)
    cli.add_argument('--resize', type=int, required=True, help='Groups before reallocation')
    cli.add_argument('--start', type=int, required=True, help='Groups excluded from scoring')
    args = cli.parse_args()
    for result in compare(read_routes(args.trace), args.resize, args.start):
        print(json.dumps(result))
