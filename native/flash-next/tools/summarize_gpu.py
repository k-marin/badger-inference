"""Summarize the final complete decode in a Flash Next Metal trace."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import median


def stage(label):
    # MLX appends the dimensions, UP flag and kernel mode to the symbol.
    projection = re.search(r"badger_m5_expert_(?:[0-9]+_){5}([01])_", label)
    if projection:
        return "expert_gate_up" if projection[1] == "1" else "expert_down"
    for needle, name in [
        ("badger_dflash_topk", "draft_topk"),
        ("experts_up", "expert_gate_up"), ("experts_down", "expert_down_combine"),
        ("badger_chain_column_up", "expert_gate_up"), ("badger_chain_column_down", "expert_down"),
        ("badger_chain_column_packed_up", "expert_gate_up"), ("badger_chain_column_packed_down", "expert_down"),
        ("badger_m5_combine", "expert_combine"), ("badger_chain_", "expert_chain"),
        ("router", "routing"), ("badger_routes", "routing"),
        ("gated_delta", "recurrent_update"), ("delta_replay", "recurrent_replay"),
        ("_248320_", "target_head"), ("_65824_", "draft_head"), ("_96032_", "draft_head"),
        ("_65856_", "draft_head"), ("_96064_", "draft_head"), ("_148608_", "draft_head"),
        ("CompiledBroadcastBroadcastBroadcastDivideSigmoidMultiplyBroadcastMultiplyAdd",
         "residual_inject"),
        ("badger_recurrent_inject", "recurrent_projection_inject"),
        ("_16480_", "recurrent_projection"), ("_6144_", "recurrent_projection"),
        ("_13952_", "attention_projection"), ("badger_up8", "residual_mixer"),
        ("_10240_", "residual_mixer"), ("qsa_", "attention"),
        ("Attention", "attention"), ("tree_attention", "attention"),
        ("Softmax", "attention"), ("RoPE", "attention"),
        ("QuantizedMatmul", "other_quantized"), ("RMSNorm", "normalization"),
        ("ArgReduce", "argmax"), ("ArgPartition", "draft_topk"),
        ("BadgerVerification", "direct_moe"), ("ngram", "embedding"),
        ("Matmul", "other_matmul"), ("SliceUpdate", "cache_write"),
    ]:
        if needle in label:
            return name
    return "other"


def summarize(lines):
    buffers, rounds = [], []
    invalid = 0
    for line in lines:
        if line.startswith("BadgerGPU "):
            _, _, ops, submit, start, end, name = line.split(maxsplit=6)
            if int(ops):
                if float(end) > float(start) > 0:
                    buffers.append((float(start), float(end), float(submit), name.strip()))
                else:
                    invalid += 1
        elif line.startswith("BadgerRound "):
            _, index, rows, begin, verify, end = line.split()
            if int(index) == 0:
                rounds.clear()
            rounds.append((int(rows), float(begin), float(verify), float(end)))
    if not rounds or not buffers:
        raise ValueError("Missing decode markers or GPU timestamps")
    buffers.sort()
    totals, counts = defaultdict(float), defaultdict(int)
    experts = [defaultdict(float) for _ in rounds]
    active = delayed = queued = 0
    n = len(rounds)
    start, finish = rounds[0][1], rounds[-1][3]
    cursor = start
    index = 0
    for begin, end, submit, name in buffers:
        if begin >= finish or end <= start:
            continue
        while index+1 < n and begin >= rounds[index+1][1]:
            index += 1
        before = max(start, begin)
        after = min(finish, end)
        # Count overlapping command buffers once. A gap may include other
        # clients' GPU work. Split at submission time to expose host delays.
        if before > cursor:
            host = max(0, min(submit, before) - cursor)
            delayed += host
            queued += before - cursor - host
        active += max(0, after - max(before, cursor))
        cursor = max(cursor, after)
        key = "batch" if name == "batch" else stage(name)
        if key.startswith("expert_") and begin >= rounds[index][2]:
            experts[index][key] += after - before
        if key != "batch":
            if key == "target_head" and begin < rounds[index][2]:
                key = "draft_head"  # A full-vocabulary proposal uses the target's head.
            key = ("draft/" if begin < rounds[index][2] else "verify/") + key
        totals[key] += after - before
        counts[key] += 1
    if not counts:
        raise ValueError("Decode window and GPU timestamps do not intersect")

    def ms(value):
        return round(1000 * value / n, 4)

    result = dict(invalid_timestamps_in_log=invalid, rounds=n, rows=sum(r[0] for r in rounds),
                wall_ms=ms(finish-start),
                covered_ms=ms(active), before_submit_ms=ms(delayed),
                after_submit_ms=ms(queued), tail_ms=ms(finish-cursor),
                stages={key: dict(ms=ms(totals[key]), buffers=counts[key])
                        for key in sorted(totals, key=totals.get, reverse=True)})
    widths, costs = defaultdict(list), defaultdict(list)
    for (width, begin, verify, end), timings in zip(rounds, experts):
        costs[width].append((verify - begin, end - verify, end - begin))
        if timings:
            widths[width].append(timings)
    # Wall times include host work and queue delays, including any overlap.
    # Use all rounds, even when command batching hides individual kernels.
    result["wall_ms_by_width"] = {
        str(width): dict(rounds=len(group), **{
            key: round(1000 * median(t[i] for t in group), 3)
            for i, key in enumerate(("draft", "verify", "cycle"))
        }) for width, group in sorted(costs.items())
    }
    if widths:
        result["expert_ms_by_width"] = {
            str(width): dict(rounds=len(group), **{
                key: round(1000 * median(t[key] for t in group), 3)
                for key in sorted(set().union(*group))
            }) for width, group in sorted(widths.items())
        }
    return result


def summarize_routes(lines):
    """Count issued groups across a whole log, excluding single-token prompt tails."""
    widths = defaultdict(lambda: defaultdict(int))
    totals = defaultdict(int)
    for line in lines:
        if not line.startswith("BadgerRoutes "):
            continue
        match = re.fullmatch(
            r"BadgerRoutes rows=(\d+) unique=(\d+) groups=(\d+) singles=(\d+) pairs=(\d+) triples=(\d+) cap4=(\d+)"
            r"(?: tail=(\d+))?",
            line.strip())
        if not match:
            raise ValueError("Invalid expert routing record")
        rows, unique, groups, singles, pairs, triples, cap4, tail = map(int, match.groups("10"))
        routes = 10 + (rows-1)*tail
        if not (1 <= rows <= 16 and 1 <= tail <= 10 and 10 <= unique <= cap4 <= groups <= routes
                and singles + pairs + triples == groups and singles + 2*pairs + 3*triples == routes):
            raise ValueError("Inconsistent expert routing counts")
        if rows == 1:
            continue
        record = dict(layers=1, unique=unique, groups=groups, singles=singles,
                      pairs=pairs, triples=triples, cap4=cap4)
        for key, n in record.items():
            widths[rows][key] += n
            totals[key] += n
    if not totals:
        raise ValueError("Missing multi-row hybrid expert routing records")
    return dict(totals=dict(totals), by_width={str(w): dict(widths[w]) for w in sorted(widths)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--routes", action="store_true", help="Count multi-row expert groups in the entire log")
    args = parser.parse_args()
    with args.trace.open() as log:
        print(json.dumps(summarize_routes(log) if args.routes else summarize(log), indent=2))
