"""Compare standalone greedy and DSpark with an empty expert bank for each run."""
import argparse
import json
import os
import sys
from time import perf_counter

import mlx.core as mx

from badger_inference import server
from badger_inference.adapters import deepseek_lookup, deepseek_v41, dsml
from badger_inference.adapters.deepseek_dspark import Draft
from badger_inference.checkpoint import Store
from badger_inference.config import profiles, resolve
from badger_inference.planning import choose

CASES = {
    "count": "Count from 1 to 5, separated by commas. No other text.",
    "python": "Write a Python function to test whether a number is prime.",
    "sql": "Write a SQLite query listing the top 3 customers by total orders. Return only SQL.",
}


def run(store, ids, limit, depth, prefetch, measured, warm):
    model = server.model
    banks = store.vendor._moe_offload_slots
    for b in banks:
        b.drain()
        if not warm:
            b.free = list(range(b.capacity))
            b.slot_of.clear()
        b.limit = prefetch
        b.width = b.capacity - prefetch
        b.hits = b.misses = b.scheduled = b.useful = 0
    model.replays = 0
    prefix = server.Prefix()
    prefix.reset()
    start = perf_counter()
    output = []
    if depth:
        scores, hidden = prefix.start(ids, capture=True)
        draft = Draft(mx, model, hidden, len(ids), depth, measured=measured)
        stream = deepseek_lookup.tokens(mx, model, prefix, scores, [], limit, 0, server.stops,
                                        lambda *_: None, neural=draft)
    else:
        scores = prefix.start(ids)

        def greedy(logits):
            for i in range(limit):
                token = mx.argmax(logits).item()
                if token in server.stops:
                    return
                yield token
                if i + 1 < limit:
                    logits = prefix.feed([token])

        stream = greedy(scores)
    for token in stream:
        if not output:
            first = perf_counter()
        output.append(token)
        last = perf_counter()
    if len(output) < 2:
        raise RuntimeError("Insufficient output for timing")
    return output, dict(depth=depth, prefetch=prefetch, warm=warm, tokens=len(output),
                        ttft=round(first-start, 3), elapsed=round(last-start, 3),
                        decode=round((len(output)-1)/(last-first), 2),
                        accepted=draft.accepted if depth else 0, proposed=draft.proposed if depth else 0,
                        replays=model.replays, misses=sum(b.misses for b in banks),
                        scheduled=sum(b.scheduled for b in banks), useful=sum(b.useful for b in banks))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("alias")
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--ram-gb", type=int, default=100)
    parser.add_argument("--measured", action="store_true")
    parser.add_argument("--warm", action="store_true", help="also repeat with occupied expert slots")
    args = parser.parse_args()
    if args.tokens < 2:
        parser.error("Use at least two tokens")
    os.environ["BADGER_DSPARK_PREFETCH"] = "2"
    p = profiles()[args.alias]
    store = Store(resolve(args.alias)).validate()
    try:
        if store.family != "deepseek_v41":
            raise ValueError("Expected V4.1")
        store.mtp_depth = 5
        deepseek_v41.check_depth(store, 5)
        plan = choose(store, p, "hybrid", args.ram_gb)
        server.store, server.BATCH = store, p["batch"]
        server.stops = {store.cfg["eos_token_id"]}
        server.meter = None
        server.model, chat = deepseek_v41.load(store, args.alias, plan, False)
        if any(b.capacity < store.cfg["text_config"]["num_experts_per_tok"] + 2
               for b in store.vendor._moe_offload_slots):
            raise MemoryError("Need two staging slots beyond the minimum")
        for number, (case, prompt) in enumerate(CASES.items()):
            ids, _, _ = dsml.prepare(chat, dict(messages=[dict(role="user", content=prompt)]))
            modes = [(0, 0), (5, 0), (5, 2)]
            expected = None
            for depth, ahead in modes[number:] + modes[:number]:
                for warm in ([False, True] if args.warm else [False]):
                    tokens, stats = run(store, ids, args.tokens, depth, ahead, args.measured, warm)
                    if expected is None:
                        expected = tokens
                    print(json.dumps(dict(case=case, match=expected == tokens, **stats)), flush=True)
                    if expected != tokens:
                        raise RuntimeError(f"Token mismatch on {case}")
        if any(m == "omlx" or m.startswith("omlx.") for m in sys.modules):
            raise RuntimeError("Unexpected runtime dependency")
    finally:
        store.close()


if __name__ == "__main__":
    main()
