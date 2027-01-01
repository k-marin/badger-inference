"""Time one V4.1 decoder on a fixed input file. Run with Badger servers stopped."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def measure(model, banks, ids, warmup, mx, *, kv=None):
    """Replay tokens, including warm-up. Only timed tokens contribute to bank costs."""
    seconds = sync_seconds = 0.0
    synchronize = mx.synchronize
    original = [bank.reserve for bank in banks]

    def timed_sync(*args, **kwargs):
        nonlocal sync_seconds
        before = time.perf_counter()
        result = synchronize(*args, **kwargs)
        sync_seconds += time.perf_counter() - before
        return result

    def timed(fn):
        def load(rows):
            nonlocal seconds
            before = time.perf_counter()
            result = fn(rows)
            seconds += time.perf_counter() - before
            return result
        return load

    def misses():
        return sum(bank.misses for bank in banks)

    predictions = []
    if kv is None:
        kv = model.make_cache()
    try:
        # Single-process offline benchmark only. Time existing fences without
        # adding any. Route ID copies can still wait for earlier GPU kernels.
        mx.synchronize = timed_sync
        for bank, fn in zip(banks, original, strict=True):
            bank.reserve = timed(fn)
        for pos, token in enumerate(ids):
            if pos == warmup:
                seconds = sync_seconds = 0.0
                initial = misses()
                start = time.perf_counter()
            logits = model(mx.array([[token]]), cache=kv)
            predictions.append(int(mx.argmax(logits[0, -1]).item()))
        elapsed = time.perf_counter() - start
        count = len(ids) - warmup
        return dict(
            tokens=count, warmup=warmup, slots=sum(b.capacity for b in banks) / len(banks),
            slots_min=min(b.capacity for b in banks), slots_max=max(b.capacity for b in banks),
            tokens_per_second=count / elapsed, wall_ms=1000 * elapsed / count,
            explicit_sync_ms=1000 * sync_seconds / count,
            bank_ms=1000 * seconds / count, misses_per_token=(misses() - initial) / count,
            predictions_sha256=hashlib.sha256(json.dumps(predictions).encode()).hexdigest(),
        )
    finally:
        mx.synchronize = synchronize
        for bank, fn in zip(banks, original, strict=True):
            bank.reserve = fn


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("alias")
    ap.add_argument("source", type=Path)
    ap.add_argument("--tokens", type=int, default=256, help="includes warm-up")
    ap.add_argument("--warmup", type=int, default=64)
    ap.add_argument("--prefill", type=int, default=0, help="extra source tokens before the replay")
    ap.add_argument("--repeats", type=int, default=1, help="reset KV but reuse expert banks")
    ap.add_argument("--reference", action="store_true", help="disable native SSD reads and predictive prefetch")
    args = ap.parse_args()
    if args.prefill < 0 or args.repeats < 1:
        ap.error("Expected a nonnegative prefill length and at least one pass")
    if not 0 <= args.warmup < args.tokens:
        ap.error("Expected 0 <= warmup < tokens")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from badger_inference.config import HOME, path_of, profiles

    if any(HOME.glob("*.status.json")):
        ap.error("Stop Badger servers before an offline weight allocation")
    p = profiles()[args.alias]
    total = args.tokens + args.prefill
    if total > p["input"]:
        ap.error("Requested tokens exceed this profile's input limit")

    from badger_inference.adapters import deepseek_v41
    from badger_inference.checkpoint import Store
    from badger_inference.planning import choose
    import mlx.core as mx

    store = Store(path_of(p)).validate()
    if store.family != "deepseek_v41":
        ap.error("Requires a V4.1 checkpoint")
    source = args.source.read_text()
    plan = choose(store, p, "auto", p["ram_gb"], optimize=True)
    if args.reference:
        os.environ["BADGER_DSPARK_PREFETCH"] = "0"
        os.environ["BADGER_NATIVE_ROWS"] = "0"
    model, chat = deepseek_v41.load(store, args.alias, plan, False)
    ids = chat.tokenizer.encode(source, add_special_tokens=False)[:total]
    if len(ids) != total:
        ap.error("Source has too few tokens")
    banks = store.vendor._moe_offload_slots
    fingerprint = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    for i in range(args.repeats):
        kv = model.make_cache()
        stats = {}
        if args.prefill:
            start = time.perf_counter()
            reads = sum(b.misses for b in banks)
            for pos in range(0, args.prefill, p["batch"]):
                chunk = ids[pos:min(args.prefill, pos + p["batch"])]
                scores = model(mx.array([chunk]), cache=kv)[0, -1]
                mx.eval(scores)
            stats = dict(prefill=args.prefill, prefill_s=time.perf_counter() - start,
                         prefill_reads=sum(b.misses for b in banks) - reads,
                         first_prediction=int(mx.argmax(scores).item()))
            del scores
        result = measure(model, banks, ids[args.prefill:], args.warmup, mx, kv=kv)
        result.update(decoder=type(model.lm.layers[0]).__name__, input_sha256=fingerprint,
                      iteration=i+1, **stats)
        print(json.dumps(result, indent=2), flush=True)
        del kv


if __name__ == "__main__":
    main()
