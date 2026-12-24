"""Opt-in Qwen3-Next integration check on the local 24 GB hybrid test setup."""
import json
import sys
from pathlib import Path

import mlx.core as mx
import psutil
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from badger_inference import server
from badger_inference.budget import status_file
from badger_inference.checkpoint import Store
from badger_inference.config import path_of, profiles
from badger_inference.optimization import select
from badger_inference.planning import choose


def compare(original, resumed):
    if len(original) != len(resumed):
        raise ValueError("Layer count mismatch")
    for i, (x, y) in enumerate(zip(original, resumed)):
        if hasattr(x, "offset"):
            if x.offset != y.offset:
                raise ValueError(f"KV offset mismatch at layer {i}")
            left, right = x.keys_and_values(), y.keys_and_values()
        else:
            left, right = x.state[0], y.state[0]
        if len(left) != len(right) or any(
            not mx.array_equal(a, b).item() for a, b in zip(left, right)
        ):
            raise ValueError(f"State mismatch at layer {i}")


def main():
    alias = "qwen-coder-fast"
    for name in profiles():
        f = status_file(name)
        if f.exists():
            status = json.loads(f.read_text())
            try:
                if psutil.Process(status["pid"]).create_time() == status["started"]:
                    raise SystemExit(f"Stop {name} before verifying")
            except psutil.NoSuchProcess:
                pass
    profile = profiles()[alias]
    store = server.store = Store(path_of(profile)).validate()
    try:
        if store.family != "qwen3_next":
            raise ValueError("Expected Qwen3-Next")
        server.BATCH = 2048
        plan = choose(store, profile, "hybrid", 24, optimize=True)
        store.policy = select(store, plan.mode, "auto")
        server.model = server.load(store, alias, plan, False)
        tokenizer = Tokenizer.from_file(str(store.root / "tokenizer.json"))
        source = "".join(f"def add_{i}(a, b): return a + b + {i}\n" for i in range(250))
        ids = tokenizer.encode(source, add_special_tokens=False).ids[:2112]
        prefix = server.Prefix()
        prefix.start(ids)
        if prefix.boundary != 2048:
            raise ValueError("Expected a saved 2048-token batch")
        prefix.feed([25])
        other = ids[:2080] + [45, 88, 64, 102, 424]
        first = prefix.start(other)
        second = prefix.start(other)
        cold = server.Prefix()
        fresh = cold.start(other)
        if not all(mx.array_equal(fresh, x).item() for x in (first, second)):
            raise ValueError("Final logits differ")
        compare(cold.kv, prefix.kv)
        print(f"Exact logits and cache states across {len(prefix.kv)} layers")
        if prefix.restore_batch(2047):
            raise ValueError("Partial prefix was reused")
        prefix.start([1, 2, 3])
        if prefix.boundary or prefix.recurrent:
            raise ValueError("Changed prompt did not discard the previous state")
        print("Changed prefix discarded saved state")
    finally:
        store.close()


if __name__ == "__main__":
    main()
