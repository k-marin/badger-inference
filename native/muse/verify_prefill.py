"""Compare identical Muse prefill passes with overlap disabled and enabled."""
import argparse
import json
from pathlib import Path
import sys
import time

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache
import psutil
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from badger_inference.budget import status_file
from badger_inference.checkpoint import Store
from badger_inference.config import path_of, profiles
from badger_inference.engine import load
from badger_inference.planning import choose


def check_idle(alias):
    file = status_file(alias)
    if not file.exists():
        return
    status = json.loads(file.read_text())
    try:
        if psutil.Process(status["pid"]).create_time() == status["started"]:
            raise SystemExit(f"Stop {alias} before running prefill verification")
    except psutil.NoSuchProcess:
        pass


def forward(model, store, ids, overlap):
    for page in store.budget.pages:
        page.trim(0)
    store.budget.tick(mx.get_active_memory(), True)
    store.overlap = overlap
    store.stages = 0
    cache = make_prompt_cache(model)
    mx.clear_cache()
    mx.reset_peak_memory()
    reads = store.reads
    start = time.perf_counter()
    logits = model(mx.array([ids]), cache=cache)[0, -1]
    mx.eval(logits)
    elapsed = time.perf_counter() - start
    print(json.dumps(dict(overlap=overlap, staged_layers=store.stages,
                          layers=len(cache), tokens=len(ids), seconds=elapsed,
                          reads=store.reads - reads, peak_mlx_gb=mx.get_peak_memory() / 1e9)),
          flush=True)
    if overlap and not store.stages:
        raise RuntimeError("No staged layers. Check reader build, input length and memory headroom.")
    return logits, cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=9731)
    parser.add_argument("--layers", type=int, help="Use only the first N layers")
    parser.add_argument("--staged-first", action="store_true")
    opts = parser.parse_args()
    alias = "staccs-Muse-Spark-Open-816B-A42B-lecore-mlx"
    check_idle(alias)
    profile = profiles()[alias]
    if not 6144 <= opts.tokens <= min(20480, profile["input"]):
        parser.error("Choose 6144 to 20480 tokens within the profile limit")
    store = Store(path_of(profile)).validate()
    try:
        if store.family != "muse_spark":
            raise ValueError("Requires a Muse Spark text checkpoint")
        plan = choose(store, profile, "hybrid", profile["ram_gb"])
        tokenizer = Tokenizer.from_file(str(store.root / "tokenizer.json"))
        src = "Return only Python. Write a function to sort integer keys in this dictionary.\n"
        src += "".join(f"def item_{i}(v):\n    return [n * {i} for n in v if n > 0]\n"
                       for i in range(1100))
        ids = tokenizer.encode(src, add_special_tokens=False).ids[:opts.tokens]
        if len(ids) != opts.tokens:
            raise ValueError("Unexpected tokenizer length")
        model = load(store, alias, plan, False)
        if not store.reader:
            raise ValueError("Enable Metal rows and build native/muse first")
        if opts.layers is not None:
            if not 2 <= opts.layers <= len(model.layers):
                parser.error("Select at least two available layers")
            model.model.layers = model.layers[:opts.layers]
        a, first = forward(model, store, ids, opts.staged_first)
        b, second = forward(model, store, ids, not opts.staged_first)
        if not mx.array_equal(a, b).item() or len(first) != len(second):
            raise ValueError("Mismatch in final logits or layer count")
        for i, (u, v) in enumerate(zip(first, second)):
            if (u.offset != len(ids) or v.offset != len(ids)
                    or len(u.state) != len(v.state)
                    or any(not mx.array_equal(x, y).item() for x, y in zip(u.state, v.state))):
                raise ValueError(f"KV state mismatch in layer {i}")
        print(f"Final logits and KV states matched across {len(first)} layers")
    finally:
        store.close()


if __name__ == "__main__":
    main()
