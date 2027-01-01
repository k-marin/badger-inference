"""Compare the original and grouped Muse calculations on a two-layer subnetwork."""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from badger_inference.adapters import tower  # noqa: E402
from badger_inference.checkpoint import EXPERT, Store  # noqa: E402
from badger_inference.config import path_of, profiles  # noqa: E402
from badger_inference.engine import Page, array, check, mx, nn  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=4097)
    args = parser.parse_args()
    if not 2048 < args.tokens <= 20480:
        parser.error("Expected 2049..20480")
    check()
    mx.set_cache_limit(512 * 1024**2)
    store = Store(path_of(profiles()["staccs-Muse-Spark-Open-816B-A42B-lecore-mlx"])).validate()
    cfg = store.cfg
    a = tower.ModelArgs.from_dict(cfg)
    a.num_hidden_layers = 2
    model = tower.Model(a)
    nn.quantize(
        model,
        class_predicate=lambda p, m: store.quant(p) if p + ".scales" in store.index else False,
    )
    weights = [
        (k, array(store.tensor(k)))
        for k in store.index
        if not EXPERT.match(k)
        and (
            k.startswith(("model.layers.0.", "model.layers.1."))
            or not k.startswith("model.layers.")
        )
    ]
    model.load_weights(weights, strict=True)
    model.eval()
    mx.eval(model.parameters())
    from mlx_lm.models.cache import KVCache

    x = mx.array([[200000] + [(i * 37) % 9999 for i in range(args.tokens - 1)]])
    for step in (2048, 20480):
        kv = [KVCache() for _ in model.layers]
        for i, layer in enumerate(model.layers):
            layer.mlp.switch_mlp = Page(store, i, 32)
        start = time.monotonic()
        store.reads = store.hits = 0
        for n in range(0, x.shape[1], step):
            out = model(x[:, n : n + step], cache=kv)
            mx.eval(out)
        print(
            "Step",
            step,
            "reads",
            store.reads,
            "hits",
            store.hits,
            "sec",
            time.monotonic() - start,
            flush=True,
        )
        if step == 2048:
            base = out
            ref = kv
        else:
            for i in range(2):
                for left, right in zip(kv[i].keys_and_values(), ref[i].keys_and_values()):
                    print("KV error", mx.max(mx.abs(left - right)).item())
                    assert mx.array_equal(left, right).item()
            print("logit error", mx.max(mx.abs(base - out)).item())
            assert mx.array_equal(base, out).item()
    store.close()


if __name__ == "__main__":
    main()
