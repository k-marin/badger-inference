"""Check both paired projections independently on real Muse Spark rows."""
import sys
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from badger_inference.adapters.muse_metal import project
from badger_inference.checkpoint import Store
from badger_inference.config import path_of, profiles
from badger_inference.engine import Page, metal_rows


def main():
    store = Store(path_of(profiles()["staccs-Muse-Spark-Open-816B-A42B-lecore-mlx"])).validate()
    metal_rows(store)
    mx.random.seed(42)
    checked = 0
    for layer in (0, 13, 50):
        page = Page(store, layer, 9)
        if not page.paired:
            raise ValueError("Requires Muse affine Q2 projections and enabled Metal slots")
        ids = mx.array([[[15, 19, 98, 0, 55, 255, 13, 44]]], mx.uint32)
        op, local = page.prepare(ids)
        for _ in range(8):
            x = mx.random.normal((1, 1, 4096)).astype(mx.bfloat16)
            z = mx.expand_dims(x, (-2, -3))
            targets = op.up_proj(z, local), op.gate_proj(z, local)
            for actual, expected in zip(project(op, x, local), targets):
                if actual.shape != expected.shape or not mx.array_equal(actual, expected).item():
                    raise ValueError(f"Projection mismatch in layer {layer}")
                checked += actual.size
    print(f"Checked {checked:,} projection outputs. All equal.")


if __name__ == "__main__":
    main()
