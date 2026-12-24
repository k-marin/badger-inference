"""Compare patched QSA partials against the original per-position traversal."""
import argparse
import random
from pathlib import Path
import mlx.core as mx


def partials(path, name):
    source = path.read_text().split('private let qsaPartialsSource = """')[1].split('"""')[0]
    return mx.fast.metal_kernel(
        name=name, input_names=["q", "k", "v", "top", "params", "scale"],
        output_names=["pm", "pl", "po"], source=source,
    )


def check(old, new):
    random.seed(28)
    mx.random.seed(28)
    dtype = mx.float16
    capacity, heads, kv, dims = 24576, 24, 2, 256
    keys, values = [mx.random.normal((1, kv, capacity, dims), dtype=dtype) for _ in range(2)]
    total = 0
    for r in (3, 4, 7):
        for n in (1, 2, 3, 5, 7):
            for first in (2051, 22457):
                picks = min(512, first // r)
                chunks = ((picks + 1) * r + 31) // 32
                ids = [random.sample(range((first + i + 1) // r), picks) for i in range(n)]
                # Also exercise a masked future block.
                ids[0][-1] = (first + n) // r + 1
                q = mx.random.normal((1, heads, n, dims), dtype=dtype)
                args = dict(
                    inputs=[q, keys, values, mx.array(ids, dtype=mx.uint32),
                            mx.array([first]), mx.array([0.0625])],
                    template=[("T", dtype), ("H", heads), ("KVH", kv), ("D", dims),
                              ("R", r), ("KB", picks), ("CH", 32), ("S", n)],
                    grid=(32 * (heads // kv) * chunks, kv, n),
                    threadgroup=(32 * (heads // kv), 1, 1),
                    output_shapes=[(n*heads*chunks,)] * 2 + [(n*heads*chunks*dims,)],
                    output_dtypes=[mx.float32] * 3,
                )
                for a, b in zip(old(**args), new(**args)):
                    if not mx.array_equal(a.view(mx.uint32), b.view(mx.uint32)).item():
                        raise AssertionError((r, n, first))
                total += 1
    print("Bitwise identical sparse KV partials in", total, "cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    check(partials(args.baseline, "before_qsa"), partials(args.candidate, "after_qsa"))
