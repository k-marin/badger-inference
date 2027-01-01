"""Check the DFlash2 Metal selector against a stable full sort."""
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np


def check():
    source = Path(__file__).with_name("DFlash2.swift").read_text()

    def kernel(suffix, inputs):
        name = "badger_dflash_topk" + suffix
        body = source.split(f'name: "{name}"')[1].split('source: """')[1].split('"""')[0]
        return mx.fast.metal_kernel(name=name, input_names=inputs, output_names=["ids", "scores"], source=body)

    stripe = kernel("", ["logits"])
    merge = kernel("_merge", ["indices", "values"])

    def select(x):
        width = x.shape[-1]
        groups = (width + 511) // 512
        values, op = [x], stripe
        template = [("N", width), ("STRIPES", groups)]
        while True:
            values = op(inputs=values, template=template, grid=(32 * groups * 7, 1, 1),
                        threadgroup=(32, 1, 1), output_shapes=[(7, groups * 16)] * 2,
                        output_dtypes=[mx.int32, mx.float32])
            if groups == 1:
                return values
            before, groups, op = groups, (groups + 31) // 32, merge
            template = [("LISTS", before), ("GROUPS", groups)]

    def partition(x):
        ids = mx.argpartition(-x, kth=15, axis=1)[:, :16].astype(mx.int32)
        return ids, mx.take_along_axis(x, ids, axis=1)

    rng = np.random.default_rng(71)
    for n in (16, 512, 513, 65_824, 65_856, 96_032, 96_064, 148_608, 248_320):
        rows = rng.normal(size=(7, n)).astype(np.float32)
        rows[1] = 2
        rows[2] = -np.inf
        rows[3] = np.arange(n) % 7
        rows[4, -16:] = np.inf
        rows[5, ::32] = 20
        rows[6, ::2] = np.nan
        rows[6, 1::2] = -0.0
        ids, scores = select(mx.array(rows))
        rows[np.isnan(rows)] = -np.inf
        ref = np.argsort(-rows, kind="stable")[:, :16]
        np.testing.assert_array_equal(np.array(ids), ref)
        np.testing.assert_array_equal(np.array(scores), np.take_along_axis(rows, ref, axis=1))
        if n in (96_032, 248_320):
            x = mx.array(rng.normal(size=(7, n)).astype(np.float32))
            h = x.astype(mx.float16)
            mx.eval(x, h)
            times = [[], []]
            for trial in range(19):
                for i in (trial % 2, 1 - trial % 2):
                    batch = [select(x) if i else partition(h) for _ in range(16)]
                    start = perf_counter()
                    mx.eval(*[v for pair in batch for v in pair])
                    if trial >= 3:
                        times[i].append(1e6 * (perf_counter() - start) / len(batch))
            print(n, "median us, FP16 partition and FP32 ranked", *[round(median(t), 2) for t in times])
    print("Stable top 16 IDs and scores matched on all nine widths")

    body = source.split('name: "badger_dflash_path"')[1].split('source: """')[1].split('"""')[0]
    path = mx.fast.metal_kernel(name="badger_dflash_path",
                                input_names=["first", "ids", "scores", "projection", "before", "after"],
                                output_names=["result"], source=body)
    ids = mx.arange(112, dtype=mx.int32).reshape(7, 16)
    scores = mx.broadcast_to(-mx.arange(16, dtype=mx.float32), (7, 16))
    # Nonzero predecessor edges can change the conditioned winner, but
    # agreement must always describe raw shortlist rank.
    edges = [mx.array(rng.standard_normal((n, 256))).astype(mx.bfloat16) for n in (7, 112, 112)]
    hints = [0, 17, 47, 99, 64, 95, -1]
    for tree, size, runners in ((0, 15, 3), (1, 71, 3), (1, 71, 6)):
        def run(history):
            first = mx.array([1] + (hints if history else []), dtype=mx.int32)
            return np.array(path(inputs=[first, ids, scores, *edges],
                                 template=[("TREE", tree), ("HISTORY", history), ("RUNNERS", runners)],
                                 grid=(512, 1, 1), threadgroup=(512, 1, 1),
                                 output_shapes=[(size + 7 * history,)], output_dtypes=[mx.int32])[0])

        base, hinted = run(0), run(1)
        np.testing.assert_array_equal(base, hinted[:size])
        np.testing.assert_array_equal(hinted[size:], [0, 1, 1, 2, 0, 1, 2])
        if runners == 3:
            compact = base
    np.testing.assert_array_equal(compact[:29], base[:29])
    projection, before, after = [np.array(x.astype(mx.float32)) for x in edges]
    # Check the entire alternate path with its own preceding token. Using
    # the primary predecessor at any later position would change the result.
    slots = set()
    for b in range(6):
        previous = base[15+b]
        for i in range(b+1, 7):
            slot = 7*b+i if b < 3 else 7*(5-b)+(6-i)
            slots.add(slot)
            if b < 3:
                assert base[29+slot] == compact[29+slot] and base[50+slot] == compact[50+slot]
            products = after[16*i:16*(i+1)] * projection[i] * before[previous]
            logits = products.sum(axis=1) - np.arange(16)
            previous = 16*i + np.argmax(logits)
            assert previous == base[29+slot], (b, i, previous, base[29+slot])
            score = int(10000 / np.exp(logits-logits.max()).sum())
            assert abs(base[50+slot] - score) <= 1, (b, i, score, base[50+slot])
    assert slots == set(range(21))
    print("History ranks and all 21 conditional successors matched")


if __name__ == "__main__":
    check()
