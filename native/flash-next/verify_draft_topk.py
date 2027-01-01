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


if __name__ == "__main__":
    check()
