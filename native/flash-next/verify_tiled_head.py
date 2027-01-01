"""Check the packed M5 vocabulary projections against the stock M5 FP16 bits."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np


def check(path, bench):
    source = path.read_text()
    if path.suffix == ".patch":
        source = "\n".join(line.removeprefix("+") for line in source.splitlines())
    n, d = 248_320, 2560
    rng = np.random.default_rng(96032)

    def kernel(name, inputs, output="y"):
        body = source.split(f'name: "{name}"')[1].split('source: """')[1].split('"""')[0]
        return mx.fast.metal_kernel(
            name=name, input_names=inputs.split(), output_names=[output], source=body,
            header=("#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                    if output == "y" else ""),
        )

    pack = kernel("badger_tile_head", "w sc bias", "packed")
    original = kernel("badger_m5_q8", "x w sc bias")
    tiled = kernel("badger_m5_tiled_head", "x packed")
    weights = mx.array(rng.integers(1 << 32, size=(n, d//4), dtype=np.uint32))
    scales = mx.array(rng.uniform(0, 0.001, (n, d//64)).astype(np.float16))
    bias = mx.array(rng.uniform(-0.1, 0, (n, d//64)).astype(np.float16))
    raw = [weights, scales, bias]
    mx.eval(*raw)
    blocks = n // 32 * (d // 64)
    packed = pack(inputs=raw, template=[("D", d)], grid=(128 * blocks, 1, 1),
                  threadgroup=(128, 1, 1), output_shapes=[(blocks*136*4,)],
                  output_dtypes=[mx.uint32])[0]
    mx.eval(packed)
    count = 0
    for s in (5, 7, 8, 3, 4, 6, 9, 12, 16, 2, 10, 11, 13, 14, 15):
        values = rng.uniform(-1, 1, (s, d)).astype(np.float16)
        values[0] = 0
        x = mx.array(values)
        cases = [(n, 288)]
        if s == 7:
            cases.extend(((96_032, 288), (65_824, 288), (96_064, 320), (148_608, 320),
                          (65_856, 320)))
        for columns, tail in cases:
            def run(flag, output=mx.float16):
                return (tiled if flag else original)(
                    inputs=[x, packed] if flag else [x, *raw],
                    template=[("D", d), ("S", s), ("N", columns),
                              ("SKIP", n - columns), ("TAIL", tail)],
                    grid=(columns, 1, 1), threadgroup=(64, 1, 1),
                    output_shapes=[(s, columns)], output_dtypes=[output])[0]

            before, after = run(False), run(True)
            if not mx.array_equal(before.view(mx.uint16), after.view(mx.uint16)).item():
                raise AssertionError((s, columns, tail))
            if s == 7:
                fp32 = run(True, mx.float32)
                if not mx.array_equal(fp32.astype(mx.float16).view(mx.uint16), before.view(mx.uint16)).item():
                    raise AssertionError(("rounded draft", columns, tail))
                if mx.array_equal(fp32, before.astype(mx.float32)).item():
                    raise AssertionError(("lost draft precision", columns, tail))
            count += before.size
            if bench and (s, columns) in ((3, n), (5, n), (8, n), (7, 96_032)):
                times = [[], []]
                for trial in range(14):
                    for flag in (trial % 2, 1 - trial % 2):
                        batch = [run(flag) for _ in range(6)]
                        start = perf_counter()
                        mx.eval(*batch)
                        if trial >= 2:
                            times[flag].append(1000 * (perf_counter() - start) / len(batch))
                print(s, columns, "ms (original, tiled)", *[round(median(t), 4) for t in times],
                      flush=True)
    print(f"Bitwise FP16 match for {count} full and shortlisted logits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernels", type=Path,
                        default=Path(__file__).with_name("flash.patch"))
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    if not mx.metal.is_available():
        parser.error("Requires Metal on Apple GPU family 10")
    check(args.kernels, args.bench)
