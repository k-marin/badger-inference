"""Verify Flash Next Q8 input projections and optionally time a 48-layer sweep.

Run on an M5 with an MLX-enabled Python. Timing uses independent synthetic
weights for every layer (~4 GiB total with both layouts). It excludes packing,
graph construction, recurrent updates, attention and output projections.
"""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np


D = 2560
RECURRENT = (10240, 6144, 48, 48)  # QKV, Z, B, A
ATTENTION = (12288, 512, 512, 640)  # Q with gate, K, V, index QK
MODES = ("separate", "dense", "m5", "tiled")


def check(path, widths, trials):
    source = path.read_text()
    if path.suffix == ".patch":
        source = "\n".join(line.removeprefix("+") for line in source.splitlines())

    def kernel(name, inputs, output="y"):
        body = source.split(f'name: "{name}"')[1].split('source: """')[1].split('"""')[0]
        header = ("#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                  if name.startswith("badger_m5_") else "")
        return mx.fast.metal_kernel(name=name, input_names=inputs.split(), output_names=[output],
                                    source=body, header=header)

    pack = kernel("badger_tile_head", "w sc bias", "packed")
    dense = kernel("badger_dense8", "x w sc bias")
    m5 = kernel("badger_m5_q8", "x w sc bias")
    tiled = kernel("badger_m5_tiled_head", "x packed")
    rng = np.random.default_rng(16480)

    def layer(parts):
        n = sum(parts)
        raw = [
            mx.array(rng.integers(1 << 32, size=(n, D//4), dtype=np.uint32)),
            mx.array(rng.uniform(0, .001, (n, D//64)).astype(np.float16)),
            mx.array(rng.uniform(-.1, 0, (n, D//64)).astype(np.float16)),
        ]
        blocks = n // 32 * (D // 64)
        packed = pack(inputs=raw, template=[("D", D)], grid=(128 * blocks, 1, 1),
                      threadgroup=(128, 1, 1), output_shapes=[(blocks * 136 * 4,)],
                      output_dtypes=[mx.uint32])[0]
        # The worker's separate linear projections are views of the fused weights.
        edges = np.cumsum((0, *parts)).tolist()
        split = [[a[start:end] for a in raw] for start, end in zip(edges, edges[1:])]
        mx.eval(*raw, packed, *[a for group in split for a in group])
        return raw, split, packed

    def project(mode, x, weights):
        raw, split, packed = weights
        if mode == "separate":
            # The split outputs feed different consumers. No concatenate in timing.
            return [mx.quantized_matmul(x, *group, group_size=64, bits=8) for group in split]
        n, s = raw[0].shape[0], x.shape[1]
        template = [("D", D), ("S", s), ("N", n)]
        args = dict(output_shapes=[(1, s, n)], output_dtypes=[mx.float16])
        if mode == "dense":
            return dense(inputs=[x, *raw], template=[("ACT", 0), ("T", mx.float16), *template],
                         grid=(32 * n, 1, 1), threadgroup=(64, 1, 1), **args)
        return (m5 if mode == "m5" else tiled)(
            inputs=[x, *raw] if mode == "m5" else [x, packed],
            template=[*template, ("SKIP", 0), ("TAIL", 0)], grid=(n, 1, 1),
            threadgroup=(32 if n % 64 else 64, 1, 1), **args)

    checked = 0
    for parts in (RECURRENT, ATTENTION):
        n = sum(parts)
        weights = layer(parts)
        # Independently check both sides of each split, including the non-tile
        # boundary between the 48-channel B and A projections.
        rows = np.unique(np.concatenate([
            np.clip(edge + np.arange(-32, 32), 0, n-1)
            for edge in np.cumsum((0, *parts))
        ] + [np.linspace(0, n-1, 128, dtype=int)]))
        w, scale, bias = (np.asarray(a)[rows] for a in weights[0])
        codes = w.view(np.uint8).reshape(len(rows), -1, 64).astype(np.float32)
        affine = codes * scale[:, :, None] + bias[:, :, None]
        # The M5 kernels round affine weights to half before FP32 accumulation.
        ref = affine.astype(np.float16).reshape(-1, D).astype(np.float32)
        for s in widths:
            values = rng.uniform(-1, 1, (s, D)).astype(np.float16)
            values[0] = 0
            x = mx.array(values[None])
            expected = values.astype(np.float32) @ ref.T
            results = {}
            for mode in MODES:
                arrays = project(mode, x, weights)
                y = arrays[0] if len(arrays) == 1 else mx.concatenate(arrays, axis=-1)
                output = np.asarray(y)[0]
                if not np.isfinite(output).all():
                    raise AssertionError((mode, n, s, "non-finite projection"))
                # MLX and dense8 use different reductions and weight rounding.
                tol = (.001, .0001) if mode in ("m5", "tiled") else (.005, .01)
                np.testing.assert_allclose(output[:, rows], expected, rtol=tol[0], atol=tol[1],
                                           err_msg=f"{mode=} {n=} {s=}")
                results[mode] = output
            np.testing.assert_array_equal(results["m5"].view(np.uint16),
                                          results["tiled"].view(np.uint16), err_msg=f"{n=} {s=}")
            checked += s*n
    print(f"M5 and tiled matched {checked} FP16 values bit for bit. All four paths passed "
          "sampled CPU checks.", flush=True)
    if not trials:
        return

    # One full pass reads ~2 GiB. Do not repeatedly time a cache-resident layer.
    layers = [layer(parts) for parts in (RECURRENT, RECURRENT, RECURRENT, ATTENTION) * 12]
    print("width,separate_ms,dense_ms,m5_ms,tiled_ms", flush=True)
    for s in widths:
        xs = [mx.array(rng.uniform(-1, 1, (1, s, D)).astype(np.float16)) for _ in layers]
        mx.eval(*xs)
        timings = {mode: [] for mode in MODES}
        for trial in range(trials + 3):
            for mode in rng.permutation(MODES):
                batch = [a for x, weights in zip(xs, layers) for a in project(mode, x, weights)]
                start = perf_counter()
                mx.eval(*batch)
                if trial >= 3:
                    timings[mode].append(1000 * (perf_counter() - start))
        print(s, *(f"{median(timings[mode]):.4f}" for mode in MODES), sep=",", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernels", type=Path, default=Path(__file__).with_name("flash.patch"))
    parser.add_argument("--widths", type=int, nargs="+", choices=range(2, 9), default=list(range(2, 9)))
    parser.add_argument("--bench", action="store_true", help="also time 36 recurrent and 12 attention inputs")
    parser.add_argument("--trials", type=int, default=15, help="timed trials per variant after three warmups")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    if not mx.metal.is_available():
        parser.error("Requires Metal on Apple GPU family 10")
    check(args.kernels, args.widths, args.trials if args.bench else 0)
