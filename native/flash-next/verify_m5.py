"""Exercise the exact M5 Metal tensor kernel in the Swift LM patch."""
import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np


def timing(run, repeats):
    mx.eval(run())
    samples = []
    for _ in range(9):
        start = perf_counter()
        mx.eval(*[run() for _ in range(repeats)])
        samples.append(1000 * (perf_counter() - start) / repeats)
    return median(samples)


def check(benchmark):
    patch = Path(__file__).with_name("flash.patch").read_text()
    text = "\n".join(line.removeprefix("+") for line in patch.splitlines())
    source = text.split('name: "badger_m5_q8"')[1].split('source: """')[1].split('"""')[0]
    kernel = mx.fast.metal_kernel(
        name="badger_m5_q8", input_names=["x", "w", "sc", "bias"], output_names=["y"],
        source=source, header="#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n")
    original = text.split('name: "badger_dense8"')[1].split('source: """')[1].split('"""')[0]
    baseline = mx.fast.metal_kernel(
        name="badger_dense8", input_names=["x", "w", "sc", "bias"], output_names=["y"],
        source=original)
    rng = np.random.default_rng(471)
    # Include a partial final threadgroup, both recurrent dimensions and
    # the entire vocabulary. Sample FP32 reference channels across all tiles.
    for d, n in [(256, 96), (2560, 16480), (6144, 2560), (2560, 248320)]:
        weights = rng.integers(0, 256, (n, d), dtype=np.uint8)
        scales = rng.uniform(0, 0.001, (n, d//64)).astype(np.float16)
        offsets = rng.uniform(-0.1, 0, scales.shape).astype(np.float16)
        rows = np.unique(np.r_[0:64, n-32:n, np.linspace(0, n-1, 128, dtype=int)])
        # Dequantize in FP32 and round once, matching half FMA.
        dequant = (weights[rows].reshape(len(rows), -1, 64).astype(np.float32)
                   * scales[rows, :, None] + offsets[rows, :, None])
        ref = dequant.astype(np.float16).reshape(-1, d).astype(np.float32)
        args = [mx.array(weights.view(np.uint32)), mx.array(scales), mx.array(offsets)]
        del weights
        for s in range(2, 17):
            x = rng.uniform(-1, 1, (s, d)).astype(np.float16)
            x[0] = 0
            inputs = [mx.array(x), *args]
            template = [("D", d), ("S", s), ("N", n)]

            def run(tensor=True):
                return (kernel if tensor else baseline)(
                    inputs=inputs, template=[*template, ("SKIP", 0), ("TAIL", 288)] if tensor else [("ACT", 0), ("T", mx.float16), *template],
                    grid=(n if tensor else 32*n, 1, 1), threadgroup=(64, 1, 1),
                    output_shapes=[(s, n)], output_dtypes=[mx.float16])[0]

            actual = run()
            values = np.asarray(actual)
            if not np.isfinite(values).all():
                raise ValueError(f"nonfinite output at {s=} {d=} {n=}")
            np.testing.assert_allclose(values[:, rows], x.astype(np.float32) @ ref.T,
                                       rtol=0.001, atol=0.0001)
            if n == 248320:
                # Each shortlist must read exactly the complete projection's
                # leading rows and tail, including both boundary tiles.
                for prefix, tail in ((65_536, 288), (95_744, 288), (65_536, 320),
                                     (95_744, 320), (148_288, 320)):
                    count = prefix + tail
                    compact = kernel(inputs=inputs,
                                     template=[("D", d), ("S", s), ("N", count), ("SKIP", n-count), ("TAIL", tail)],
                                     grid=(count, 1, 1), threadgroup=(64, 1, 1),
                                     output_shapes=[(s, count)], output_dtypes=[mx.float16])[0]
                    expected = np.concatenate((values[:, :prefix], values[:, -tail:]), axis=1)
                    np.testing.assert_array_equal(np.asarray(compact).view(np.uint16),
                                                  expected.view(np.uint16), err_msg=f"{prefix=} {s=}")
            if benchmark and n > 96:
                repeats = 3 if n > 200000 else 24
                before = timing(lambda: run(False), repeats)
                after = timing(run, repeats)
                print(f"{d=} {n=} {s=} baseline {before:.4f} ms, tensor {after:.4f} ms")
        print(f"Passed M5 affine Q8 projection D={d} N={n} widths 2 through 16")


if __name__ == "__main__":
    if not mx.metal.is_available():
        raise SystemExit("Requires Metal on an Apple family 10 GPU")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action="store_true", help="time warm projections in isolation")
    check(parser.parse_args().bench)
