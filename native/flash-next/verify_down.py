"""Compare Metal expert down-projection outputs for two Qwen4ExpKernels.swift versions."""
import argparse
from pathlib import Path
import random
import statistics
import time
import mlx.core as mx


def kernel(path, name, features=8):
    text = path.read_text()

    def extract(key):
        return text.split('private let ' + key + ' = """')[1].split('    """')[0]

    source = extract("moeExpertsDownSource")
    dynamic = "constexpr int F = " not in source
    compiled = mx.fast.metal_kernel(
        name=name,
        input_names="act shared_gate idx logits dw ds db sdw sds sdb hyper inject".split(),
        output_names=["out"], header=extract("mlxOperationsHeader"),
        source=source,
    )

    def dispatch(*, template, **kwargs):
        if dynamic:
            template = [*template, ("F", features)]
        return compiled(template=template, **kwargs)

    return dispatch


def check(old, new):
    mx.random.seed(31)
    random.seed(31)
    kernels = [kernel(old, "down_control"), kernel(new, "down_candidate", 4)]
    dtype = mx.float16
    d, width, streams = 2560, 640, 4

    def rand(n):
        return mx.random.uniform(-1, 1, (n,), dtype=dtype)

    def weights(n, bits, group):
        return [mx.random.randint(0, 2**31 - 1, (n * bits // 32,), dtype=mx.uint32),
                rand(n // group) * 0.002, rand(n // group) * 0.01]

    weights_in = weights(80 * width * d, 4, 64) + weights(width * d, 8, 128)
    widths = []
    for file in (old, new):
        source = file.read_text().split('private let moeExpertsDownSource = """')[1]
        if "constexpr int F = " in source.split('"""')[0]:
            width_per_group = int(source.split('constexpr int F = ')[1].split(';')[0])
        else:
            width_per_group = (8, 4)[len(widths)]
            assert "(hidden / features), tokens, 1)" in source
        widths.append(width_per_group)
    compared = 0
    for k in (10, 5):
        for n in range(1, 17):
            for pool in (k, 25, 80):
                ids = [i for _ in range(n) for i in random.sample(range(pool), k)]
                inputs = [rand(n * (k + 1) * width), rand(n), mx.array(ids, dtype=mx.uint32),
                          rand(n * k).astype(mx.float32), *weights_in, rand(n * d * streams),
                          rand(n * streams)]
                mx.eval(*inputs)
                args = dict(inputs=inputs, template=[("T", dtype), ("K", k), ("D", d),
                            ("I", width), ("GS", 64), ("G", streams)],

                            threadgroup=(32 * (k + 1), 1, 1),
                            output_shapes=[(n * d * streams,)], output_dtypes=[dtype])
                def run(i):
                    return kernels[i](grid=(32 * (k + 1) * (d // widths[i]), n, 1), **args)[0]

                a, b = (run(i).view(mx.uint16) for i in (0, 1))
                assert mx.array_equal(a, b).item(), (k, n, pool)
                compared += a.size
                if n == 5 and k == 10:
                    samples = [[], []]
                    for _ in range(12):
                        for i in random.sample([0, 1], 2):
                            batch = [run(i) for _ in range(64)]
                            start = time.perf_counter()
                            mx.eval(*batch)
                            samples[i].append((time.perf_counter() - start) * 1e6 / len(batch))
                    print("Expert pool", pool, "median us (old, new)",
                          [round(statistics.median(v), 2) for v in samples])
    print("Exact FP16 match for", compared, "outputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    args = parser.parse_args()
    check(args.old, args.new)
