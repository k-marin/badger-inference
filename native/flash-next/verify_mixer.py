"""Compare two Flash Next Q8 hyperconnection up kernels bit for bit."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx


def kernel(path, name):
    text = path.read_text()
    header = text.split('private let mlxOperationsHeader = """')[1].split('"""')[0]
    body = text.split('name: "badger_up8"')[1].split('source: """')[1].split('"""')[0]
    return mx.fast.metal_kernel(
        name=name, input_names=["gate", "normed", "w", "scales", "biases"],
        output_names=["mixed"], source=body, header=header,
    )


def check(before, after, benchmark):
    kernels = (kernel(before, "up8_before"), kernel(after, "up8_after"))
    timings = {n: ([], []) for n in range(3, 9)}
    checked = 0

    def sample(*shape):
        return mx.random.normal(shape).astype(mx.float16)

    for seed in (626, 224, 622):
        mx.random.seed(seed)
        # The fused down projection leaves four unactivated inject columns
        # after the 320 gates. The up projection must skip these on every row.
        for stride in (324, 320):
            weights = mx.quantize(sample(10240, 320) / 20, group_size=64, bits=8)
            for n in range(1, 17):
                normed = sample(n, 10240)
                gate = sample(n, stride)

                def mix(index):
                    return kernels[index](
                        inputs=[gate, normed, *weights],
                        template=[("T", mx.float16), ("S", n), ("STRIDE", stride)],
                        grid=(128 * 2560, 1, 1), threadgroup=(128, 1, 1),
                        output_shapes=[(n, 2560)], output_dtypes=[mx.float16],
                    )[0]

                expected, actual = mix(0), mix(1)
                mismatches = mx.sum(expected.view(mx.uint16) != actual.view(mx.uint16)).item()
                if mismatches:
                    raise AssertionError(
                        f"seed {seed}, {n} rows, stride {stride}, {mismatches} FP16 outputs differ"
                    )
                checked += actual.size
                if benchmark and stride == 324 and n in timings:
                    # Each batch reuses its weight table. Alternate the two
                    # kernels to reduce the impact of GPU frequency changes.
                    for trial in range(11):
                        for index in (trial % 2, 1 - trial % 2):
                            batch = [mix(index) for _ in range(48)]
                            start = perf_counter()
                            mx.eval(*batch)
                            timings[n][index].append((perf_counter() - start) * 1e6 / len(batch))

    print(f"Bitwise match for {checked} FP16 values at widths 1–16 and strides 320 and 324")
    if benchmark:
        for n, samples in timings.items():
            print(n, "rows, hot median us (before, after)", *[round(median(v), 2) for v in samples])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path, help="Original Qwen4ExpKernels.swift")
    parser.add_argument("after", type=Path, help="Modified Qwen4ExpKernels.swift")
    parser.add_argument("--bench", action="store_true", help="Time the isolated up projection")
    args = parser.parse_args()
    if not mx.metal.is_available():
        parser.error("Requires MLX with Metal support")
    check(args.before, args.after, args.bench)
