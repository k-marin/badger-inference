"""Compare recurrent projection and residual injection against separate MLX operations."""
import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx


def check(path, bench):
    source = path.read_text()
    header = source.split('private let mlxOperationsHeader = """')[1].split('"""')[0]

    def kernel(name, inputs, output):
        body = source.split(f'name: "{name}"')[1].split('source: """')[1].split('"""')[0]
        return mx.fast.metal_kernel(name=name, input_names=inputs.split(),
                                    output_names=[output], source=body, header=header)

    dense = kernel("badger_dense8", "x w sc bias", "y")
    fused = kernel("badger_recurrent_inject", "x w sc bias hyper inject", "updated")

    @mx.compile
    def inject(h, x, gate):
        return h + x * (2 * mx.sigmoid(gate / 4))

    mx.random.seed(617)
    half = mx.float16
    d, hidden = 6144, 2560
    weights = mx.quantize(mx.random.normal((hidden, d)).astype(half) / 80,
                          group_size=64, bits=8)
    checked = 0
    for n in range(3, 17):
        x = mx.random.normal((1, n, d)).astype(half)
        h = mx.random.normal((1, n, 4, hidden)).astype(half)
        gate = mx.random.normal((1, n, 324)).astype(half) * 5
        args = dict(grid=(32 * hidden, 1, 1), threadgroup=(64, 1, 1), output_dtypes=[half])
        params = [("T", half), ("D", d), ("S", n)]

        def separate():
            y = dense(inputs=[x, *weights], output_shapes=[(1, n, 1, hidden)],
                      template=params + [("N", hidden), ("ACT", 0)], **args)[0]
            return inject(h, y, gate[..., 320:, None])

        def combined(stride=324):
            values = gate if stride == 324 else gate[..., 320:]
            return fused(inputs=[x, *weights, h, values], output_shapes=[h.shape],
                         template=params + [("STRIDE", stride)], **args)[0]

        ref = separate()
        for stride in (4, 324):
            result = combined(stride)
            mismatches = mx.sum(ref.view(mx.uint16) != result.view(mx.uint16)).item()
            if mismatches:
                raise AssertionError((n, stride, mismatches, mx.max(mx.abs(ref-result)).item()))
            checked += result.size
        if bench and n in (3, 4, 5, 6, 8, 16):
            times = [[], []]
            for trial in range(10):
                for j in (trial % 2, 1 - trial % 2):
                    batch = [(separate, combined)[j]() for _ in range(24)]
                    start = perf_counter()
                    mx.eval(*batch)
                    times[j].append((perf_counter() - start) * 1e6 / len(batch))
            print(n, "rows, median us (separate, fused)", *[round(median(v), 2) for v in times])
    print("Exact FP16 agreement for", checked, "residual values")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernels", type=Path, required=True)
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    check(args.kernels, args.bench)
