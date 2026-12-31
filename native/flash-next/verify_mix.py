"""Compare fused Flash Next hyperconnections with the separate FP16 operations."""
import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx


def check(path, benchmark):
    text = path.read_text()
    header = text.split('private let mlxOperationsHeader = """')[1].split('"""')[0]

    def kernel(name, inputs, outputs):
        source = text.split(f'name: "{name}"')[1].split('source: """')[1].split('"""')[0]
        return mx.fast.metal_kernel(name=name, input_names=inputs.split(),
                                    output_names=outputs.split(), source=source, header=header)

    dense = kernel("badger_dense8", "x w sc bias", "y")
    up = kernel("badger_up8", "gate normed w scales biases", "mixed")
    mx.random.seed(621)
    half = mx.float16

    def sample(*shape):
        return mx.random.normal(shape).astype(half)

    def exact(a, b, label):
        assert mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item(), (label, n, rows, mx.sum(a != b).item())

    @mx.compile
    def activate(y):
        z = y / 4
        return z * mx.sigmoid(z)

    up_weights = mx.quantize(sample(10240, 320) / 20, group_size=64, bits=8)
    for rows in (320, 324):
        weights = mx.quantize(sample(rows, 10240) / 100, group_size=64, bits=8)
        for n in range(3, 17):
            result = sample(n, 4, 2560)

            def project(act):
                return dense(inputs=[result, *weights], grid=(32*rows, 1, 1), threadgroup=(64, 1, 1),
                             template=[("T", half), ("D", 10240), ("S", n), ("N", rows), ("ACT", act)],
                             output_shapes=[(n, rows)], output_dtypes=[half])[0]

            raw, fused = project(0), project(1)
            gate = activate(raw[:, :320])
            exact(gate, fused[:, :320], "activation")
            if rows == 324:
                exact(raw[:, 320:], fused[:, 320:], "inject")

            def mix(values, stride):
                return up(inputs=[values, result, *up_weights], grid=(128*2560, 1, 1),
                          threadgroup=(128, 1, 1), output_shapes=[(n, 2560)], output_dtypes=[half],
                          template=[("T", half), ("S", n), ("STRIDE", stride)])[0]

            exact(mix(gate, 320), mix(fused, rows), "mixed")

            if benchmark and rows == 324 and n in (4, 8, 12, 16):
                # Compare equal batches of hot projections. Alternate the order
                # to reduce timing bias from GPU clock changes.
                times = [[], []]
                for trial in range(12):
                    for flag in (trial % 2, 1 - trial % 2):
                        outputs = []
                        for _ in range(32):
                            values = project(flag)
                            outputs.append(mix(values, rows) if flag else mix(activate(values[:, :320]), 320))
                        start = perf_counter()
                        mx.eval(*outputs)
                        times[flag].append((perf_counter() - start) * 1e6 / len(outputs))
                print(n, "projection pair us (separate, fused)", *[round(median(t), 2) for t in times])
    print("Exact FP16 hyperconnection outputs for widths 3–16, with and without inject columns")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kernels", type=Path, required=True)
    parser.add_argument("--bench", action="store_true", help="time hot Q8 projection pairs")
    args = parser.parse_args()
    if not __debug__ or not mx.metal.is_available():
        parser.error("Run without Python optimization on a Metal device")
    check(args.kernels, args.bench)
