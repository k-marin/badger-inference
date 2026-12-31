"""Check Swift's Metal W8A8 path against independent per-group reference math."""

from pathlib import Path

import mlx.core as mx
import numpy as np


def kernel(name, inputs, outputs):
    patch = Path(__file__).with_name("flash.patch").read_text()
    code = "\n".join(line.removeprefix("+") for line in patch.splitlines())
    body = code.split(f'name: "{name}"')[1].split('source: """')[1].split('"""')[0]
    return mx.fast.metal_kernel(name=name, input_names=inputs.split(),
                                output_names=outputs.split(), source=body)


def check():
    pack = kernel("badger_pack_a8", "x", "a stats")
    project = kernel("badger_w8a8", "a stats w sc bias", "y")
    mx.random.seed(715)
    n = 128
    for d in (2560, 6144):
        groups = d // 64
        w = mx.random.randint(0, 256, (n, groups, 64), dtype=mx.uint8)
        sc = mx.random.uniform(0, 0.001, (n, groups), dtype=mx.float16)
        bias = mx.random.uniform(-0.1, 0, (n, groups), dtype=mx.float16)
        for s in range(3, 9):
            x = mx.random.uniform(-2, 2, (s, groups, 64), dtype=mx.float16)
            x[0, 0] = 0
            x[1, 1] = -1
            a, stats = pack(inputs=[x], grid=(s*d//2, 1, 1), threadgroup=(128, 1, 1),
                            output_shapes=[x.shape, (s, groups, 2)],
                            output_dtypes=[mx.int8, mx.float32])
            peak = mx.max(mx.abs(x.astype(mx.float32)), axis=-1, keepdims=True)
            rounded = mx.round(x * (127 / mx.where(peak > 0, peak, 1)))
            assert mx.array_equal(a, rounded).item(), (s, d)
            y = project(inputs=[a, stats, w.view(mx.uint32), sc, bias],
                        template=[("T", mx.float16), ("D", d), ("S", s), ("N", n)],
                        grid=(n*32, 1, 1), threadgroup=(64, 1, 1),
                        output_shapes=[(s, n)], output_dtypes=[mx.float16])[0]
            restored = rounded * (peak / 127)
            weights = w.astype(mx.float32) * sc[..., None] + bias[..., None]
            # Use CPU FP32 for the reference, independent of Metal matmul precision.
            expected = mx.array(np.asarray(restored).reshape(s, d) @ np.asarray(weights).reshape(n, d).T)
            assert mx.allclose(y, expected, rtol=0.001, atol=0.0001).item(), (s, d)
    print("Passed W8A8 quantization and affine projection at widths 3 through 8")


if __name__ == "__main__":
    if not __debug__ or not mx.metal.is_available():
        raise SystemExit("Requires Metal and enabled assertions")
    check()
