"""Compare split Q8 greedy decisions with the actual full M5 Metal kernel."""
from pathlib import Path
import mlx.core as mx

text = "\n".join(line.removeprefix("+") for line in
                 Path(__file__).with_name("flash.patch").read_text().splitlines())


def kernel(name, inputs, outputs, m5=True):
    body = text.split('name: "' + name + '"')[1].split('source: """')[1].split('"""')[0]
    return mx.fast.metal_kernel(name=name, input_names=inputs.split(), output_names=outputs.split(),
                                source=body, header="#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n" if m5 else "")


pack = kernel("badger_split_pack", "w sc bias", "high low errors", False)
score = kernel("badger_split_score", "x high low sc bias radii lengths upper best", "scores ceiling")
full = kernel("badger_m5_q8", "x w sc bias", "y")


def check():
    mx.random.seed(821)
    n, d = 8192, 2560
    w, sc, bias = mx.quantize(mx.random.normal((n, d)).astype(mx.float16), group_size=64, bits=8)
    blocks = n*d//32
    hi, lo, errors = pack(inputs=[w, sc, bias], grid=(blocks, 1, 1), threadgroup=(128, 1, 1),
                          output_shapes=[(5*blocks,), (3*blocks,), (n, d//32, 2)],
                          output_dtypes=[mx.uint32, mx.uint32, mx.float32])
    norms = mx.sqrt(errors.sum(axis=1))
    radii = norms[:, 0]*1.001 + norms[:, 1]*0.001 + 1e-6
    for s in range(3, 17):
        x = mx.random.normal((s, d)).astype(mx.float16)
        if s % 2 == 0:
            x = mx.dequantize(w[:s], sc[:s], bias[:s], group_size=64, bits=8)
        if s == 3:
            x[0] = 0
        lengths = mx.sqrt(mx.square(x.astype(mx.float32)).sum(axis=1))
        params = [("D", d), ("S", s), ("N", n)]
        common = dict(grid=(n, 1, 1), threadgroup=(64, 1, 1))
        ref = full(inputs=[x, w, sc, bias], template=params+[("SKIP", 0), ("TAIL", 288)], **common,
                   output_shapes=[(s, n)], output_dtypes=[mx.float16])[0]

        def run(exact, upper, best):
            return score(inputs=[x, hi, lo, sc, bias, radii, lengths, upper, best],
                         template=params+[("EXACT", exact)], **common,
                         output_shapes=[(s, n), (1,) if exact else (s, n)], output_dtypes=[mx.float16]*2)

        lower, upper = run(0, x, x)
        actual = run(1, upper, lower.max(axis=1))[0]
        assert mx.all((lower <= ref) & (ref <= upper)).item()
        assert mx.all((ref == actual) | (actual == -mx.inf)).item()
        assert mx.array_equal(ref.argmax(axis=1), actual.argmax(axis=1)).item()
        if s % 2 == 0:
            assert mx.any(actual == -mx.inf).item()
        print(s, "rows passed, fraction refined", mx.isfinite(actual).astype(mx.float32).mean().item())


if __name__ == "__main__":
    if not __debug__ or not mx.metal.is_available():
        raise SystemExit("Requires M5 and assertions")
    check()
