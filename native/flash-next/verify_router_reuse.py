"""Check shared router weight reads against the original Metal router, bit for bit."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx


def check(path, benchmark):
    text = path.read_text()

    def kernel(name, marker):
        source = text.split(marker, 1)[1].split('"""', 2)[1]
        return mx.fast.metal_kernel(
            name=name, input_names=["x", "w"], output_names=["logits"], source=source
        )

    original = kernel("qwen4_exp_router", "private let routerSource =")
    reuse = kernel("badger_router_reuse", 'name: "badger_router_reuse"')
    experts, dim = 512, 2560

    def project(x, w, shared):
        n = x.shape[1]
        tile = min(4, n) if shared else 1
        template = [("T", x.dtype), ("E", experts), ("K", dim)]
        if shared:
            template += [("S", n), ("B", tile)]
        return (reuse if shared else original)(
            inputs=[x, w],
            template=template,
            grid=(32 * experts, (n + tile - 1) // tile, 1),
            threadgroup=(64 if shared else 256, 1, 1),
            output_shapes=[(1, n, experts)],
            output_dtypes=[mx.float32],
        )[0]

    mx.random.seed(325)

    def sample(*shape):
        return mx.random.normal(shape).astype(mx.float16)

    weights = sample(experts, dim)
    # Duplicate experts tie exactly. Alternating input magnitudes expose
    # reassociation of small terms, including across the last partial tile.
    tied = mx.repeat(weights[::2], 2, axis=0)
    scales = mx.array([4096, 1 / 4096, -4096, 1], dtype=mx.float16)
    banks = [sample(experts, dim) for _ in range(48)] if benchmark else []
    mx.eval(weights, tied, *banks)
    count = 0
    for n in range(2, 17):
        x = sample(1, n, dim)
        mixed = (x.reshape(1, n, -1, 4) * scales).reshape(x.shape)
        for case, values, w in (
            ("normal", x, weights),
            ("mixed", mixed, tied),
            ("zero", mx.zeros_like(x), weights),
        ):
            expected, actual = [project(values, w, shared).view(mx.uint32) for shared in (False, True)]
            mismatches = mx.sum(expected != actual).item()
            if mismatches:
                raise AssertionError(f"{n} tokens, {case}: {mismatches} FP32 logits differ")
            count += expected.size

        if benchmark and n in (4, 5, 6, 7, 8, 12, 16):
            # Use a distinct table per layer and alternate launch order.
            samples = [[], []]
            for trial in range(12):
                for shared in (trial % 2, 1 - trial % 2):
                    batch = [project(x, w, shared) for w in banks]
                    start = perf_counter()
                    mx.eval(*batch)
                    samples[shared].append((perf_counter() - start) * 1e6 / len(batch))
            print(n, "router us/layer (original, reuse)", *[round(median(t), 2) for t in samples])
    print(f"Bitwise match for {count} FP32 router logits across widths 2–16")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernels", type=Path, required=True, help="patched Qwen4ExpKernels.swift")
    parser.add_argument("--bench", action="store_true", help="compare 48 separate router projections")
    args = parser.parse_args()
    if not mx.metal.is_available():
        parser.error("Requires MLX with Metal support")
    check(args.kernels, args.bench)
