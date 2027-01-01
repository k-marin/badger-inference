"""Check the embedded Flash Next router on the selected Metal device."""

import argparse
import math
import random
import statistics
import struct
import time
from pathlib import Path

import mlx.core as mx


def check_routes(patch, k):
    # Load the exact Metal source from Badger’s Swift LM patch.
    raw = Path(patch).read_text()
    code = "\n".join(line.removeprefix("+") for line in raw.splitlines())
    src = code.split('name: "badger_routes"')[1].split('source: """')[1].split('"""')[0]
    kernel = mx.fast.metal_kernel(
        name="badger_routes_check",
        input_names=["values"],
        output_names=["ids", "scores", "order"],
        source=src,
    )
    random.seed(714)
    special = [float("inf"), 0.0, -0.0, float("-inf"), float("nan"), 1.0, -1.0]

    def bits(x):
        return struct.unpack("I", struct.pack("f", x))[0]

    # Stable CPU order includes signed zero, infinity, NaN and tied scores.
    def key(x):
        if math.isnan(x):
            return 0xFFFFFFFF
        b = bits(x) if x != 0 else 0
        return b ^ (0xFFFFFFFF if b >> 31 else 0x80000000)

    rows = 0
    for s in range(2, 17):
        for case in range(18):
            if case == 0:
                r = [[0.0] * 512] * s
            elif case == 1:
                r = [[float("-inf")] * 512] * s
            elif case == 2:
                r = [[float("nan")] * 512] * s
            elif case < 8:
                r = [[random.choice(special) for _ in range(512)] for _ in range(s)]
            elif case < 13:
                r = [[float(random.randint(-32, 32)) for _ in range(512)] for _ in range(s)]
            else:
                r = [[random.uniform(-4, 4) for _ in range(512)] for _ in range(s)]
            x = mx.array(r, dtype=mx.float32)

            def dispatch(pair):
                return kernel(
                    inputs=[x],
                    template=[("S", s), ("K", k), ("PAIR", pair), ("MOE", 0)],
                    grid=(32 * s, 1, 1),
                    threadgroup=(32 * s, 1, 1),
                    output_shapes=[(s, k), (s, k), ((k + 1) * s,)],
                    output_dtypes=[mx.uint32, mx.float32, mx.uint32],
                )

            ids, scores, order = dispatch(0)
            expect = []
            winners = ids.tolist()
            for row, (values, selected) in enumerate(zip(x.tolist(), scores.tolist())):
                top = sorted(range(512), key=lambda e: (-key(values[e]), e))[:k]
                assert winners[row] == top, (s, case, row, top, winners[row])
                assert [bits(x) for x in selected] == [bits(values[j]) for j in top]
                expect.extend((e, (k + 1) * row + i) for i, e in enumerate(top))
            assert order.tolist() == [j for _, j in sorted(expect)] + [
                t * (k + 1) + k for t in range(s)
            ]
            expected = order.tolist()
            routes = sorted(expect)
            j = 0
            while j + 1 < len(routes):
                if routes[j][0] == routes[j + 1][0]:
                    expected[j] |= (routes[j + 1][1] + 1) << 16
                    expected[j + 1] = 0xFFFFFFFF
                    j += 2
                else:
                    j += 1
            for mode in (1, 2):
                paired_ids, paired_scores, paired_order = dispatch(mode)
                assert mx.array_equal(ids, paired_ids).item()
                assert mx.array_equal(scores.view(mx.uint32), paired_scores.view(mx.uint32)).item()
                assert paired_order.tolist() == expected, (s, case, k)
            rows += s
    print(f"Passed {rows} top-{k} router rows in 270 blocks with 2 through 16 positions")


def check_activations(filename, k, baseline=None, bench=False):
    text = Path(filename).read_text()

    def extract(key):
        return text.split("private let " + key + ' = """')[1].split('    """')[0]

    header = extract("mlxOperationsHeader")
    up = extract("moeExpertsUpSource")
    route = text.split('name: "badger_routes"')[1].split('source: """')[1].split('"""')[0]
    select = mx.fast.metal_kernel(
        name="route_test",
        input_names=["values"],
        output_names=["ids", "scores", "order"],
        source=route,
    )

    def build(name, up):
        return mx.fast.metal_kernel(
            name=name,
            input_names=[
                "x",
                "idx",
                "gw",
                "gs",
                "gb",
                "uw",
                "us",
                "ub",
                "shw",
                "shs",
                "shb",
                "suw",
                "sus",
                "sub",
                "sgw",
                "sgs",
                "sgb",
                "order",
            ],
            output_names=["act", "shared_gate"],
            source=up,
            header=header,
        )

    kernel = build("up_test", up)
    original = kernel
    if baseline:
        text = Path(baseline).read_text()
        reference = extract("moeExpertsUpSource")
        original = build("up_reference", reference)
    mx.random.seed(5312)
    # Limit the test bank to 160 experts. The selector still sees 512 logits.
    random.seed(532)
    dim = 2560
    width = 640

    def weights(rows, bits, gs):
        n = rows * dim
        return [
            mx.random.randint(0, 2**31 - 1, (n * bits // 32,), dtype=mx.uint32),
            mx.random.uniform(0.0001, 0.004, (n // gs,), dtype=mx.float16),
            mx.random.uniform(-0.025, 0.012, (n // gs,), dtype=mx.float16),
        ]

    def up_bank():
        return [
            *weights(160 * width, 4, 64),
            *weights(160 * width, 4, 64),
            *weights(width, 8, 128),
            *weights(width, 8, 128),
            *weights(1, 8, 64),
        ]

    def down_bank():
        return [*weights(160 * width, 4, 64), *weights(width, 8, 128)]

    w = up_bank()
    mx.eval(*w)
    if bench:
        from verify_down import kernel as down_kernel

        down = [down_kernel(path, f"combined_{i}") for i, path in enumerate((baseline or filename, filename))]
        banks = [(w, down_bank())] + [(up_bank(), down_bank()) for _ in range(7)]
        mx.eval(*[a for pair in banks for arrays in pair for a in arrays])
    count = 0
    for n in range(1, 17):
        for variant in ["shared", "disjoint", "partial", "random"]:
            logits = []
            for t in range(n):
                row = [-1.0] * 512
                if variant == "disjoint":
                    choices = list(range(t * k, t * k + k))
                elif variant == "shared":
                    choices = list(range(k))
                else:
                    choices = random.sample(range(25 if variant == "partial" else 80), k)
                random.shuffle(choices)
                for rank, j in enumerate(choices):
                    row[j] = 10.0 - rank + random.uniform(-0.4, 0.4)
                logits.append(row)
            ids, scores, order = select(
                inputs=[mx.array(logits, dtype=mx.float32)],
                template=[("S", n), ("K", k), ("PAIR", 2), ("MOE", 0)],
                grid=(32 * n, 1, 1),
                threadgroup=(n * 32, 1, 1),
                output_shapes=[(n, k), (n, k), (n * (k + 1),)],
                output_dtypes=[mx.uint32, mx.float32, mx.uint32],
            )
            x = mx.random.uniform(-1, 1, (n * dim,), dtype=mx.float16)

            inject = mx.random.uniform(-1, 1, (n * 4,), dtype=mx.float16)

            def run(flag, kernel=kernel, weights=w):
                return kernel(
                    inputs=[x, ids.flatten(), *weights, order],
                    template=[
                        ("T", mx.float16),
                        ("K", k),
                        ("D", dim),
                        ("I", width),
                        ("GS", 64),
                        ("G", 4),
                        ("S", n),
                        ("SORT", int(flag != 0)),
                        ("PAIR", flag),
                    ],
                    grid=(64 * ((k + 1) * width // 4 + 1), n, 1),
                    threadgroup=(64, 1, 1),
                    output_shapes=[(n * (k + 1) * width,), (n,)],
                    output_dtypes=[mx.float16, mx.float16],
                )

            expected = run(0, original)
            for mode in (1, 2, 3, 4):
                for orig, new in zip(expected, run(mode)):
                    assert mx.array_equal(orig.view(mx.uint16), new.view(mx.uint16)).item(), (
                        variant,
                        n,
                        mode,
                    )
                    count += orig.size

            if not bench or n not in (4, 8, 12, 16) or k != 10:
                continue
            hyper = mx.random.uniform(-1, 1, (n * dim * 4,), dtype=mx.float16)

            def combined(i, pair):
                up_weights, down_weights = pair
                outputs = run(3 if i else 1, (original, kernel)[i], up_weights)
                inputs = [*outputs, ids.flatten(), scores.flatten(), *down_weights, hyper, inject]
                threads = 32 * (k + 1)
                return down[i](
                    inputs=inputs,
                    template=[
                        ("T", mx.float16),
                        ("K", k),
                        ("D", dim),
                        ("I", width),
                        ("GS", 64),
                        ("G", 4),
                    ],
                    grid=(threads * (dim // 8), n, 1),
                    threadgroup=(threads, 1, 1),
                    output_shapes=[hyper.shape],
                    output_dtypes=[mx.float16],
                )[0]

            left, right = [combined(i, banks[0]).view(mx.uint16) for i in (0, 1)]
            assert mx.array_equal(left, right).item(), (variant, n, "combined")
            samples = [[], []]
            for trial in range(10):
                for i in (trial % 2, 1 - trial % 2):
                    batch = [combined(i, pair) for pair in banks]
                    start = time.perf_counter()
                    mx.eval(*batch)
                    samples[i].append((time.perf_counter() - start) * 1e6 / len(batch))
            print(
                n, variant, "combined us (old, new)", *[round(statistics.median(t), 2) for t in samples]
            )
    print("Exact FP16 match for", count, "activations and gates across paired and four-way modes in 64 blocks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kernels",
        type=Path,
        help="also compare gate/up outputs using a patched Qwen4ExpKernels.swift",
    )
    parser.add_argument("--baseline", type=Path, help="compare against an earlier kernel source")
    parser.add_argument(
        "--bench", action="store_true", help="time paired Q4 projections with and without four-token Q8 reuse"
    )
    args = parser.parse_args()
    if args.bench and not args.kernels:
        parser.error("--bench requires --kernels")
    if args.baseline and not args.kernels:
        parser.error("--baseline requires --kernels")
    if not mx.metal.is_available():
        parser.error("This check requires MLX with Metal support")
    if not __debug__:
        parser.error("Run without Python optimization so all assertions execute")
    for k in (10, 5):
        check_routes(Path(__file__).with_name("flash.patch"), k)
        if args.kernels:
            check_activations(args.kernels, k, args.baseline, args.bench and k == 10)
