"""Check the embedded Flash Next router on the selected Metal device."""

import argparse
import math
import random
import struct
from pathlib import Path

import mlx.core as mx


def check_routes(patch, k):
    # Load the exact Metal source from Badger’s Swift LM patch.
    raw = Path(patch).read_text()
    code = "\n".join(l.removeprefix("+") for l in raw.splitlines())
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
    for s in range(2, 9):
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
                r = [
                    [float(random.randint(-32, 32)) for _ in range(512)]
                    for _ in range(s)
                ]
            else:
                r = [[random.uniform(-4, 4) for _ in range(512)] for _ in range(s)]
            x = mx.array(r, dtype=mx.float32)
            ids, scores, order = kernel(
                inputs=[x],
                template=[("S", s), ("K", k)],
                grid=(32 * s, 1, 1),
                threadgroup=(32 * s, 1, 1),
                output_shapes=[(s, k), (s, k), ((k + 1) * s,)],
                output_dtypes=[mx.uint32, mx.float32, mx.uint32],
            )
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
            rows += s
    print(f"Passed {rows} top-{k} router rows in 126 blocks with 2 through 8 positions")


def check_activations(filename, k, baseline=None):
    text = Path(filename).read_text()

    def extract(key):
        return text.split("private let " + key + ' = """')[1].split('    """')[0]

    header = extract("mlxOperationsHeader")
    up = extract("moeExpertsUpSource")
    route = (
        text.split('name: "badger_routes"')[1].split('source: """')[1].split('"""')[0]
    )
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
        original = build("up_reference", extract("moeExpertsUpSource"))
    mx.random.seed(5312)
    # Limit the test bank to 80 experts. The selector still sees 512 logits.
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

    w = [
        *weights(80 * width, 4, 64),
        *weights(80 * width, 4, 64),
        *weights(width, 8, 128),
        *weights(width, 8, 128),
        *weights(1, 8, 64),
    ]
    mx.eval(*w)
    count = 0
    for n in range(2, 9):
        for variant in ["shared", "disjoint", "partial", "random"]:
            logits = []
            for t in range(n):
                row = [-1.0] * 512
                if variant == "disjoint":
                    choices = list(range(t * k, t * k + k))
                elif variant == "shared":
                    choices = list(range(k))
                else:
                    choices = random.sample(
                        range(25 if variant == "partial" else 80), k
                    )
                random.shuffle(choices)
                for rank, j in enumerate(choices):
                    row[j] = 10.0 - rank
                logits.append(row)
            ids, _, order = select(
                inputs=[mx.array(logits, dtype=mx.float32)],
                template=[("S", n), ("K", k)],
                grid=(32 * n, 1, 1),
                threadgroup=(n * 32, 1, 1),
                output_shapes=[(n, k), (n, k), (n * (k + 1),)],
                output_dtypes=[mx.uint32, mx.float32, mx.uint32],
            )
            x = mx.random.uniform(-1, 1, (n * dim,), dtype=mx.float16)

            def run(flag, kernel=kernel, x=x, ids=ids, order=order, n=n):
                return kernel(
                    inputs=[x, ids.flatten(), *w, order],
                    template=[
                        ("T", mx.float16),
                        ("K", k),
                        ("D", dim),
                        ("I", width),
                        ("GS", 64),
                        ("S", n),
                        ("SORT", flag),
                    ],
                    grid=(64 * ((k + 1) * width // 4 + 1), n, 1),
                    threadgroup=(64, 1, 1),
                    output_shapes=[(n * (k + 1) * width,), (n,)],
                    output_dtypes=[mx.float16, mx.float16],
                )

            for orig, new in zip(run(0, original), run(1)):
                assert mx.array_equal(
                    orig.view(mx.uint16), new.view(mx.uint16)
                ).item(), (variant, n)
                count += orig.size
    print("Exact FP16 match for", count, "activations and gates in 28 blocks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kernels",
        type=Path,
        help="also compare gate/up outputs using a patched Qwen4ExpKernels.swift",
    )
    parser.add_argument("--baseline", type=Path, help="compare against an earlier kernel source")
    args = parser.parse_args()
    if args.baseline and not args.kernels:
        parser.error("--baseline requires --kernels")
    if not mx.metal.is_available():
        parser.error("This check requires MLX with Metal support")
    if not __debug__:
        parser.error("Run without Python optimization so all assertions execute")
    for k in (10, 5):
        check_routes(Path(__file__).with_name("flash.patch"), k)
        if args.kernels:
            check_activations(args.kernels, k, args.baseline)
