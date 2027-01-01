"""Compare every recurrent output and rollback checkpoint against an earlier Swift kernel."""

import argparse
import statistics
import time
from pathlib import Path

import mlx.core as mx


def kernel(path, name):
    text = path.read_text()

    def extract(key):
        return text.split("private let " + key + ' = """')[1].split('    """')[0]

    tree = "TREE" in extract("gatedDeltaNetSource")
    return mx.fast.metal_kernel(
        name=name,
        input_names="qkv z b a conv_state conv_w a_log dt_bias state_in norm_w scales params".split() + (["tree"] if tree else []),
        output_names="y new_conv_state state_out checkpoint_conv_state checkpoint_state".split(),
        source=extract("gatedDeltaNetSource"),
        header=extract("mlxOperationsHeader"),
    )


def check(before, after):
    print("rows packed original_us staged_us (compact for 2+ rows, excludes replay)")
    mx.random.seed(128)
    ks, dk, dv, hk, hv = 4, 128, 128, 16, 48
    c = 2 * hk * dk + hv * dv
    kernels = [kernel(before, "delta_original"), kernel(after, "delta_staged")]
    tree_args = ["TREE" in path.read_text() for path in (before, after)]
    replay = mx.fast.metal_kernel(
        name="delta_replay",
        input_names=["base", "updates"],
        output_names=["out"],
        source=after.read_text()
        .split('name: "badger_delta_replay"')[1]
        .split('source: """')[1]
        .split('"""')[0],
    )
    for s in range(1, 9):
        for pack in (0, 1):

            def r(*shape):
                return mx.random.uniform(-0.5, 0.5, shape, dtype=mx.float16)

            qkv = r(s, c + pack * hv * (dv + 2))
            inputs = [
                qkv,
                r(s, hv * dv),
                r(s, hv),
                r(s, hv),
                r(ks - 1, c),
                r(c, ks),
                r(hv),
                r(hv),
                r(hv, dv, dk).astype(mx.float32),
                r(dv),
                mx.array([1 / dk, dk**-0.5]),
                mx.array([1e-6 / dk, 1e-6]),
            ]
            mx.eval(*inputs)

            def run(index, compact=False):
                return kernels[index](
                    inputs=inputs + ([mx.array([0])] if tree_args[index] else []),
                    template=[
                        ("T", mx.float16),
                        ("HK", hk),
                        ("HV", hv),
                        ("DK", dk),
                        ("DV", dv),
                        ("KS", ks),
                        ("S", s),
                        ("SPLIT", int(s > 1)),
                        ("PACK", pack),
                        ("COMPACT", int(compact)),
                    ] + ([("TREE", 0), ("Q", mx.float32)] if tree_args[index] else []),
                    grid=(1024 * hv, 1, 1),
                    threadgroup=(1024, 1, 1),
                    output_shapes=[
                        (s, hv * dv),
                        (ks - 1, c),
                        (hv, dv, dk),
                        (max(s - 1, 1), ks - 1, c),
                        (s - 1, hv, dk + dv + 1) if compact else (max(s - 1, 1), hv, dv, dk),
                    ],
                    output_dtypes=[mx.float16, mx.float16, mx.float32, mx.float16, mx.float32],
                )

            a = run(0)
            full = run(1)
            for j in range(5 if s > 1 else 3):
                if not mx.array_equal(a[j].view(mx.uint16), full[j].view(mx.uint16)).item():
                    raise AssertionError(("full", s, pack, j))
            compact = s >= 2
            b = run(1, compact)
            if compact:
                for kept in range(1, s):
                    restored = replay(
                        inputs=[inputs[8], b[4]],
                        template=[("HV", hv), ("DV", dv), ("DK", dk), ("KEEP", kept)],
                        grid=(hv * dv * dk // 4, 1, 1),
                        threadgroup=(256, 1, 1),
                        output_shapes=[(hv, dv, dk)],
                        output_dtypes=[mx.float32],
                    )[0]
                    if not mx.array_equal(
                        a[4][kept - 1].view(mx.uint32), restored.view(mx.uint32)
                    ).item():
                        raise AssertionError(
                            (s, pack, kept, mx.max(mx.abs(a[4][kept - 1] - restored)).item())
                        )
            for j in range(4 if compact else 5 if s > 1 else 3):
                if not mx.array_equal(a[j].view(mx.uint16), b[j].view(mx.uint16)).item():
                    raise AssertionError((s, pack, j, mx.max(mx.abs(a[j] - b[j])).item()))
            times = [[], []]
            for trial in range(10):
                for i in [trial % 2, 1 - trial % 2]:
                    start = time.perf_counter()
                    mx.eval(*[run(i, i == 1 and compact)[0] for _ in range(6)])
                    times[i].append((time.perf_counter() - start) * 1e6 / 6)
            print(s, pack, *(round(statistics.median(x), 2) for x in times), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    check(args.before, args.after)
