"""Check that blocked QSA selection returns the same ordered block IDs as MLX.

Pass the patched Qwen4ExpKernels.swift path. With --bench, report GPU evaluation
time scaled to the 12 indexed attention layers. No model weights are required.
"""
import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np


def check(path, trials):
    swift = path.read_text()
    score_body = swift.split('private let qsaScoresSource = """')[1].split('"""')[0]
    merge_body = swift.split('name: "badger_qsa_merge"')[1].split('source: """')[1].split('"""')[0]
    score = mx.fast.metal_kernel(
        name="test_qsa_scores", input_names=["q", "keys", "params"],
        output_names=["scores"], source=score_body,
    )
    merge = mx.fast.metal_kernel(
        name="test_qsa_merge", input_names=["scores", "sorted"],
        output_names=["result"], source=merge_body,
    )
    rng = np.random.default_rng(125)

    def select(q, keys, first, blocked):
        rows = q.shape[1]
        blocks = keys.shape[0]
        groups = (blocks + 2047) // 2048 if blocked else 1
        step = (blocks + groups - 1) // groups
        cols = groups * step
        scores = score(
            inputs=[q, keys, first],
            template=[("T", mx.float16), ("HQ", 4), ("S", rows), ("DK", 128), ("R", 4)],
            grid=(32 * cols, rows, 1), threadgroup=(256, 1, 1),
            output_shapes=[(rows, cols)], output_dtypes=[mx.float32],
        )[0]
        if not blocked:
            # Mirror the row-contiguous input required by the attention kernel.
            top = mx.argpartition(scores, kth=cols-512, axis=-1)[:, -512:]
            return mx.contiguous(top)
        sorted_ids = mx.argsort(scores.reshape((rows * groups, step)), axis=-1)
        return merge(
            inputs=[scores, sorted_ids], template=[("GROUPS", groups)],
            grid=(256, rows, 1), threadgroup=(256, 1, 1),
            output_shapes=[(rows, 512)], output_dtypes=[mx.uint32],
        )[0]

    def sample(rows, n, tail, mode):
        def values(shape):
            if mode == "normal":
                a = rng.normal(size=shape)
            elif mode == "ties":
                a = rng.integers(-1, 2, size=shape)
            else:
                a = np.zeros(shape)
            return mx.array(a.astype(np.float16))

        return values((4, rows, 128)), values((n, 128)), mx.array([n * 4 + tail - rows])

    cases = count = 0
    for n in (2049, 2050, 3187, 4095, 4096, 4097, 5011, 6144, 6145, 8192):
        for rows in (1, 2, 3, 4, 5, 6, 7, 8, 16):
            for mode in ("normal", "ties", "zeros"):
                tail = cases % 4
                args = sample(rows, n, tail, mode)
                old, new = [select(*args, blocked) for blocked in (False, True)]
                mx.eval(old, new)
                np.testing.assert_array_equal(np.asarray(old), np.asarray(new),
                                              err_msg=f"{rows=} {n=} {tail=} {mode=}")
                count += old.size
                cases += 1
    print(f"Matched {count:,} ordered QSA block IDs across {cases} cases.", flush=True)
    if not trials:
        return
    print("rows,blocks,full_sort_ms,blocked_ms", flush=True)
    for rows in (1, 4, 8):
        for n in (2050, 3000, 4097, 5107, 6060, 8017):
            samples = [sample(rows, n, i % 4, "normal") for i in range(36)]
            mx.eval(*(arr for args in samples for arr in args))
            times = {False: [], True: []}
            for j in range(trials + 3):
                for blocked in rng.permutation([False, True]).tolist():
                    batch = [select(*args, blocked) for args in samples]
                    start = perf_counter()
                    mx.eval(*batch)
                    if j >= 3:
                        times[blocked].append((perf_counter() - start) * 12000 / len(samples))
            print(rows, n, *(f"{median(t):.4f}" for t in times.values()), sep=",", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kernels", type=Path)
    cli.add_argument("--bench", action="store_true")
    cli.add_argument("--trials", type=int, default=15)
    args = cli.parse_args()
    if args.trials < 1:
        cli.error("expected positive --trials")
    check(args.kernels, args.trials if args.bench else 0)
