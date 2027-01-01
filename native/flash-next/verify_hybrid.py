"""Validate and calibrate Flash Next hybrid expert tiles against ordinary Q4 columns."""
import argparse
import csv
from collections import Counter
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

import mlx.core as mx


def check(kernels, trials, output=None, vector=False, compare=False):
    source = kernels.read_text()

    def extract(key):
        return source.split('private let ' + key + ' = """')[1].split('"""')[0]

    def body(name):
        return source.split('name: "' + name + '"')[1].split('source: """')[1].split('"""')[0]

    def kernel(name, inputs, outputs, program):
        return mx.fast.metal_kernel(name=name, input_names=inputs.split(),
                                    output_names=outputs.split(), source=program,
                                    header=extract("mlxOperationsHeader"))

    route = kernel("hybrid_route", "values", "ids scores order", body("badger_routes"))
    combine = kernel("hybrid_combine", "rows shared_gate logits hyper inject", "out",
                     body("badger_m5_combine"))
    names = "x order gw gs gb uw us ub shw shs shb suw sus sub sgw sgs sgb"
    policies = [(1, False), (1, True)] if compare else [(j, vector and j != 0) for j in range(4)]
    columns = []
    for mode, aligned in policies:
        program = ("#define VECTOR_Q4 1\n" if aligned else "")
        if mode:
            program += f"#define HYBRID {mode}\n"
        columns.append(kernel(f"hybrid_columns_{len(columns)}", names, "result gates",
                              program + extract("badgerColumnSource")))
    d, i, k, g, bank = 2560, 640, 10, 4, 48
    rng = Random(117)
    mx.random.seed(117)

    def rand(n):
        return mx.random.uniform(-1, 1, (n,), dtype=mx.float16)

    def make(n, bits, size):
        codes = mx.random.randint(0, 256, (n * bits // 8,), dtype=mx.uint8).view(mx.uint32)
        return [codes, rand(n // size) * (.02 if bits == 4 else .001), rand(n // size) * .01]

    up = make(bank*d*i, 4, 64) + make(bank*d*i, 4, 64) + make(d*i, 8, 128) + make(d*i, 8, 128)
    dw, shared, scalar = make(bank*d*i, 4, 64), make(d*i, 8, 128), make(d, 8, 64)
    down = dw + dw + shared + shared
    mx.eval(*up, *dw, *shared, *scalar)
    checked = 0
    cost = [0.0] * len(columns)
    results = []
    for s in range(2, 17):
        x, hyper, inject = rand(s*d), rand(s*g*d), rand(s*g)
        mx.eval(x, hyper, inject)
        params = [("D", d), ("I", i), ("K", k), ("S", s), ("GS", 64)]
        for pool in (bank, k):
            # All tokens share one route in the mixed workload. In the dense
            # workload the other nine routes also hit the same experts.
            values = mx.random.uniform(-10, 10, (s, pool))
            values[:, 0] = 11
            values = mx.pad(values, ((0, 0), (0, 512-pool)), constant_values=-100)
            caps = [(2 if s < 6 else 3) if mode == 1 else mode for mode, _ in policies]
            live = []

            def select(index):
                mode = caps[index] + 3
                return route(inputs=[values], template=[("S", s), ("K", k), ("PAIR", 1), ("MOE", mode)],
                             grid=(32*s, 1, 1), threadgroup=(32*s, 1, 1),
                             output_shapes=[(s*k,), (s*k,), ((s*k+1)*3,)],
                             output_dtypes=[mx.uint32, mx.float32, mx.uint32])

            for index, cap in enumerate(caps):
                ids, scores, order = select(index)
                hist = Counter(ids.tolist())
                if cap:
                    groups = (s+1)//2 + sum((v+cap-1)//cap for v in hist.values())
                else:
                    groups = 1 + len(hist)
                if order[:3].tolist() != [80, groups, 1]:
                    raise AssertionError((s, index, hist, order[:3].tolist()))
                live.append(groups)

            def evaluate(index):
                # Include the routing dispatch. The worker reads this same
                # grid size indirectly on the device.
                _, scores, order = select(index)

                def project(data, first):
                    threads = 128 if first else 256
                    weights = up if first else down
                    return columns[index](
                        inputs=[data, order, *weights, *scalar],
                        template=params+[("UP", int(first))],
                        grid=(80*threads, live[index], 1), threadgroup=(threads, 1, 1),
                        output_shapes=[(s*(k+1)*(i if first else d),), (s,)],
                        output_dtypes=[mx.float16, mx.float16])

                a, b = project(x, True)
                rows = project(a, False)[0]
                y = combine(inputs=[rows, b, scores, hyper, inject],
                            template=[("D", d), ("K", k), ("T", mx.float16), ("G", g)],
                            grid=(d, s, 1), threadgroup=(128, 1, 1),
                            output_shapes=[hyper.shape], output_dtypes=[mx.float16])[0]
                return a, b, rows, y

            reference = evaluate(0)
            mx.eval(*reference)
            for j in range(1, len(columns)):
                result = evaluate(j)
                mx.eval(*result)
                for idx, (a, b) in enumerate(zip(reference, result)):
                    if not mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item():
                        raise AssertionError((s, pool, j, idx))
                    checked += a.size
            if trials and s in (2, 3, 4, 5, 6, 7, 8, 12, 16):
                samples = [[] for _ in columns]
                order = list(range(len(columns)))
                for trial in range(trials+3):
                    rng.shuffle(order)
                    for j in order:
                        batch = [evaluate(j)[-1] for _ in range(10)]
                        start = perf_counter()
                        mx.eval(*batch)
                        if trial >= 3:
                            samples[j].append(1e6*(perf_counter()-start)/len(batch))
                medians = list(map(median, samples))
                for j, us in enumerate(medians):
                    cost[j] += us
                row = (s, "mixed" if pool == bank else "dense", trials, 10, *(round(t, 2) for t in medians))
                results.append(row if compare else (*row, medians.index(min(medians))))
                print(s, "rows", "mixed" if pool == bank else "dense",
                      "median us (hybrid, vector)" if compare else "median us (off, auto, pairs, triples)",
                      *[round(t, 2) for t in medians],
                      "fastest", medians.index(min(medians)), flush=True)
    if output:
        with output.open("w", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            fields = ("hybrid_us", "vector_us") if compare else (
                "baseline_us", "auto_us", "pair_us", "triple_us", "fastest_policy")
            writer.writerow(("rows", "workload", "trials", "projections_per_trial", *fields))
            writer.writerows(results)
    print("Exact FP16 agreement for", checked, "activation, gate, down and residual values")
    if trials and not compare:
        print("Lowest summed median across sampled workloads: BADGER_HYBRID_MOE=" + str(cost.index(min(cost))))
        print("Confirm with full requests before selecting a policy.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernels", type=Path, required=True)
    parser.add_argument("--bench", action="store_true")
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--vector", action="store_true", help="Exercise vectorized Q4 loads in all hybrid policies")
    policy.add_argument("--compare-vector", action="store_true", help="Hold automatic grouping fixed and compare loads")
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--csv", type=Path, help="Save per-width timing medians from --bench")
    args = parser.parse_args()
    if args.csv and not args.bench:
        parser.error("--csv requires --bench")
    if args.trials < 1:
        parser.error("--trials must be positive")
    check(args.kernels, args.trials if args.bench else 0, args.csv, args.vector, args.compare_vector)
