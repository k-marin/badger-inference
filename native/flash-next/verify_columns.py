"""Check compact expert tiles against the paired Q4 kernels on MLX Metal."""
import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx


def check(kernels, bench):
    src = kernels.read_text()

    def extract(key):
        return src.split('private let ' + key + ' = """')[1].split('"""')[0]

    def body(name):
        return src.split('name: "' + name + '"')[1].split('source: """')[1].split('"""')[0]

    def kernel(name, inputs, outputs, source):
        return mx.fast.metal_kernel(name=name, input_names=inputs.split(),
                                    output_names=outputs.split(), source=source,
                                    header=extract('mlxOperationsHeader'))

    route = kernel("route_columns", "values", "ids scores order", body("badger_routes"))
    weights = "gw gs gb uw us ub shw shs shb suw sus sub sgw sgs sgb"
    up = kernel("up_paired", "x idx " + weights + " order", "act shared_gate",
                extract("moeExpertsUpSource"))
    down = kernel("down_paired", "act shared_gate idx logits dw ds db sdw sds sdb hyper inject",
                  "out", extract("moeExpertsDownSource"))
    column = kernel("column_projection", "x order " + weights, "result gates",
                    extract("badgerColumnSource"))
    combine = kernel("column_combine", "rows shared_gate logits hyper inject", "out",
                     body("badger_m5_combine"))

    mx.random.seed(117)
    d, i, k, g = 2560, 640, 10, 4
    bank = 48
    half = mx.float16

    def rand(n):
        return mx.random.uniform(-1, 1, (n,), dtype=half)

    def make(n, bits, group):
        codes = mx.random.randint(0, 256, (n * bits // 8,), dtype=mx.uint8).view(mx.uint32)
        return [codes, rand(n // group)*(.02 if bits == 4 else .001), rand(n // group)*.01]

    gu = make(bank*d*i, 4, 64) + make(bank*d*i, 4, 64)
    shared = make(d*i, 8, 128) + make(d*i, 8, 128)
    scalar = make(d, 8, 64)
    dw, sd = make(bank*d*i, 4, 64), make(d*i, 8, 128)
    checked = 0
    for s in range(2, 17):
        # At every width all tokens share at least one route. Exercise odd
        # unpaired tails, disjoint projections and token slots above eight.
        pool = k if s in (2, 16) else bank
        values = mx.random.uniform(-10, 10, (s, pool))
        values[:, 0] = 11
        values = mx.pad(values, ((0, 0), (0, 512-pool)), constant_values=-100)

        def select(mode):
            return route(inputs=[values], template=[("S", s), ("K", k), ("PAIR", 1), ("MOE", mode)],
                         grid=(32*s, 1, 1), threadgroup=(32*s, 1, 1),
                         output_shapes=[(s*k,), (s*k,), ((s*k+1)*3 if mode else s*(k+1),)],
                         output_dtypes=[mx.uint32, mx.float32, mx.uint32])

        ids, scores, paired = select(0)
        _, _, order = select(3)
        tiles, live, z = order[:3].tolist()
        if (tiles, live, z) != (80, 1 + len(set(ids.tolist())), 1):
            raise AssertionError((s, tiles, live, z))
        x, hyper, inject = rand(s*d), rand(s*g*d), rand(s*g)
        common = [("D", d), ("I", i), ("K", k), ("GS", 64)]
        direct = common + [("T", half), ("G", g)]
        output = dict(output_shapes=[hyper.shape], output_dtypes=[half])

        def reference():
            a, b = up(inputs=[x, ids, *gu, *shared, *scalar, paired],
                      template=direct+[("S", s), ("PAIR", 1), ("SORT", 1)],
                      grid=(64*((k+1)*i//4+1), s, 1), threadgroup=(64, 1, 1),
                      output_shapes=[(s*(k+1)*i,), (s,)], output_dtypes=[half, half])
            threads = 32*(k+1)
            y = down(inputs=[a, b, ids, scores, *dw, *sd, hyper, inject],
                     template=direct+[("F", 8)], grid=(threads*(d//8), s, 1),
                     threadgroup=(threads, 1, 1), **output)[0]
            return a, b, y

        def project(input_array, first):
            threads = 128 if first else 256
            params = gu + shared if first else dw + dw + sd + sd
            return column(inputs=[input_array, order, *params, *scalar],
                          template=common+[("S", s), ("UP", int(first))],
                          grid=(tiles*threads, live, 1), threadgroup=(threads, 1, 1),
                          output_shapes=[(s*(k+1)*(i if first else d),), (s,)],
                          output_dtypes=[half, half])

        def candidate():
            a, b = project(x, True)
            rows = project(a, False)[0]
            y = combine(inputs=[rows, b, scores, hyper, inject],
                        template=[("D", d), ("K", k), ("T", half), ("G", g)],
                        grid=(d, s, 1), threadgroup=(128, 1, 1), **output)[0]
            return a, b, y

        for j, (ref, val) in enumerate(zip(reference(), candidate())):
            diff = mx.sum(ref.view(mx.uint16) != val.view(mx.uint16)).item()
            if diff:
                raise AssertionError((s, j, diff))
            checked += val.size
        if bench and s in (3, 4, 5, 8, 16):
            samples = [[], []]
            for trial in range(12):
                for j in (trial % 2, 1-trial % 2):
                    batch = [(reference, candidate)[j]()[2] for _ in range(6)]
                    start = perf_counter()
                    mx.eval(*batch)
                    samples[j].append((perf_counter()-start)*1e6/len(batch))
            print(s, "rows, median us (paired, columns)", *[round(median(v), 2) for v in samples])
    print("Exact FP16 agreement for", checked, "activation, gate and residual values")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernels", type=Path, required=True)
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    check(args.kernels, args.bench)
