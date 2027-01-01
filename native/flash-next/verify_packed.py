"""Validate packed Flash Next expert projections, then optionally time them on MLX Metal."""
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
    programs = [
        kernel("packed_test_" + name, "x order " + weights, "result gates",
               prefix + extract("badgerColumnSource"))
        for name, prefix in (("base", ""), ("exact", "#define PACKED_EXACT 1\n"),
                             ("fast", "#define PACKED_FAST 1\n"))
    ]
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

    def pack(planes, n):
        return [mx.contiguous(a.reshape(bank, n//64, 64, -1).transpose(0, 1, 3, 2)).flatten()
                for a in planes]

    pgu, pdw = pack(gu, i), pack(dw, d)
    mx.eval(*gu, *dw, *pgu, *pdw, *shared, *scalar, *sd)
    gather = kernel("packed_gather_test", "x ids w sc bias", "y", body("badger_packed_gather"))
    prefill_values = 0
    for n, c, src_planes, packed in ((i, d, gu[:3], pgu[:3]), (d, i, dw, pdw)):
        w, sc, b = [a.reshape(bank, n, -1) for a in src_planes]
        for count, repeats in ((10, 10), (10, 1), (160, 1)):
            x = rand(count*c//repeats).reshape(-1, 1, c)
            ids = mx.sort(mx.random.randint(0, bank, (count,), dtype=mx.uint32))
            ref = mx.gather_qmm(x, w, sc, b, rhs_indices=ids, transpose=True,
                                group_size=64, bits=4, sorted_indices=count > 10)
            result = gather(inputs=[x, ids, *packed], template=[("C", c), ("N", n), ("R", repeats)],
                            grid=(n*8, count, 1), threadgroup=(64, 1, 1),
                            output_shapes=[ref.shape], output_dtypes=[half])[0]
            diff = mx.sum(ref.view(mx.uint16) != result.view(mx.uint16)).item()
            if diff:
                raise AssertionError(("prefill", c, n, count, repeats, diff))
            prefill_values += result.size
    print("Packed prefill matched", prefill_values, "MLX gather values bit for bit")
    checked, max_rms, max_abs = 0, 0., 0.
    for s in range(1, 17):
        # At every width all tokens share at least one route. Exercise odd
        # unpaired tails, disjoint projections and token slots above eight.
        pool = k if s in (2, 16) else bank
        values = mx.random.uniform(-10, 10, (s, pool))
        values[:, 0] = 11
        values = mx.pad(values, ((0, 0), (0, 512-pool)), constant_values=-100)

        def select(mode, logits=values):
            return route(inputs=[logits], template=[("S", s), ("K", k), ("PAIR", 1), ("MOE", mode)],
                         grid=(32*s, 1, 1), threadgroup=(32*s, 1, 1),
                         output_shapes=[(s*k,), (s*k,), ((s*k+1)*3 if mode else s*(k+1),)],
                         output_dtypes=[mx.uint32, mx.float32, mx.uint32])

        ids, scores, base_order = select(3)
        _, _, fast_order = select(4)
        live = 1 + len(set(ids.tolist()))
        for tiles, order in ((80, base_order), (20, fast_order)):
            if order[:3].tolist() != [tiles, live + (3 if tiles == 20 else 0), 1]:
                raise AssertionError((s, order[:3].tolist()))
        # Atomic appends can permute whole records between launches.
        def records(order):
            return sorted(order[3:3*live].reshape(-1, 3).tolist())

        if records(base_order) != records(fast_order):
            raise AssertionError("Different route records")
        x, hyper, inject = rand(s*d), rand(s*g*d), rand(s*g)
        common = [("D", d), ("I", i), ("K", k), ("GS", 64)]
        output = dict(output_shapes=[hyper.shape], output_dtypes=[half])

        def project(input_array, first, mode, override=None):
            threads = 128 if first else 256
            up, down = (pgu, pdw) if mode else (gu, dw)
            params = up + shared if first else down + down + sd + sd
            order, tiles = (fast_order, 20) if mode == 2 else (base_order, 80)
            if override is not None:
                order = override
            return programs[mode](
                inputs=[input_array, order, *params, *scalar],
                template=common+[("S", s), ("UP", int(first))],
                grid=(tiles*threads, (s*k+1 if override is not None else live) + (3 if mode == 2 else 0), 1),
                threadgroup=(threads, 1, 1),
                output_shapes=[(s*(k+1)*(i if first else d),), (s,)],
                output_dtypes=[half, half])

        def candidate(mode):
            a, b = project(x, True, mode)
            rows = project(a, False, mode)[0]
            y = combine(inputs=[rows, b, scores, hyper, inject],
                        template=[("D", d), ("K", k), ("T", half), ("G", g)],
                        grid=(d, s, 1), threadgroup=(128, 1, 1), **output)[0]
            return a, b, rows, y

        for name, ref, exact, fast in zip(("up", "gates", "down", "residual"),
                                          candidate(0), candidate(1), candidate(2)):
            diff = mx.sum(ref.view(mx.uint16) != exact.view(mx.uint16)).item()
            if diff:
                raise AssertionError((s, name, "packed-exact mismatches", diff))
            checked += exact.size
            ref = ref.astype(mx.float32)
            delta = fast.astype(mx.float32) - ref
            rms = mx.sqrt(mx.mean(delta*delta) / mx.mean(ref*ref)).item()
            abs_diff = mx.max(mx.abs(delta)).item()
            if not rms < .002:
                raise AssertionError((s, name, rms, abs_diff))
            max_rms, max_abs = max(max_rms, rms), max(max_abs, abs_diff)
        # Keep the first token unchanged and vary only the routes of
        # unrelated tokens. A singleton and a pair must round identically.
        def first_token(logits):
            order = select(4, logits)[2]
            a = project(x, True, 2, order)[0]
            rows = project(a, False, 2, order)[0]
            return a[:(k+1)*i], rows[:(k+1)*d]

        disjoint = mx.full((s, 512), -100.)
        disjoint[:, k:2*k] = values[:, :k]
        disjoint[0] = mx.pad(values[0, :k], (0, 512-k), constant_values=-100)
        shared_first = mx.broadcast_to(disjoint[:1], disjoint.shape)
        for j, (a, b) in enumerate(zip(first_token(disjoint), first_token(shared_first))):
            diff = mx.sum(a.view(mx.uint16) != b.view(mx.uint16)).item()
            if diff:
                raise AssertionError((s, j, "sibling-dependent FP16 mismatches", diff))
        if bench and s in (3, 4, 5, 8, 16):
            samples = [[], []]
            for trial in range(12):
                for j in (trial % 2, 1-trial % 2):
                    batch = [candidate(j*2)[-1] for _ in range(6)]
                    start = perf_counter()
                    mx.eval(*batch)
                    samples[j].append((perf_counter()-start)*1e6/len(batch))
            print(s, "rows, median us (baseline, packed)", *[round(median(v), 2) for v in samples])
    print("Packed-exact matched", checked, "FP16 values bit for bit")
    print("Packed fast maximum relative RMS error", max_rms, "maximum absolute error", max_abs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernels", type=Path, required=True)
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    check(args.kernels, args.bench)
