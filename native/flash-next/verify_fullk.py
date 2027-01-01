"""Check M5 tensor or streamed Q4 expert tables, prefill and routed decoding against ordinary columns."""
import argparse
import csv
from collections import Counter
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np


def check(kernels, trials, output=None, stream=False):
    source = kernels.read_text()

    def extract(key):
        return source.split('private let ' + key + ' = """')[1].split('"""')[0]

    def body(name):
        return source.split('name: "' + name + '"')[1].split('source: """')[1].split('"""')[0]

    def kernel(name, inputs, outputs, program=None, mpp=False):
        header = extract("mlxOperationsHeader")
        if name in ("badger_stream_unpack", "badger_stream_gather"):
            header += "\n" + extract("badgerStreamHeader")
        if mpp:
            header = "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n" + header
        return mx.fast.metal_kernel(name=name, input_names=inputs.split(), output_names=outputs.split(),
                                    source=program or body(name), header=header)

    layout = "stream" if stream else "fullk"
    pack = kernel(f"badger_{layout}_pack", "gw gs gb uw us ub", "packed")
    unpack = kernel(f"badger_{layout}_unpack", "packed", "w sc bias")
    gather = kernel(f"badger_{layout}_gather", "x ids w", "y")
    ordinary = kernel("badger_packed_gather", "x ids w sc bias", "y")
    route = kernel("badger_routes", "values", "ids scores order")
    combine_names = "rows shared_gate logits hyper inject"
    combine = kernel("badger_m5_combine", combine_names, "out")
    vector_combine = kernel("stream_combine", combine_names, "out",
                            "#define STREAM_Q4 1\n" + body("badger_m5_combine")) if stream else None
    names = "x order gw gs gb uw us ub shw shs shb suw sus sub sgw sgs sgb"
    reference = "#define HYBRID 1\n" + extract("badgerColumnSource")
    if stream:
        reference = "#define VECTOR_Q4 1\n" + reference
    candidate = "#define STREAM_Q4 1\n" + reference if stream else extract("badgerFullKSource")
    columns = [kernel("reference_columns", names, "result gates", reference),
               kernel(f"test_{layout}", names, "result gates", candidate, mpp=not stream)]

    d, i, k, g = 2560, 640, 10, 4
    workloads = [("mixed", 48), ("dense", k)]
    if stream:
        workloads.append(("disjoint", 16*k))
    bank = 512 if stream and trials else max(pool for _, pool in workloads)
    rng = Random(117)
    mx.random.seed(117)

    def rand(n):
        return mx.random.uniform(-1, 1, (n,), dtype=mx.float16)

    def make(n, bits, size):
        codes = mx.random.randint(0, 256, (n * bits // 8,), dtype=mx.uint8).view(mx.uint32)
        return [codes, rand(n // size) * (.02 if bits == 4 else .001), rand(n // size) * .01]

    def prepare(weights, first):
        c, n = (d, i) if first else (i, d)
        # Both formats store nine uints per thread. A full-K tensor
        # fragment combines 32 of these records.
        threads = (bank*n // (2 if first else 4)) * (c//16)
        table = pack(inputs=weights[:6], template=[("C", c), ("UP", int(first))],
                     grid=(threads, 1, 1), threadgroup=(128, 1, 1),
                     output_shapes=[(threads*9,)], output_dtypes=[mx.uint32])[0]
        assert table.nbytes == sum(a.nbytes for a in weights[:6 if first else 3])
        for plane in ((1, 2) if first else (3,)):
            original = weights[3:6] if plane == 2 else weights[:3]
            restored = unpack(inputs=[table], template=[("C", c), ("PLANE", plane)],
                              grid=(original[0].size, 1, 1), threadgroup=(128, 1, 1),
                              output_shapes=[a.shape for a in original], output_dtypes=[a.dtype for a in original])
            for expected, actual in zip(original, restored):
                assert mx.array_equal(expected.view(mx.uint16), actual.view(mx.uint16)).item(), (plane, "restore")

            # Compare both broadcast decode inputs and individually sorted prompt rows.
            tiled = [mx.contiguous(a.reshape(-1, 64, a.size//(bank*n)).swapaxes(-1, -2)).reshape(-1)
                     for a in original]
            ids = mx.random.randint(0, bank, (24,), dtype=mx.uint32)
            options = dict(grid=(n*8, 24, 1), threadgroup=(64, 1, 1),
                           output_shapes=[(24, n)], output_dtypes=[mx.float16])
            for repeats in (1, 24):
                inputs = [rand((24//repeats)*c), ids]
                shape = [("C", c), ("N", n), ("R", repeats)]
                baseline = ordinary(inputs=inputs+tiled, template=shape, **options)[0]
                result = gather(inputs=inputs+[table], template=shape+[("PLANE", plane)], **options)[0]
                assert mx.array_equal(baseline.view(mx.uint16), result.view(mx.uint16)).item(), (plane, repeats)
        # Bind the same table views used by the Swift worker. Keeping the
        # original weights as unused arguments changes command-buffer splits.
        views = []
        start = 0
        for original in weights[:6 if first else 3]:
            end = start + original.nbytes // 4
            views.append(table[start:end].view(original.dtype))
            start = end
        assert start == table.size
        mx.eval(*views)
        return [table] + (views if first else views*2)[1:] + weights[6:]

    up = make(bank*d*i, 4, 64) + make(bank*d*i, 4, 64) + make(d*i, 8, 128) + make(d*i, 8, 128)
    dw, shared, scalar = make(bank*d*i, 4, 64), make(d*i, 8, 128), make(d, 8, 64)
    down = dw + dw + shared + shared
    mx.eval(*up, *dw, *shared, *scalar)
    packed_up, packed_down = prepare(up, True), prepare(down, False)
    print("Matched all nine Q4 planes and six prefill gathers", flush=True)
    checked, worst, results = 0, 0, []
    for s in range(1, 17):
        x, hyper, inject = rand(s*d), rand(s*g*d), rand(s*g)
        mx.eval(x, hyper, inject)
        params = [("D", d), ("I", i), ("K", k), ("S", s), ("GS", 64)]
        for workload, pool in workloads:
            values = mx.random.uniform(-10, 10, (s, pool))
            if workload == "disjoint":
                # Each token chooses its own ten experts, with no weight reuse.
                allowed = mx.arange(pool)[None, :] // k == mx.arange(s)[:, None]
                values = mx.where(allowed, values, -100)
            else:
                values[:, 0] = 11
            values = mx.pad(values, ((0, 0), (0, 512-pool)), constant_values=-100)
            # Timing the same experts ten times in a row can keep the
            # smallest batches in cache. Move the pool between projections
            # while preserving the selected slots and the sharing pattern.
            batches = [values]
            if stream and trials:
                batches += [mx.roll(values, (j * max(51, pool)) % bank, axis=1) for j in range(1, 10)]
                mx.eval(*batches)

            cap = 2 if s < 6 else 3

            def select(index, batch=0):
                mode = 7 if index and not stream else cap+3
                return route(inputs=[batches[batch]], template=[("S", s), ("K", k), ("PAIR", 1), ("MOE", mode)],
                             grid=(32*s, 1, 1), threadgroup=(32*s, 1, 1),
                             output_shapes=[(s*k,), (s*k,), ((s*k+1)*3,)],
                             output_dtypes=[mx.uint32, mx.float32, mx.uint32])

            live = []
            for index in (0, 1):
                ids, _, order = select(index)
                width, groups, z = order[:3].tolist()
                counts = Counter(ids.tolist())
                if workload == "disjoint":
                    assert len(counts) == s*k
                if index and not stream:
                    assert width == 40 and groups == 1+len(counts) and z == 1
                else:
                    expected = (s+1)//2 + sum((v+cap-1)//cap for v in counts.values())
                    assert width == 80 and groups == expected and z == 1
                live.append(groups)

            def evaluate(index, batch=0):
                _, scores, order = select(index, batch)
                gate_up, reduction = (packed_up, packed_down) if index else (up, down)

                def project(data, first):
                    weights = gate_up if first else reduction
                    if index and not stream:
                        width, threads = 40, 32 if first else 64
                    else:
                        width, threads = 80, 128 if first else 256
                    return columns[index](
                        inputs=[data, order, *weights, *scalar], template=params+[("UP", int(first))],
                        grid=(width*threads, live[index], 1), threadgroup=(threads, 1, 1),
                        output_shapes=[(s*(k+1)*(i if first else d),), (s,)],
                        output_dtypes=[mx.float16, mx.float16])

                a, b = project(x, True)
                rows = project(a, False)[0]
                merge = vector_combine if stream and index else combine
                features = d//4 if stream and index else d
                y = merge(inputs=[rows, b, scores, hyper, inject],
                          template=[("D", d), ("K", k), ("T", mx.float16), ("G", g)],
                          grid=(features, s, 1), threadgroup=(128, 1, 1),
                          output_shapes=[hyper.shape], output_dtypes=[mx.float16])[0]
                return a, b, rows, y

            baseline, candidate = evaluate(0), evaluate(1)
            mx.eval(*baseline, *candidate)
            errors = []
            for j, (a, b) in enumerate(zip(baseline, candidate)):
                checked += a.size
                if stream:
                    assert mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item(), (s, workload, j)
                    continue
                u, v = np.asarray(a).astype(np.float32), np.asarray(b).astype(np.float32)
                relative = np.linalg.norm(u-v) / max(np.linalg.norm(u), 1e-7)
                # Tensor products round dequantized weights to FP16 before FP32 accumulation.
                assert relative < .005 and (j != 1 or relative == 0), (s, pool, j, relative)
                worst = max(worst, relative)
                errors.append(round(float(relative), 7))
            if trials and s in (2, 3, 4, 5, 6, 7, 8, 12, 16):
                samples = [[], []]
                sequence = [0, 1]
                for trial in range(trials+3):
                    rng.shuffle(sequence)
                    for j in sequence:
                        batch = [evaluate(j, n % len(batches))[-1] for n in range(10)]
                        start = perf_counter()
                        mx.eval(*batch)
                        if trial >= 3:
                            samples[j].append(1e6*(perf_counter()-start)/len(batch))
                medians = [round(median(t), 2) for t in samples]
                results.append((s, workload, trials, 10, *medians, *errors))
                print(*results[-1], flush=True)
    if output:
        with output.open("w", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            metrics = ("vector_us", "stream_us") if stream else (
                "hybrid_us", "tensor_us", "activation_rel_l2", "gate_rel_l2", "down_rel_l2", "residual_rel_l2")
            writer.writerow(("rows", "workload", "trials", "projections_per_trial", *metrics))
            writer.writerows(results)
    if stream:
        print("Exact FP16 agreement for", checked, "activation, gate, down and residual values")
    else:
        print("Checked", checked, "FP16 results, maximum relative L2 error", worst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernels", type=Path, required=True)
    parser.add_argument("--stream", action="store_true", help="Compare streamed Q4 against vectorized hybrid columns")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if not __debug__ or args.trials < 1 or (args.csv and not args.bench):
        parser.error("Requires assertions, positive trials and --bench when saving CSV")
    check(args.kernels, args.trials if args.bench else 0, args.csv, args.stream)
