"""Check reduced speculative Q4 expert groups against masked full projections."""
import argparse
from collections import defaultdict
from pathlib import Path

import mlx.core as mx


def check(kernels, tails):
    source = kernels.read_text()

    def extract(key):
        return source.split('private let ' + key + ' = """')[1].split('"""')[0]

    def body(name):
        return source.split('name: "' + name + '"')[1].split('source: """')[1].split('"""')[0]

    def kernel(name, inputs, outputs, program):
        return mx.fast.metal_kernel(name=name, input_names=inputs.split(), output_names=outputs.split(),
                                    source=program, header=extract("mlxOperationsHeader"))

    d, i, k, g, bank = 2560, 640, 10, 4, 48
    mx.random.seed(117)
    # Use the scalar-load kernel for the full reference so a lane or
    # column mix-up in the vectorized 640-input tail cannot cancel out.
    inputs = "x order gw gs gb uw us ub shw shs shb suw sus sub sgw sgs sgb"
    source_q4 = "#define HYBRID 1\n" + extract("badgerColumnSource")
    reference_columns = kernel("full_columns", inputs, "result gates", source_q4)
    columns = kernel("tail_columns", inputs, "result gates", "#define VECTOR_Q4 1\n" + source_q4)
    routers, mergers = {}, {}
    for limit in [k, *tails]:
        define = "" if limit == k else f"#define BADGER_TAIL_K {limit}\n"
        routers[limit] = kernel(f"tail_route_{limit}", "values", "ids scores order",
                                define + body("badger_routes"))
        mergers[limit] = kernel(f"tail_combine_{limit}", "rows shared_gate logits hyper inject", "out",
                                define + body("badger_m5_combine"))

    def rand(n):
        return mx.random.uniform(-1, 1, (n,), dtype=mx.float16)

    def group_size(width):
        return 2 if width < 6 else 3

    def weights(n, bits, size):
        words = mx.random.randint(0, 256, (n * bits // 8,), dtype=mx.uint8).view(mx.uint32)
        return [words, rand(n // size) * (.02 if bits == 4 else .001), rand(n // size) * .01]

    up = weights(bank*d*i, 4, 64) + weights(bank*d*i, 4, 64) + weights(d*i, 8, 128) + weights(d*i, 8, 128)
    down, shared, scalar = weights(bank*d*i, 4, 64), weights(d*i, 8, 128), weights(d, 8, 64)
    down = down + down + shared + shared
    mx.eval(*up, *down, *scalar)
    checked, blocks = 0, 0
    # Packed rows are [anchor, primary suffix, sibling suffix]. Include a
    # pair, a triple and a triple beyond the eight-row linear decode limit.
    sibling_starts = {4: 3, 8: 4, 12: 7}
    for s in range(1, 17):
        x, hyper, inject = rand(s*d), rand(s*g*d), rand(s*g)
        cap = group_size(s)
        for pool in (bank, k):
            values = mx.random.uniform(-3, 3, (s, pool))
            values[:, 0] = 4
            split = sibling_starts.get(s) if pool == bank else None
            if split is not None:
                # Only the final primary row and first sibling rows pick
                # expert 1. Its entire group survives the reduced tail mask.
                values[:, 1] = -4
                values[split-1:split+cap-1, 1] = 5
            values = mx.pad(values, ((0, 0), (0, 512-pool)), constant_values=-100)

            def route(limit, mode):
                size = (s*k+1)*3 if mode else s*(k+1)
                return routers[limit](
                    inputs=[values], template=[("S", s), ("K", k), ("PAIR", 1), ("MOE", mode)],
                    grid=(32*s, 1, 1), threadgroup=(32*s, 1, 1),
                    output_shapes=[(s*k,), (s*k,), (size,)],
                    output_dtypes=[mx.uint32, mx.float32, mx.uint32])

            prefill = route(k, 0)
            ids, scores, full_order = route(k, cap+3)
            selected = ids.tolist()

            def project(order, limit):
                # Atomic group allocation can change record order. Each expert
                # must still get the right retained slots, grouped in row order.
                slots = defaultdict(list)
                for j, expert in enumerate(selected):
                    row, rank = divmod(j, k)
                    if row == 0 or rank < limit:
                        slots[expert].append(row*(k+1) + rank)
                expected = [(expert, dest[b:b+cap]) for expert, dest in slots.items()
                            for b in range(0, len(dest), cap)]
                live = (s+1)//2 + len(expected)
                table = order[:3*(len(expected)+1)].tolist()
                assert table[:3] == [80, live, 1], (s, pool, limit, table[:3], live)
                actual = []
                for j in range(3, len(table), 3):
                    expert, packed, n = table[j:j+3]
                    assert 1 <= n <= cap, (s, pool, limit, expert, n)
                    actual.append((expert, [(packed >> (8*t)) & 255 for t in range(n)]))
                assert sorted(actual) == sorted(expected), (s, pool, limit, "destinations")
                if split is not None:
                    cross = [row*(k+1) for row in range(split-1, split+cap-1)]
                    assert (1, cross) in actual, (s, limit, "cross-branch group")
                    # Count the groups needed if the same retained rows were
                    # dispatched separately, without duplicating the anchor.
                    separate = 0
                    a, b = group_size(split), group_size(s-split)
                    for dest in slots.values():
                        left = sum(slot < split*(k+1) for slot in dest)
                        separate += (left+a-1)//a + (len(dest)-left+b-1)//b
                    assert len(actual) < separate, (s, limit, len(actual), separate)

                def run(data, first):
                    threads = 128 if first else 256
                    projection = reference_columns if limit == k else columns
                    return projection(
                        inputs=[data, order, *(up if first else down), *scalar],
                        template=[("D", d), ("I", i), ("K", k), ("S", s), ("GS", 64), ("UP", int(first))],
                        grid=(80*threads, live, 1), threadgroup=(threads, 1, 1),
                        output_shapes=[(s*(k+1), i if first else d), (s,)],
                        output_dtypes=[mx.float16, mx.float16])

                activation, gate = run(x, True)
                return activation, gate, run(activation, False)[0]

            def combine(limit, rows, gates, logits, column=True):
                return mergers[limit](
                    inputs=[rows, gates, logits, hyper, inject],
                    template=[("D", d), ("K", k), ("T", mx.float16), ("G", g), ("COLUMN", int(column))],
                    grid=(d if limit == k else d // 4, s, 1), threadgroup=(128, 1, 1),
                    output_shapes=[hyper.shape], output_dtypes=[mx.float16])[0]

            full_up, full_gate, full_down = project(full_order, k)
            prefill_result = combine(k, full_down, full_gate, scores, column=False)
            for tail in tails:
                context = (s, pool, tail)
                untouched = combine(tail, full_down, full_gate, scores, column=False)
                assert mx.array_equal(untouched.view(mx.uint16), prefill_result.view(mx.uint16)).item(), (
                    *context, "prefill residual")
                for a, b in zip(prefill, route(tail, 0)):
                    assert mx.array_equal(a.view(mx.uint32), b.view(mx.uint32)).item(), (*context, "prefill")
                picks, logits, order = route(tail, cap+3)
                assert mx.array_equal(picks, ids).item(), (*context, "IDs")
                assert mx.array_equal(logits.view(mx.uint32), scores.view(mx.uint32)).item(), (*context, "scores")
                act, gate, rows = project(order, tail)
                # Every row retains its shared Q8 expert at slot K.
                active = mx.array([[row == 0 or rank < tail or rank == k for rank in range(k+1)]
                                   for row in range(s)])
                keep = active.reshape(-1, 1)
                # Full reference discards unused outputs and renormalizes by
                # padding removed logits with -inf. Poison the candidate's
                # omitted slots so even multiplying an invalid row by zero fails.
                masked = mx.where(active[:, :k].reshape(-1), scores, -float("inf"))
                reference = combine(k, mx.where(keep, full_down, mx.array(0, dtype=mx.float16)), full_gate, masked)
                poisoned = mx.where(keep, rows, mx.array(float("nan"), dtype=mx.float16))
                result = combine(tail, poisoned, gate, logits)
                for name, a, b in [("up", act, full_up), ("down", rows, full_down)]:
                    equal = a.view(mx.uint16) == b.view(mx.uint16)
                    assert mx.all(mx.where(keep, equal, True)).item(), (*context, name)
                for name, a, b in [("gate", gate, full_gate), ("residual", result, reference)]:
                    assert mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item(), (*context, name)
                checked += (k+1+(s-1)*(tail+1))*(i+d) + gate.size + result.size
                blocks += 1
    print(f"Matched {blocks} route tables and prefill blocks, {checked} retained FP16 values bit for bit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernels", type=Path, required=True)
    parser.add_argument("--tails", type=int, nargs="+", choices=range(1, 10), default=[1, 5, 9])
    args = parser.parse_args()
    if not __debug__:
        parser.error("This check requires Python assertions")
    check(args.kernels, args.tails)
