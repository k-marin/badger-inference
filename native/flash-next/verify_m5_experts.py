"""Check M5 routing, Q4/Q8 projections and MoE combine on synthetic Flash Next blocks."""

from pathlib import Path

import mlx.core as mx
import numpy as np

patch = Path(__file__).with_name("flash.patch").read_text()
source = "\n".join(line.removeprefix("+") for line in patch.splitlines())


def kernel(name, inputs, outputs, header=""):
    body = source.split('name: "' + name + '"')[1].split('source: """')[1].split('"""')[0]
    return mx.fast.metal_kernel(
        name=name, input_names=inputs.split(), output_names=outputs.split(), source=body, header=header
    )


sigmoid = """template<typename T> inline T mlx_sigmoid(T v) {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(v)));
    return (v < 0) ? y : 1 - y;
}
"""
route = kernel("badger_routes", "values", "ids scores order")
experts = kernel(
    "badger_m5_expert",
    "x order gw gs gb uw us ub shw shs shb suw sus sub sgw sgs sgb",
    "result gates",
    "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n" + sigmoid,
)
combine = kernel("badger_m5_combine", "rows shared_gate logits hyper inject", "out", sigmoid)


chain = kernel(
    "badger_chain_v1",
    "x order gw gs gb uw us ub shw shs shb suw sus sub sgw sgs sgb dw ds db sdw sds sdb",
    "result gates",
    "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n" + sigmoid,
)


def check(chained=False, hybrid=0):
    rng = np.random.default_rng(602)
    mx.random.seed(815)
    d, i, k, g = 2560, 640, 10, 4

    def weights(n, m, bits, group):
        w = mx.random.randint(0, 256, (n, m * bits // 8), dtype=mx.uint8).view(mx.uint32)
        scale = mx.random.uniform(0.01, 0.04, (n, m // group), dtype=mx.float16) * (16 / 2**bits)
        return [w, scale, -scale * (2 ** (bits - 1))]

    bank = 24
    gate, up = [weights(bank * i, d, 4, 64) for _ in range(2)]
    down = weights(bank * d, i, 4, 64)
    sg, su = [weights(i, d, 8, 128) for _ in range(2)]
    sd, scalar = weights(d, i, 8, 128), weights(1, d, 8, 64)

    counts = set()
    for s in range(2, 17 if chained or hybrid else 9):
        logits = np.full((s, 512), -100, dtype=np.float32)
        for t in range(s):
            ids = rng.choice(k if s in (2, 8, 16) else bank, k, replace=False)
            if hybrid and 0 not in ids:
                ids[0] = 0  # One guaranteed expert at every density S.
            logits[t, ids] = np.arange(k)
        ids, scores, order = route(
            inputs=[mx.array(logits)],
            template=[("S", s), ("K", k), ("PAIR", 0), ("MOE", 2 if chained or hybrid else 1)],
            grid=(32 * s, 1, 1),
            threadgroup=(32 * s, 1, 1),
            output_shapes=[(s, k), (s, k), (s * k + 1, 3 if chained or hybrid else 2)],
            output_dtypes=[mx.uint32, mx.float32, mx.uint32],
        )
        expected = {}
        for t, row in enumerate(ids.tolist()):
            for rank, expert in enumerate(row):
                expected[expert] = expected.get(expert, 0) | ((rank + 1) << (4 * t))
        if chained or hybrid:
            count, y, z = order[0].tolist()
            assert (count, y, z) == (1+len(expected), 1, 1)
            slots = sorted((e, lo | hi << 32) for e, lo, hi in order[1:count].tolist())
        else:
            slots = [(e, mask) for e, mask in order.tolist() if mask]
        assert sorted(expected.items()) == slots
        counts.update(sum(bool(mask >> (4*t) & 15) for t in range(s)) for _, mask in slots)

        def project(x, a, b, shared, other, first):
            n = i if first else d
            groups = (s * k + 1) * (n // (16 if first else 32)) + ((s + 3) // 4 if first else 0)
            return experts(
                inputs=[x, order, *a, *b, *shared, *other, *scalar],
                template=[("D", d), ("I", i), ("K", k), ("S", s), ("GS", 64), ("UP", int(first)), ("HYBRID", int(hybrid))],
                grid=(groups * 128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(s, k + 1, n), (s,)],
                output_dtypes=[mx.float16, mx.float16],
            )

        x = mx.random.uniform(-0.3, 0.3, (s, d), dtype=mx.float16)
        if chained:
            rows, gates = chain(
                inputs=[x, order, *gate, *up, *sg, *su, *scalar, *down, *sd],
                template=[("D", d), ("I", i), ("K", k), ("S", s), ("GS", 64)],
                grid=((s*k+1)*512, 1, 1), threadgroup=(512, 1, 1),
                output_shapes=[(s, k+1, d), (s,)], output_dtypes=[mx.float16]*2)
        else:
            act, gates = project(x, gate, up, sg, su, True)
            rows, _ = project(act, down, down, sd, sd, False)
        hyper = mx.random.uniform(-1, 1, (s, g, d), dtype=mx.float16)
        inject = mx.random.uniform(-1, 1, (s, g), dtype=mx.float16)
        out = combine(
            inputs=[rows, gates, scores, hyper, inject],
            template=[("D", d), ("K", k), ("G", g), ("T", mx.float16)],
            grid=(d, s, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[hyper.shape],
            output_dtypes=[mx.float16],
        )[0]
        mx.eval(out)

        def ref(x, w, bits, group):
            return (
                x.astype(mx.float32)
                @ mx.dequantize(*w, group_size=group, bits=bits).astype(mx.float32).T
            )

        for t in range(s):
            rank = t % k
            for slot in (range(k + 1) if hybrid else (rank, k)):
                e = int(ids[t, slot].item()) if slot < k else 0

                def mat(v, w, shared, n):
                    if slot == k:
                        return ref(v, shared, 8, 128)
                    weights = [p[e * n : (e + 1) * n] for p in w]
                    # The sparse SIMD path applies scale and bias in FP32.
                    # Tensor tiles round dequantized weights to half first.
                    if hybrid == 1 and sum(bool(expected[e] >> (4*t) & 15) for t in range(s)) <= 3:
                        weights[1:] = [a.astype(mx.float32) for a in weights[1:]]
                    return ref(v, weights, 4, 64)

                a = mat(x[t], gate, sg, i)
                b = mat(x[t], up, su, i)
                target = a * mx.sigmoid(a) * b
                if chained:
                    aa = a.astype(mx.float16)
                    activation = (aa * mx.sigmoid(aa)) * b.astype(mx.float16)
                else:
                    activation = act[t, slot]
                    np.testing.assert_allclose(
                        np.asarray(activation), np.asarray(target), rtol=0.004, atol=0.002)
                target = mat(activation, down, sd, d)
                np.testing.assert_allclose(
                    np.asarray(rows[t, slot]), np.asarray(target), rtol=0.005, atol=0.002
                )
        scalar_ref = ref(x, scalar, 8, 64).reshape(s)
        np.testing.assert_allclose(np.asarray(gates), np.asarray(scalar_ref), rtol=0.005, atol=0.002)
        mix = (rows[:, :k] * mx.softmax(scores, axis=-1)[..., None]).sum(axis=1)
        mix += mx.sigmoid(gates[:, None]) * rows[:, k]
        target = hyper + mix[:, None, :] * 2 * mx.sigmoid(inject[..., None] / g)
        np.testing.assert_allclose(np.asarray(out), np.asarray(target), rtol=0.005, atol=0.003)
        print(f"Passed {s} rows with {len(slots)} unique experts and {s * k} routes", flush=True)


    if hybrid:
        assert counts == set(range(1, 17))
        print("Validated route densities", sorted(counts))


if __name__ == "__main__":
    if not __debug__ or not mx.metal.is_available():
        raise SystemExit("Requires Apple GPU family 10 and assertions")
    check()
    check(chained=True)
    check(hybrid=1)
    check(hybrid=2)
