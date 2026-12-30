"""Optional V4.1 decode and verification kernels for oMLX MXFP4 offloaded experts.

Reuse the installed runtime's projections and rounding. Global router IDs never
index a resident projection. Bank.route loads missing rows and returns local IDs.
"""
import os
from types import SimpleNamespace


def slot_source(source):
    """Adapt only the projection body. Refuse unfamiliar upstream kernels."""
    _, marker, tail = source.partition("float g4[4], u4[4];")
    if (not marker or tail.count("chosen") != 1 or "uint(chosen[slot])" not in tail
            or any(word in tail for word in ("scores", "out_idx", "out_w", "bias["))):
        raise ValueError("Unsupported V4.1 projection kernel")
    return """
        threadgroup float hblock[32];
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint slot = threadgroup_position_in_grid.y;
        const float rw = slot == TOPK ? 1.0f : weights[slot];
    """ + marker + tail.replace("chosen[slot]", "resident[slot]")


def kernels(mx, dm, formats):
    up = mx.fast.metal_kernel(
        name="badger_v41_up_" + dm.format_tag(formats),
        input_names=["resident", "weights", "limit", "xq", "w1", "s1p", "b1p",
                     "w3", "s3p", "b3p", "sw1", "ss1", "sb1", "sw3", "ss3", "sb3"],
        output_names=["hq"], source=slot_source(dm._UP),
        header=dm.format_macros(zip(dm._ROLES, formats)) + dm._HEADER,
    )
    return up, dm._kernels(formats)[1]


def project(mx, dm, pair, bank, shared, c, local, weights, q):
    expert = bank.expert
    up, down = pair
    k, d, m = c.n_activated_experts, c.dim, c.moe_inter_dim
    template = [("TOPK", k), ("DIM", d), ("INTER", m)]
    hidden = up(
        inputs=[local, weights, dm._const((c.swiglu_limit,)), q,
                *dm._parts(expert.w1), *dm._parts(expert.w3),
                *dm._parts(shared.w1), *dm._parts(shared.w3)],
        template=template, grid=(m // 32 * 256, k + 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[((k + 1) * m,)], output_dtypes=[mx.float32],
    )[0]
    return down(
        inputs=[hidden, local, *dm._parts(expert.w2), *dm._parts(shared.w2)],
        template=template, grid=(d // 4 * (k + 1) * 32, 1, 1),
        threadgroup=((k + 1) * 32, 1, 1),
        output_shapes=[(d,)], output_dtypes=[mx.bfloat16],
    )[0]


def _routes(mx, dm, moe, scores, c, n):
    # One 32-thread group per token. The single-token projection expects flat IDs.
    router = getattr(moe.experts.slots, "_badger_route", None)
    if router is None:
        router = dm._route_kernel()
    k = c.n_activated_experts
    shape = (n, k) if n > 1 else (k,)
    return router(
        inputs=[scores, moe.gate.routing_bias(), dm._const((c.route_scale,))],
        template=[("NE", c.n_routed_experts), ("TOPK", k)],
        grid=(32, n, 1), threadgroup=(32, 1, 1),
        output_shapes=[shape, shape], output_dtypes=[mx.uint32, mx.float32],
    )


def routed(mx, dm, pair, moe, x, c):
    scores, q = dm._gate(moe, x.reshape(1, -1), c)
    ids, weights = _routes(mx, dm, moe, scores, c, 1)
    bank = moe.experts.slots
    local = bank.route(ids)
    return project(mx, dm, pair, bank, moe.shared_experts, c, local, weights, q)


def row_source(source):
    """Retain the installed math, replacing just top-k with the mapped slots."""
    head, a, rest = source.partition("const device float* sc_b")
    routing, b, tail = rest.partition("float g4[4], u4[4];")
    if (not a or not b or "ys < uint(NB * TOPK)" not in head
            or "const uint e = uint(chosen[slot]);" not in routing
            or any(word in tail for word in ("chosen", "scores", "out_idx", "out_w", "bias["))):
        raise ValueError("Unsupported V4.1 block projection kernel")
    return head + """
        const float rw = weights[ys];
        const uint e = uint(resident[ys]);
    """ + b + tail


def row_kernels(mx, dm, formats):
    up = mx.fast.metal_kernel(
        name="badger_v41_up_rows_" + dm.format_tag(formats),
        input_names=["resident", "weights", "limit", "xq", "w1", "s1p", "b1p",
                     "w3", "s3p", "b3p", "sw1", "ss1", "sb1", "sw3", "ss3", "sb3"],
        output_names=["hq", "hqs"], source=row_source(dm._UP_NB),
        header=dm.format_macros(zip(dm._ROLES, formats)) + dm._HEADER,
    )
    # The non-MMA path keeps the reduction order of greedy single-token decode.
    _, down, combine = dm._kernels_nb(False, formats)
    overlap = None
    if os.getenv("BADGER_DEEPSEEK_OVERLAP", "0") == "1":
        from ..muse_io import load_reader
        from .deepseek_overlap import compile_pair

        reader = load_reader()
        if reader is None:
            raise ValueError("SSD overlap requires ./native/muse/build")
        overlap = (compile_pair(mx, dm, formats), reader)
    return up, down, combine, overlap


def project_rows(mx, dm, kernels, moe, x, c):
    bank, shared = moe.experts.slots, moe.shared_experts
    expert = bank.expert
    k, d, m, n = c.n_activated_experts, c.dim, c.moe_inter_dim, x.shape[0]
    scores, q = dm._gate(moe, x, c)
    ids, weights = _routes(mx, dm, moe, scores, c, n)
    if n * k > bank.capacity and len(set(ids.reshape(-1).tolist())) > bank.capacity:
        # A low RAM target or unusually diverse routing can exceed one bank.
        # Finish the first projection before any slot is recycled.
        if n <= 1:
            raise ValueError("DeepSeek expert bank below routing floor")
        half = n // 2
        left = project_rows(mx, dm, kernels, moe, x[:half], c)
        mx.eval(left)
        right = project_rows(mx, dm, kernels, moe, x[half:], c)
        return mx.concatenate([left, right])
    if hasattr(bank, "_badger_verified"):
        bank._badger_verified += 1
        # The vendor scorer adds one tick per route. Advance its logical
        # clock only at verification, so eviction and resize agree on decay.
        extra = getattr(bank, "_badger_age_extra", 0)
        if extra and not getattr(bank, "_badger_prefilling", False):
            bank._clock += extra
    up, down, combine, overlap = kernels
    if overlap is not None:
        from .deepseek_overlap import split

        ahead = getattr(bank, "_badger_ahead", None)
        if getattr(ahead, "router", None) is not None and ahead.block is not None:
            ahead.router.predict(mx, dm, bank, x, c, ids)
        local, out = split(mx, dm, moe, c, q, ids, weights, *overlap)
        if out is not None:
            return out
    else:
        local = bank.route(ids)
    args = [("TOPK", k), ("DIM", d), ("INTER", m), ("NB", n)]
    routed, common = up(
        inputs=[local, weights, dm._const((c.swiglu_limit,)), q,
                *dm._parts(expert.w1), *dm._parts(expert.w3),
                *dm._parts(shared.w1), *dm._parts(shared.w3)],
        template=args, grid=((n*k + 1)*256, m // 32, 1), threadgroup=(256, 1, 1),
        output_shapes=[(n*k*m,), (n*m,)], output_dtypes=[mx.float32, mx.float32],
    )
    partial = down(
        inputs=[routed, local, *dm._parts(expert.w2)], template=args[:3],
        grid=(n*k*32, d // 4, 1), threadgroup=(k*32, 1, 1),
        output_shapes=[(n*d,)], output_dtypes=[mx.float32],
    )[0]
    return combine(
        inputs=[common, partial, *dm._parts(shared.w2)], template=args[1:],
        grid=(d // 8 * 64, 1, 1), threadgroup=(64, 1, 1),
        output_shapes=[(n*d,)], output_dtypes=[mx.bfloat16],
    )[0].reshape(n, d)


def verify_rows(mx, df, dm, kernels, layer, h, pre, cache, shared, start):
    """One causal verification pass with the runtime's attention rollback state."""
    c, att = layer._config, layer.attn
    n, m = h.shape[1], c.hc_mult
    residual = h.reshape(n, -1)
    a, x, q, _ = df.mix_nb(layer, "attn", c, residual, pre.reshape(n, m))
    qa, kv = df._qa_kv_nb(att, x, q, False, True)
    cos, sin = df._cos_sin_nb(c, bool(c.compress_ratios[att._layer]), list(range(start, start+n)))
    qr, qrq, packed = df.attn_mid_nb(att, qa, kv, cos, sin, c)
    q = df._q_nb(att, qr, qrq, cos, sin, c, False, True)
    oq = df._verify_attention(att, x, qr, q, packed, cos, sin, cache, shared, start, c)
    sub = df._out_nb(att, oq, c, False, False, True)
    f, x, _, state = df.mix_nb(layer, "ffn", c, residual, a[:, :m], sub=sub,
                               post=a[:, m:2*m], comb=a[:, 2*m:])
    y = project_rows(mx, dm, kernels, layer.ffn, x, c)
    out = df.hc_post_nb(y, state, f[:, m:2*m], f[:, 2*m:], c)
    return out.reshape(h.shape), f[:, :m].reshape(pre.shape)


def install(model, lookup=False):
    """Specialize only this text tower. Keep prefill and the first token upstream."""
    import mlx.core as mx
    from omlx.patches.deepseek_v41 import decode_fused as df, decode_moe as dm, language

    c = model._config
    if (c.n_activated_experts != 6 or c.n_routed_experts != 384
            or c.moe_inter_dim % 32 or c.dim % 1024):
        return 0
    formats = (("mxfp4", 4, 32),) * 3 + (("mxfp8", 8, 32),) * 3
    for layer in model.layers:
        if (type(layer) is not language.Block or layer._tensor_group is not None
                or getattr(layer, "_omlx_verify_exact", False)):
            return 0
        # Check the actual resident layout without making ordinary full-model
        # kernels believe the offloaded bank has all 384 experts.
        moe = layer.ffn
        proxy = SimpleNamespace(experts=moe.experts.slots.expert,
                                shared_experts=moe.shared_experts)
        if dm._formats(proxy) != formats or not df.supported(
                SimpleNamespace(ffn=proxy, attn=layer.attn), c):
            return 0
    pair = kernels(mx, dm, formats)
    if lookup:
        if (not callable(getattr(model, "mtp_partial_rollback", None))
                or not all(callable(getattr(df, method, None)) for method in (
                    "_verify_attention", "mix_nb", "_qa_kv_nb", "_cos_sin_nb",
                    "attn_mid_nb", "_q_nb", "_out_nb", "hc_post_nb"))):
            raise ValueError("DeepSeek verification unavailable in this oMLX build")
        rows = row_kernels(mx, dm, formats)

    class SlotBlock(language.Block):
        def __call__(self, h, pre, cache, shared, start, image_mask, ced_tail=None):
            if (lookup and start and ced_tail is None and image_mask is None
                    and h.shape[0] == 1 and 2 <= h.shape[1] <= 16
                    and getattr(cache, "_mtp_verify_state", None) is not None):
                return verify_rows(mx, df, dm, rows, self, h, pre, cache, shared, start)
            if (ced_tail is not None or image_mask is not None or h.shape[:2] != (1, 1)
                    or not start or getattr(cache, "_mtp_verify_state", None) is not None):
                return super().__call__(h, pre, cache, shared, start, image_mask, ced_tail)
            n = c.hc_mult
            residual = h.reshape(-1)
            a, x, q, _ = df.mix(self, "attn", c, residual, pre.reshape(-1))
            attn = df.decode_attention(self.attn, x, q, cache, shared, start, c, False)
            f, x, _, state = df.mix(self, "ffn", c, residual, a[:n], sub=attn,
                                    post=a[n:2*n], comb=a[2*n:])
            y = routed(mx, dm, pair, self.ffn, x, c)
            out = df.hc_post(y, state, f[n:2*n], f[2*n:], c)
            return out.reshape(h.shape), f[:n].reshape(pre.shape)

    router = None
    if os.getenv("BADGER_DEEPSEEK_SIMD_ROUTE", "0") == "1":
        from .deepseek_router import kernel
        router = kernel(mx)
    changed = []
    try:
        for layer in model.layers:
            object.__setattr__(layer, "__class__", SlotBlock)
            changed.append(layer)
            if router is not None:
                layer.ffn.experts.slots._badger_route = router
    except BaseException:
        for layer in changed:
            if hasattr(layer.ffn.experts.slots, "_badger_route"):
                del layer.ffn.experts.slots._badger_route
            object.__setattr__(layer, "__class__", language.Block)
        raise
    return len(changed)
