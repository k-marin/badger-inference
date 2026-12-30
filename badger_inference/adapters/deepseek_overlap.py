"""Overlap Metal work for resident experts with disjoint SSD slot fills."""

from functools import lru_cache
import math
import time

from .deepseek_cache import LEARNING_GROUPS
from .deepseek_io import reader_fd
from .deepseek_slots import Lease


def swap(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Unsupported V4.1 Metal projection layout")
    return source.replace(old, new)


@lru_cache(maxsize=1)
def compile_pair(mx, dm, formats):
    from badger_inference.adapters.deepseek_metal import row_source
    header = dm.format_macros(zip(dm._ROLES, formats)) + dm._HEADER

    def kernel(name, inputs, out, source):
        return mx.fast.metal_kernel(name="badger_split_" + name + dm.format_tag(formats),
                                    input_names=inputs.split(), output_names=out.split(),
                                    source=source, header=header)

    # A negative index encodes a destination that belongs to the SSD reader.
    src = row_source(dm._UP_NB)
    idx = "const uint e = uint(resident[ys]);"
    hot = swap(src, idx, "if (resident[ys] < 0) return; " + idx)
    cold = swap(src, idx, """
        if (resident[ys] >= 0) return;
        const uint e = uint(~resident[ys]);
    """)
    cold, sep, _ = cold.partition("} else {\n        float g4[4 * NB], u4[4 * NB];")
    if not sep:
        raise ValueError("Unsupported shared up projection")
    names = "resident weights limit xq w1 s1p b1p w3 s3p b3p"
    up_hot = kernel("up_hot", names + " sw1 ss1 sb1 sw3 ss3 sb3", "hq hqs", hot)
    up_cold = kernel("up_cold", names, "hq", cold + "}\n")
    down, sep, _ = dm._DOWN_R_NB.partition("if (lane < 4) part[slot * 4 + lane]")
    if not sep:
        raise ValueError("Unsupported routed down projection")
    idx = "const uint e = uint(idx[b * TOPK + slot]);"
    resident = swap(down, idx, "if (idx[b * TOPK + slot] < 0) return; " + idx)
    resident += "if (lane < 4) routed[(b * TOPK + slot) * DIM + row0 + lane] = bfloat16_t(acc[lane]);"
    down_hot = kernel("down_hot", "hq idx w2 s2p b2p", "routed", resident)
    shared = swap(dm._DOWN_S_NB, "bfloat16_t(partial[b * DIM + row0 + lane] + float(bfloat16_t(acc[lane * NB + b])))",
                  "bfloat16_t(acc[lane * NB + b])")
    down_shared = kernel("down_shared", "hqs sw2 ss2 sb2", "out", shared)
    finish = swap(dm._DOWN_R_NB, idx, """
    int loc = idx[b * TOPK + slot];
    if (loc < 0) {
        const uint e = uint(~loc);
    """)
    finish = swap(finish, "threadgroup_barrier(mem_flags::mem_threadgroup);", """
    } else if (lane < 4) {
        part[slot * 4 + lane] = float(routed[(b * TOPK + slot) * DIM + row0 + lane]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);""")
    finish = swap(finish, "partial[b * DIM + row0 + lane] = total;",
                  "out[b * DIM + row0 + lane] = bfloat16_t(total + float(common[b * DIM + row0 + lane]));")
    down_cold = kernel("down_cold", "hq idx w2 s2p b2p routed common", "out", finish)
    return up_hot, down_hot, down_shared, up_cold, down_cold


def spans(bank):
    """Cache file offsets only. A resize must never retain the previous buffers."""
    layout = getattr(bank, "_badger_layout", None)
    if layout is None:
        layout = []
        count = bank.plan.count
        for proj, fields in bank._views.items():
            first = bank.plan.slabs(bank.prefix, proj, 0)
            last = bank.plan.slabs(bank.prefix, proj, count - 1)
            if len(first) != len(last) or len(first) != len(fields):
                return None
            for a, b in zip(first, last):
                field = a.key.rsplit(".", 1)[1]
                if (field not in fields or a.key != b.key or a.fd != b.fd
                        or a.nbytes != b.nbytes or b.offset != a.offset + (count - 1)*a.nbytes):
                    return None
                layout.append((proj, field, (reader_fd(bank.plan, a.fd), a.offset, a.nbytes*count, None, (count,))))
        if len(layout) != 6 or sum(x[2][2] for x in layout) != bank.expert_bytes*count:
            return None
        bank._badger_layout = layout
    return ([spec for _, _, spec in layout],
            [bank._views[proj][field][2] for proj, field, _ in layout])


def fill(bank, flat, needed, launch, sync, reader, fallback):
    """Reserve disjoint destinations and launch only the protected hits.

    Each verification is serialized. Before a CPU write, drain earlier users of
    the bank. A slot cannot be reused by the next request until this read and
    the consuming projection have finished. Publish all six slabs together.
    """
    from badger_inference.muse_io import during_read, read_rows

    ahead = getattr(bank, "_badger_ahead", None)
    staged = ahead.observe(bank, flat, needed, reader) if ahead else None
    phases = getattr(bank, "_badger_phases", None)
    if phases is not None:
        start = time.perf_counter()
    trace = getattr(bank, "_route_trace", None)
    if trace:
        sink, layer = trace
        try:
            sink.write(f"{layer} " + " ".join(map(str, needed)) + "\n")
            if layer == 39:
                sink.flush()
        except OSError:
            # A diagnostic failure must not leave a partially installed bank.
            bank._route_trace = None
            raise
    if getattr(bank, "_route_groups", LEARNING_GROUPS) < LEARNING_GROUPS:
        bank._route_counts.update(needed)
        bank._route_groups += 1
    slots = bank.slot_of
    misses = [i for i in needed if i not in slots]
    pressure = getattr(bank, "_pressure", None)
    if pressure is not None:
        pressure.observe(misses)
    if not 1 <= len(misses) <= 24 or bank._ahead or not bank._views_current():
        return fallback(flat, needed)
    parts = spans(bank)
    if parts is None:
        return fallback(flat, needed)
    direct = getattr(ahead, "direct", None)
    leased = None
    if direct and staged:
        row, candidate = next(iter(staged.items()))
        if isinstance(candidate, Lease):
            if (candidate.bank is bank and row in misses and bank.free
                    and bank.free[-1] == candidate.slot
                    and all(a is b for a, b in zip(candidate.views, parts[1], strict=True))):
                leased = row
                misses.remove(row)
                misses.insert(0, row)  # consume the just-released slot first
            else:
                staged = None
    protected = set(needed)
    if hasattr(ahead, "protect"):
        ahead.protect(bank, protected)
    for e in needed:
        if e in slots:
            bank.hits += 1
            slots[e] = slots.pop(e)
    jobs = []
    try:
        victims = None
        if len(misses) - len(bank.free) > 1 and hasattr(bank, "_hotness"):
            from omlx.patches.deepseek_v41.moe_offload import EVICTION_HALF_LIFE
            # All victims have the same score timestamp. Stable sorting
            # preserves the vendor's oldest-first tie break across the batch.
            decay = math.log(2.0) / EVICTION_HALF_LIFE
            victims = iter(sorted((i for i in slots if i not in protected),
                                  key=lambda i: bank._hotness(i, decay)))
        for e in misses:
            if bank.free:
                slot = bank.free.pop()
            else:
                victim = next(victims) if victims is not None else bank._victim(protected)
                slot = slots.pop(victim)
                if pressure is not None:
                    pressure.evict(victim)
            jobs.append((e, slot))
        if phases is not None:
            reserved = time.perf_counter()
        sync()
        if phases is not None:
            fenced = time.perf_counter()
        if direct:
            direct.after_fence(bank, protected, parts[1], pressure, victims)
        mapped = {e: ~slot for e, slot in jobs}
        signed = [slots[i] if i in slots else mapped[i] for i in flat]
        demand = jobs
        if staged:
            if isinstance(staged, tuple):
                staged = {staged[0]: staged[1]}
            demand = [(e, slot) for e, slot in jobs if e not in staged]

            def install():
                # Negative slots are deliberately skipped by hot Metal kernels.
                # Native demand writes target only the other missing slots.
                for row, buffers in staged.items():
                    if row == leased:
                        if buffers.slot != ~mapped[row]:
                            raise RuntimeError("Direct expert lost its reservation")
                        continue
                    dest = ~mapped[row]
                    if getattr(reader, "copy_expert", None) is not None:
                        from ..muse_io import copy_expert
                        copy_expert(reader.copy_expert, parts[1], dest, buffers)
                        continue
                    for view, data in zip(parts[1], buffers, strict=True):
                        view[dest:dest+1] = data
                ahead.used += len(staged)
        if demand and getattr(reader, "batch", None):
            gaps = getattr(bank, "_badger_gaps", None)
            probe = gaps is not None and phases is not None and phases[4] % 67 == 0
            with during_read(reader, *parts, demand):
                launch(signed)
                if staged:
                    install()
                if phases is not None:
                    queued = time.perf_counter()
                if probe:
                    # Once the hot projections finish, the cold projection
                    # cannot launch until the CPU read group has joined.
                    sync()
                    hot_done = time.perf_counter()
            if probe:
                gaps.append((len(demand), hot_done-queued, time.perf_counter()-hot_done))
        else:
            launch(signed)
            if staged:
                install()
            if phases is not None:
                queued = time.perf_counter()
            if demand:
                read_rows(reader, *parts, demand)
        if phases is not None:
            phases[0] += reserved - start
            phases[1] += fenced - reserved
            phases[2] += queued - fenced
            phases[3] += time.perf_counter() - queued
            phases[4] += 1
            phases[5] += len(demand)
    except BaseException:
        try:
            sync()
        finally:
            bank.free.extend(slot for _, slot in jobs)
        raise
    slots.update(jobs)
    if leased is not None:
        direct.installed += 1
        direct.saved += bank.expert_bytes
    bank.misses += len(jobs)
    bank.fetched_bytes += bank.expert_bytes * len(jobs)
    return [slots[i] for i in flat]


def split(mx, dm, moe, c, q, ids, weights, kernels, reader):
    bank = moe.experts.slots
    expert, shared = bank.expert, moe.shared_experts
    n, k = ids.shape
    d, m = c.dim, c.moe_inter_dim
    args = [("TOPK", k), ("DIM", d), ("INTER", m), ("NB", n)]
    up_hot, down_hot, down_shared, up_cold, down_cold = kernels
    up_args = [weights, dm._const((c.swiglu_limit,)), q, *dm._parts(expert.w1), *dm._parts(expert.w3)]
    dargs = dict(template=args[:3], grid=(n*k*32, d//4, 1), threadgroup=(k*32, 1, 1))
    state = []
    old = bank._ensure_in_place

    def launch(signed_slots):
        local = mx.array(signed_slots, dtype=mx.int32)
        hot, sh = up_hot(
            inputs=[local, *up_args, *dm._parts(shared.w1), *dm._parts(shared.w3)],
            template=args, grid=((n*k + 1)*256, m // 32, 1), threadgroup=(256, 1, 1),
            output_shapes=[(n*k*m,), (n*m,)], output_dtypes=[mx.float32, mx.float32])
        ready = down_hot(inputs=[hot, local, *dm._parts(expert.w2)], **dargs,
                         output_shapes=[(n*k*d,)], output_dtypes=[mx.bfloat16])[0]
        common = down_shared(inputs=[sh, *dm._parts(shared.w2)], template=args[1:],
                             grid=(d // 8 * 64, 1, 1), threadgroup=(64, 1, 1),
                             output_shapes=[(n*d,)], output_dtypes=[mx.bfloat16])[0]
        mx.async_eval(ready, common)
        state.extend([local, ready, common])

    def ensure(flat, needed):
        return fill(bank, flat, needed, launch, mx.synchronize, reader, old)

    # Keep the loader's scoring, instrumentation, validation and public route.
    # Only the in-place write is specialized for this call on this bank.
    had_override = "_ensure_in_place" in vars(bank)
    bank._ensure_in_place = ensure
    try:
        local = bank.route(ids)
    finally:
        if had_override:
            bank._ensure_in_place = old
        else:
            del bank._ensure_in_place
    if not state:
        return local, None
    local, ready, common = state
    cold = up_cold(inputs=[local, *up_args], template=args, grid=(n*k*256, m//32, 1),
                   threadgroup=(256, 1, 1), output_shapes=[(n*k*m,)], output_dtypes=[mx.float32])[0]
    out = down_cold(inputs=[cold, local, *dm._parts(expert.w2), ready, common], **dargs,
                    output_shapes=[(n*d,)], output_dtypes=[mx.bfloat16])[0]
    return local, out.reshape(n, d)
