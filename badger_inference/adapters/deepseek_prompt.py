"""Process sorted prompt misses in two temporary buffers shared by all layers."""

from contextlib import contextmanager
import os


def groups(flat, slots, capacity):
    """Return row positions and local indices, preserving every route once."""
    import numpy as np

    ids, inv = np.unique(flat, return_inverse=True)
    inv = inv.reshape(-1)
    local = np.array([slots.get(i, -1) for i in ids], dtype=np.int32)
    hot = local[inv]
    pos = np.flatnonzero(hot >= 0)
    if pos.size:
        yield pos, hot[pos], []
    missing = np.flatnonzero(local < 0)
    for start in range(0, missing.size, capacity):
        batch = missing[start:start+capacity]
        # Input is sorted by expert. Map the selected rows into one scratch half.
        ordinal = np.full(ids.size, -1, dtype=np.int32)
        ordinal[batch] = np.arange(batch.size)
        rows = ordinal[inv]
        pos = np.flatnonzero(rows >= 0)
        yield pos, rows[pos], ids[batch].tolist()


def staged(mx, bank, spare, reader, x, indices, weights, input_quantized):
    import numpy as np
    from badger_inference.adapters.deepseek_overlap import spans
    from badger_inference.muse_io import read_rows

    flat = np.asarray(indices.reshape(-1).tolist(), dtype=np.int32)
    width = spare.capacity // 2
    views = [spare._views[proj][field][2] for proj, field, _ in bank._badger_layout]
    specs, _ = spans(bank)
    if not spare._views_current():
        raise RuntimeError("DeepSeek temporary slot storage changed")
    positions, outputs = [], []
    source = x.reshape(-1, 1, x.shape[-1])
    scores = None if weights is None else weights.reshape(-1)
    half = 0
    try:
        for pos, local, missing in groups(flat, bank.slot_of, width):
            if missing:
                offset = half * width
                jobs = [(e, offset+i) for i, e in enumerate(missing)]
                for i in range(0, len(jobs), 24):
                    read_rows(reader, specs, views, jobs[i:i+24])
                local += offset
                half ^= 1
                bank.misses += len(jobs)
                bank.fetched_bytes += bank.expert_bytes * len(jobs)
                expert = spare.expert
            else:
                bank.hits += len(np.unique(local))
                expert = bank.expert
            # The next read may overlap this output. Before reusing either
            # half, wait for the projection that previously referenced it.
            if outputs:
                mx.eval(outputs[-1])
            order = np.argsort(local, kind="stable")
            selected = pos[order]
            positions.append(selected)
            take = mx.array(selected.astype(np.int32))
            out = expert(source[take], mx.array(local[order]),
                         None if scores is None else scores[take],
                         sorted_indices=True, input_quantized=input_quantized)
            mx.async_eval(out)
            outputs.append(out)
        mx.eval(outputs[-1])
    except BaseException:
        mx.synchronize()
        raise
    back = np.argsort(np.concatenate(positions)).astype(np.int32)
    return [mx.concatenate(outputs, axis=0)[mx.array(back)]]


@contextmanager
def temporary_slots(mx, model, store, length):
    """Keep the scratch allocation out of the wide initial prefill."""
    if not 32 <= length <= 4096 or os.getenv("BADGER_DEEPSEEK_STAGE", "0") != "1":
        yield
        return
    from badger_inference.adapters.deepseek_overlap import spans
    from badger_inference.muse_io import load_reader
    from omlx.patches.deepseek_v41 import language, moe_offload

    reader = load_reader()
    targets = []
    if reader is not None:
        for layer in model.layers:
            module = layer.ffn.experts
            bank = module.slots
            if (getattr(bank, "_badger_prefilling", False) and not bank._ahead
                    and hasattr(module, "_sorted")
                    and bank._views_current() and spans(bank) is not None):
                targets.append(module)
    if not targets:
        yield
        return
    b = targets[0].slots
    # Use a single temporary bank across the tower. Keep headroom for the
    # editor suffix itself, and avoid using a large temporary on smaller Macs.
    limit = getattr(store.budget, "gb", 0) * 10**9
    # A 2K suffix adds <4.1 GB including the staging bank on this model.
    reserve = 4500000000 if length <= 2304 and hasattr(store, "decode_slots") else 6*10**9
    if (not 2 <= b.plan.capacity <= 128 or
            mx.get_active_memory() + b.plan.capacity*b.expert_bytes + reserve > limit):
        yield
        return
    spare = moe_offload._ExpertSlots(language.Expert(model._config), b.plan, b.prefix)
    if not spare._views_current():
        yield
        return
    changed = []

    def bind(bank):
        def forward(x, indices, weights, input_quantized):
            return staged(mx, bank, spare, reader, x, indices, weights, input_quantized)
        return forward

    try:
        for module in targets:
            changed.append((module, vars(module).get("_sorted")))
            object.__setattr__(module, "_sorted", bind(module.slots))
        yield
    finally:
        for module, old in changed:
            if old is None:
                object.__delattr__(module, "_sorted")
            else:
                object.__setattr__(module, "_sorted", old)

