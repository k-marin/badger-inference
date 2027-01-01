"""Inkling Small REAP25. Keep checkpoint weights quantized, page routed experts only."""
from collections import OrderedDict
import json
import time

from ..checkpoint import KEYS


def capacity(store, plan):
    count, _, _, size = next(iter(store.layouts.values()))
    if plan.mode == "resident":
        return count
    # Keep the planner's KV, scratch and staging reserve out of the slot pool.
    n = (plan.usable - plan.hybrid) // (len(store.layouts) * size)
    if n < 6:
        raise MemoryError("Not enough room for six Inkling expert slots per layer")
    return min(count, n)


def tower(store):
    import mlx.core as mx
    import mlx.nn as nn

    from mlx_vlm.models.inkling import Model, ModelConfig

    mx.set_cache_limit(512 * 2**20)
    model = Model(ModelConfig.from_dict(store.cfg))
    lm = model.language_model
    raw = {}
    for file in store.files:
        raw.update({k: v for k, v in mx.load(str(store.root / file)).items()
                    if k.startswith("model.llm.")})
    if hasattr(model, "_ATTN"):
        # Upstream maps the training names as unquantized weights. Keep the
        # packed scales and biases distinct before its row-wise QKVR fusion.
        for key in list(raw):
            stem, leaf = key.rsplit(".", 1)
            if stem in ("model.llm.embed", "model.llm.unembed"):
                dest = "model.embed_tokens" if stem.endswith(".embed") else "lm_head"
                raw[f"language_model.{dest}.{leaf}"] = raw.pop(key)
            elif ".attn." in stem:
                prefix, name = stem.rsplit(".attn.", 1)
                if name in model._ATTN:
                    raw[f"{prefix}.attn.{model._ATTN[name]}.{leaf}"] = raw.pop(key)
    weights = {k.removeprefix("language_model."): v
               for k, v in model.sanitize(raw).items() if k.startswith("language_model.")}
    nn.quantize(lm, group_size=64, bits=4, class_predicate=lambda path, mod:
                hasattr(mod, "to_quantized") and path + ".scales" in weights)
    lm.load_weights(list(weights.items()), strict=True)
    lm.eval()
    return lm


def wrap(store, prefix, glu, slots, reader):
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np
    from ..muse_io import read_rows
    from ..slots import Bank, fill

    specs = [store.index[prefix + k] for k in KEYS]
    if not glu.scales_trivial() or glu.down_proj.bits != 4:
        raise ValueError("Unsupported Inkling projection scales or bit width")
    for key, spec in zip(KEYS, specs):
        proj, leaf = key.split(".")
        v = getattr(getattr(glu, proj), leaf)
        if v.shape != spec[-1] or v.nbytes != spec[2]:
            raise ValueError("Expert layout changed during conversion: " + prefix + key)
    bank = Bank(specs, slots, glu)
    cache = OrderedDict()

    def remap(idx):
        ids = idx.reshape(-1).tolist()
        needed = set(ids)
        if len(needed) > slots:
            raise ValueError("Expert batch too large")
        jobs = []
        new = cache.copy()
        for i in needed:
            if i in new:
                new.move_to_end(i)
            else:
                slot = len(new) if len(new) < slots else new.pop(next(k for k in new if k not in needed))
                new[i] = slot
                jobs.append((i, slot))
        if jobs:
            mx.synchronize()
            cache.clear()  # A failed partial read must invalidate the old mapping.
            if reader:
                for j in range(0, len(jobs), 24):
                    read_rows(reader, specs, bank.views, jobs[j:j + 24])
            else:
                for src, dst in jobs:
                    for (fd, start, size, _, shape), view in zip(specs, bank.views):
                        row = size // shape[0]
                        fill(view[dst], fd, start + src * row, row)
        cache.update(new)
        for i in needed:
            cache.move_to_end(i)
        store.reads += len(jobs)
        store.hits += len(needed) - len(jobs)
        return mx.array([new[i] for i in ids], dtype=idx.dtype).reshape(idx.shape)

    class Paged(nn.Module):
        # The vendor's 4-bit fused down path takes global IDs directly.
        # Route through __call__ so slot translation happens first.
        down_proj = None

        def __call__(self, x, indices):
            if indices.size <= slots:
                return glu(x, remap(indices))
            flat = np.asarray(indices).reshape(-1)
            if len(np.unique(flat)) <= slots:
                return glu(x, remap(indices))
            hits = np.isin(flat, list(cache))
            order = np.argsort(flat.astype(np.int32) + 192 * (~hits), kind="stable")
            ids = flat[order]
            bounds = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
            parts = []
            for i in range(0, len(bounds), slots):
                lo = bounds[i]
                hi = bounds[i + slots] if i + slots < len(bounds) else len(ids)
                sel = mx.array((order[lo:hi] // indices.shape[-1]).astype(np.uint32))
                local = remap(mx.array(ids[lo:hi, None], dtype=indices.dtype))
                y = glu(x[sel], local)
                mx.eval(y)  # Complete all reads before reusing slots.
                parts.append(y.reshape(-1, x.shape[-1]))
            inverse = mx.array(np.argsort(order).astype(np.uint32))
            return mx.concatenate(parts)[inverse].reshape(*indices.shape, x.shape[-1])

    return Paged()


def verify(store):
    import mlx.core as mx
    from ..muse_io import load_reader

    lm = tower(store)
    for layer in (2, 41):
        glu = lm.layers[layer].mlp.switch_mlp
        x = mx.random.normal((32, 4096)).astype(mx.bfloat16)
        ids = mx.arange(192, dtype=mx.uint32).reshape(32, 6)
        ref = glu(x, ids)
        mx.eval(ref)
        paged = wrap(store, store.prefixes[layer - 2], glu, 64, load_reader())
        for rows in (32, 1, 1):
            diff = mx.max(mx.abs(ref[:rows] - paged(x[:rows], ids[:rows]))).item()
            print("Inkling layer", layer, "rows", rows, "max error", diff)
            if not diff <= 0.005:
                raise ValueError("Expert parity failed")


TEXT = "<|content_text|>"
CALL = "<|content_invoke_tool_json|>"
END = "<|end_message|>"
MODEL = "<|message_model|>"


def parse(raw, tools):
    """Only complete, declared, schema-valid native tool blocks become calls."""
    from .protocol import validated

    text, calls = [], []
    for block in raw.split(MODEL):
        if block.startswith(TEXT):
            text.append(block[len(TEXT):].split("<|", 1)[0].rstrip("\ufffd"))
    for block in raw.split(MODEL):
        head, marker, payload = block.partition(CALL)
        if not marker or "<|" in head or END not in payload:
            continue
        obj = json.loads(payload.split(END, 1)[0])
        if not isinstance(obj, dict):
            raise ValueError("Expected Inkling tool object")
        name, args = obj.get("name"), obj.get("args")
        if name not in tools or name != head.strip() or not isinstance(args, dict):
            raise ValueError("Invalid or unadvertised Inkling tool")
        calls.append(validated(name, args, tools[name]["parameters"]))
    return "".join(text), calls


class Inkling:
    def __init__(self, store, alias, plan, batch, live):
        import mlx.core as mx
        from transformers import PreTrainedTokenizerFast
        from ..budget import ResidentBudget
        from ..muse_io import load_reader

        self.store, self.batch = store, batch
        self.prefix = ([], None)
        self.tok = PreTrainedTokenizerFast(
            tokenizer_file=str(store.root / "tokenizer.json"),
            chat_template=(store.root / "chat_template.jinja").read_text(),
        )
        self.lm = tower(store)
        slots = capacity(store, plan)
        size = store.total
        if plan.mode == "hybrid":
            mx.set_wired_limit(min(plan.usable, mx.device_info()["max_recommended_working_set_size"]))
            reader = load_reader()
            for i, prefix in enumerate(store.prefixes, 2):
                mlp = self.lm.layers[i].mlp
                mlp.switch_mlp = wrap(store, prefix, mlp.switch_mlp, slots, reader)
            size = store.base + sum(layout[-1] * slots for layout in store.layouts.values())
        mx.eval(self.lm.parameters())
        store.budget = ResidentBudget(alias, plan.gb, size, live)
        if plan.mode == "hybrid":
            store.budget.mode = "inkling-hybrid"
        store.budget.tick()

    def prepare(self, body):
        from .protocol import normalize

        messages, choice, tools = normalize(body)
        for msg in messages:
            if msg.get("tool_calls") and not msg["content"]:
                msg["content"] = None
        specs = [dict(type="function", function=f) for f in tools.values()]
        rendered = self.tok.apply_chat_template(
            messages, tools=specs or None, add_generation_prompt=True,
            reasoning_effort="none", tokenize=False,
        )
        ids = self.tok.encode(rendered, add_special_tokens=False)
        return ids, (choice, body.get("parallel_tool_calls", True)), tools

    def generate(self, ids, limit, tools, options, meter):
        import mlx.core as mx
        from ..engine import log

        start = time.monotonic()
        store = self.store
        old, cache = self.prefix
        self.prefix = ([], None)
        if not old or len(old) >= len(ids) or ids[:len(old)] != old:
            cache = self.lm.make_cache()
            old = []
        log("Inkling prompt", len(ids), "reused", len(old), "tools", len(tools))
        if meter:
            meter.begin(start, len(ids))
            meter.current["cached"] = len(old)
        failed = True
        try:
            store.budget.phase = "prefill"
            store.budget.tick()
            for off in range(len(old), len(ids), self.batch):
                h = self.lm.model(mx.array([ids[off:off + self.batch]]), cache=cache)
                mx.eval(h)
                if getattr(store, "pulse", None):
                    store.pulse()
                log("Inkling prefill", min(off + self.batch, len(ids)), "/", len(ids))
            logits = self.lm._logits_from_norm(h[:, -1:, :])
            out, sent = [], ""
            store.budget.phase = "generating"
            store.budget.tick()
            for i in range(limit):
                v = mx.argmax(logits[0, -1]).item()
                if v == store.cfg["eos_token_id"]:
                    break
                out.append(v)
                if meter:
                    meter.token(len(out), time.monotonic())
                raw = self.tok.decode(out, skip_special_tokens=False,
                                      clean_up_tokenization_spaces=False)
                if raw.startswith(TEXT) and END not in raw:
                    text = raw[len(TEXT):].split("<|", 1)[0].rstrip("\ufffd")
                    if text.startswith(sent) and len(text) > len(sent):
                        yield text[len(sent):]
                        sent = text
                if i + 1 < limit:
                    logits = self.lm(mx.array([[v]]), cache=cache).logits
            if not out:
                raise ValueError("Inkling returned an empty response")
            self.prefix = (ids + (out[:-1] if len(out) == limit else out), cache)
            text, calls = parse(raw, tools)
            if options[0] == "required" and not calls:
                raise ValueError("Inkling did not produce a complete required tool call")
            if len(calls) > 1 and options[1] is False:
                raise ValueError("Parallel tool calls disabled")
            if text[len(sent):]:
                yield text[len(sent):]
            for call in calls:
                log("Inkling validated tool call", call["function"]["name"])
                yield call
            if not calls and len(out) == limit:
                yield None
            elif not calls and not text:
                raise ValueError("No complete Inkling response")
            failed = False
        finally:
            if failed:
                self.prefix = ([], None)
            if meter:
                meter.finish(time.monotonic(), failed)
            store.budget.phase = "idle"
            store.budget.tick()
            log("Inkling elapsed", round(time.monotonic() - start, 2),
                "s, peak GiB", round(mx.get_peak_memory() / 2**30, 2))

