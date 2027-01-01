"""Shared expert paging for stacked, affine MLX SwitchGLU weights."""

import importlib
import os
import sys
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import psutil
from mlx_lm.models.switch_layers import SwitchGLU

from .adapters import vlm
from .budget import Budget, ResidentBudget
from .checkpoint import EXPERT, KEYS

G = 2**30
pool = ThreadPoolExecutor(6)


def check():
    if psutil.virtual_memory().available < 10 * G:
        raise MemoryError(
            "Less than 10 GiB available. Close other models or lower the RAM target."
        )


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def array(a):
    x = mx.array(a)
    return x.view(mx.bfloat16) if a.dtype == np.uint16 else x


def switch(store, prefix, resident=False):
    count, dim, inner, _ = store.layouts[prefix]
    if store.adapter.vlm:
        module = importlib.import_module(store.adapter.module)
        cfg = store.cfg.get("text_config", store.cfg)
        m = module.SwitchGLU(
            dim,
            inner,
            count if resident else 1,
            activation=module.LimitedSwiGLU(cfg["swiglu_limit"]),
        )
    else:
        m = SwitchGLU(dim, inner, count if resident else 1)

    def pred(path, module):
        return (
            store.quant(prefix + path)
            if path in ("up_proj", "gate_proj", "down_proj")
            else False
        )

    nn.quantize(m, class_predicate=pred)
    m.eval()
    return m


class Page:
    def __init__(self, store, i, cap):
        self.store = store
        self.layer = i
        self.prefix = store.prefixes[i]
        self.count = store.layouts[self.prefix][0]
        self.top_k = getattr(store, "top_k", 8)
        self.row_size = store.layouts[self.prefix][3]
        self.keys = KEYS
        self.cap = cap
        self.demand = 0
        self.freq = np.zeros(self.count, dtype=np.float64)
        self.cache = OrderedDict()
        self.decode_freq = np.zeros_like(self.freq)
        self.slots = None
        self.paired = False
        self.heat = np.zeros_like(self.freq) if getattr(store, "frequent", False) else None
        self.steps = 0
        if getattr(store, "metal_rows", False):
            from .slots import Slots

            prefix = self.prefix
            self.slots = Slots(store, prefix, lambda: switch(store, prefix), pool)
            self.cache = self.slots.cache
            self.paired = (
                store.paired
                and store.layouts[prefix][1:3] == (4096, 4096)
                and all(
                    store.quant(prefix + k) == dict(group_size=64, bits=2)
                    for k in ("up_proj", "gate_proj")
                )
            )
        else:
            self.op = switch(store, self.prefix)

    @property
    def capacity(self):
        return self.slots.capacity if self.slots else len(self.cache)

    def trim(self, cap, urgent=False):
        self.cap = cap
        if self.slots and self.capacity > cap:
            self.slots.resize(0 if urgent else max(0, cap - 3))
        while len(self.cache) > cap:
            self.cache.popitem(last=False)

    def read(self, i):
        return tuple(self.store.tensor(self.prefix + k, i) for k in self.keys)

    def stage(self, idx):
        if not self.slots or not self.slots.reader or not self.store.overlap:
            return None
        ids = list(dict.fromkeys(np.asarray(idx).reshape(-1).tolist()))
        size = self.row_size * len(ids)
        if (len(ids) <= self.cap or size > 4 * G
                or psutil.virtual_memory().available < 13 * G + size
                or mx.get_active_memory() + size + G > self.store.budget.gb * 10**9):
            return None
        self.store.stages += 1
        return self.slots.stage(ids)

    def prepare(self, idx, staged=None):
        if hasattr(self.store, "budget"):
            self.store.budget.layer = self.layer + 1
            self.store.budget.tick(mx.get_active_memory())
        check()
        if (
            getattr(self.store, "pulse", None)
            and time.monotonic() - getattr(self.store, "last", 0) > 5
        ):
            self.store.pulse()
            self.store.last = time.monotonic()
        ids = np.array(idx).reshape(-1)
        unique = list(dict.fromkeys(ids.tolist()))
        # Retain frequent prompt experts and track the decoded working set.
        verifying = getattr(self.store, "verifying", False)
        if len(ids) > 4 * self.top_k and not verifying:
            self.freq *= 0.8
            self.freq += np.bincount(ids, minlength=self.count) / len(ids)
            score = self.freq
            if self.slots:
                # Estimate the width of the working set from equal-length
                # slices of the first prompt, before seeing generated tokens.
                if not self.demand:
                    width = min(20 * self.top_k, len(ids))
                    groups = len(ids) // width
                    self.demand = sum(
                        len(set(part.tolist()))
                        for part in ids[:groups * width].reshape(groups, width)
                    ) / groups
                # Long editor headers can evict the experts needed by the
                # user question and generated code. Rank only for retention.
                score = self.freq / self.freq.sum()
                if len(ids) > 512:
                    score = score + np.bincount(ids[-512:], minlength=self.count) / 512
                if self.decode_freq.any():
                    score = score + 3 * self.decode_freq / self.decode_freq.sum()
            choices = unique
            if self.slots and len(unique) > self.cap and self.decode_freq.any():
                # A large prefill may omit experts used frequently in recent
                # answers. They are still eligible to keep in the cache.
                choices = list(dict.fromkeys([*self.cache, *unique]))
            ranked = sorted(choices, key=score.__getitem__)
        else:
            if self.slots and (len(ids) == self.top_k or verifying):
                self.decode_freq *= 0.97 ** (len(ids) / self.top_k)
                self.decode_freq += np.bincount(ids, minlength=self.count)
            ranked = unique
        if self.slots:
            forecast = False
            if getattr(self.store, "tracking", False):
                forecast = self.slots.predict(unique)
            compact = len(ids) > self.top_k and not verifying
            if self.heat is not None:
                # Count each row once per batch. Decay older requests more
                # strongly than adjacent decode steps. Break ties by recency.
                # Longer generations can shift domains. Shorten the history
                # when enough local evidence has accumulated.
                if compact:
                    self.steps = 0
                    self.heat *= 0.8
                else:
                    self.steps += 1
                    self.heat *= 0.96 if self.steps <= 24 else 0.93
                self.heat[unique] += 1
                if compact and len(unique) > self.cap:
                    choices = list(dict.fromkeys([*self.cache, *unique]))
                    rank = self.heat + 2 * score if len(ids) > 4 * self.top_k else self.heat
                    ranked = sorted(choices, key=rank.__getitem__)
            hits = sum(i in self.cache for i in unique)
            self.store.hits += hits
            self.store.reads += len(unique) - hits
            op, positions = self.slots.prepare(
                unique, ranked, self.cap, compact,
                priority=None if forecast else self.heat, staged=staged,
                preserve=bool(
                    getattr(self.store, "preserve", False) and self.slots.prior
                    and len(unique) * self.row_size <= G
                ),
            )
            lookup = np.zeros(self.count, dtype=np.uint32)
            lookup[unique] = positions
            return op, mx.array(lookup[ids]).reshape(idx.shape)
        rows = {i: self.cache.pop(i) for i in unique if i in self.cache}
        self.store.hits += len(rows)
        self.store.reads += len(unique) - len(rows)
        futures = {i: pool.submit(self.read, i) for i in unique if i not in rows}
        while len(self.cache) > max(0, self.cap - len(unique)):
            self.cache.popitem(last=False)
        for i, f in futures.items():
            rows[i] = f.result()
        for i in ranked[-self.cap :] if self.cap else ():
            self.cache[i] = rows[i]
        lookup = np.zeros(self.count, dtype=np.uint32)
        lookup[unique] = np.arange(len(unique), dtype=np.uint32)
        local = mx.array(lookup[ids]).reshape(idx.shape)
        weights = [
            (k, array(np.stack([rows[i][j] for i in unique]))) for j, k in enumerate(self.keys)
        ]
        op = self.op
        op.load_weights(weights, strict=False)
        self.op = switch(self.store, self.prefix)
        return op, local

    def __call__(self, x, idx):
        op, local = self.prepare(idx)
        if (self.paired and getattr(self.store, "muse_m5", False)
                and getattr(self.store, "verifying", False) and 2 <= idx.shape[1] <= 7):
            from .adapters.muse_metal import grouped
            y = grouped(op, x, local)
        elif self.paired and idx.shape == (1, 1, 8) and x.shape == (1, 1, 4096):
            from .adapters.muse_metal import project
            up, gate = project(op, x, local)
            y = op.down_proj(op.activation(up, gate), local).squeeze(-2)
        else:
            y = op(x, local)
        if (self.slots and self.store.ahead and self.store.family != "muse_spark"
                and getattr(self.store, "tracking", False) and idx.size == self.top_k
                and self.slots.prior and self.layer + 1 < len(self.store.budget.pages)):
            # Use a matching prior trace as a hint only. The next router
            # still selects all real IDs before it can consume the row.
            self.store.ahead.predict(self.store.budget.pages[self.layer + 1].slots)
        if self.slots and self.store.pipeline and idx.size <= 7 * self.top_k:
            mx.async_eval(y)
        else:
            mx.eval(y)
        return y


def metal_rows(store, *, probe=False):
    from .optimization import enabled, select

    policy = getattr(store, "policy", None)
    if policy is None and enabled("BADGER_METAL_ROWS", store.family == "muse_spark"):
        if store.family != "muse_spark":
            raise ValueError("Use --optimize auto to enable compatible non-Muse Metal slots")
        policy = select(store, "hybrid", "auto", getattr(store, "draft", 0))
    cfg = store.cfg.get("text_config", store.cfg)
    store.top_k = policy.k if policy else cfg.get("num_experts_per_tok", 8)
    if type(store.top_k) is not int or not 1 <= store.top_k <= next(iter(store.layouts.values()))[0]:
        raise ValueError("Invalid number of routed experts")
    store.metal_rows = bool(policy and policy.slots and mx.metal.is_available())
    store.paired = store.pipeline = store.history_enabled = False
    store.ahead = store.reader = None
    if not store.metal_rows:
        if policy and policy.slots:
            log("Metal unavailable. Falling back to NumPy paging.")
        return

    import fcntl
    from .muse_io import Lookahead, load_reader
    from .optimization import tune_io

    store.reader = load_reader() if policy.reader else None
    if store.reader and probe and hasattr(store, "policy"):
        tune_io(store, store.reader, log)
    if store.reader and policy.prefetch:
        width = int(os.getenv("BADGER_MUSE_PREFETCH_ROWS", "1")) if store.family == "muse_spark" else 1
        store.ahead = Lookahead(pool, store.reader, width)
    store.gather = policy.gather
    store.paired = policy.paired
    if store.paired and os.getenv("BADGER_MUSE_M5") == "1":
        if ("M5" not in mx.device_info()["device_name"] or
                not all(store.quant(p + "down_proj") == dict(group_size=64, bits=2)
                        for p in store.prefixes)):
            raise ValueError("Grouped Muse tensors require M5 and uniform affine Q2")
        store.muse_m5 = True
    store.pipeline = policy.pipeline
    store.adaptive = policy.adaptive
    store.frequent = policy.frequency
    store.overlap = policy.overlap and bool(store.reader)
    store.stages = 0
    store.history_enabled = policy.history
    log(f"Native reads {bool(store.reader)}, lookahead {bool(store.ahead)}, "
        f"paired Q2 {store.paired}, pipeline {store.pipeline}, "
        f"frequency {store.frequent}, prefill overlap {store.overlap}")
    for file in store.files.values():
        fcntl.fcntl(file.fileno(), fcntl.F_NOCACHE, 1)


def verify(store):
    metal_rows(store)
    seen = set()
    for i, prefix in enumerate(store.prefixes):
        signature = tuple(
            tuple(sorted(store.quant(prefix + k + "_proj").items()))
            for k in ("gate", "up", "down")
        )
        if signature not in seen:
            seen.add(signature)
            log("Checking", prefix)
            verify_bank(store, i)


def verify_bank(store, i):
    k = store.top_k
    page = Page(store, i, k)
    count, dim, _, row = store.layouts[page.prefix]
    if psutil.virtual_memory().available < 12 * G + 2 * count * row:
        raise MemoryError("Not enough headroom to check a full expert bank")
    idx = mx.array([[[j % count for j in range(start, start + k)]
                     for start in (count - 1, k // 2)]], mx.uint32)
    x = mx.random.normal((1, 2, dim)).astype(mx.bfloat16)
    full = switch(store, page.prefix, resident=True)
    full.load_weights(
        [(k, array(store.tensor(page.prefix + k))) for k in page.keys], strict=True
    )
    ref = full(x, idx)
    mx.eval(ref)
    for _ in range(2):
        err = mx.max(mx.abs(ref - page(x, idx))).item()
        log("Expert reference max error", err, "cache hits", store.hits)
        if err != 0:
            raise ValueError("Expert mismatch")
    if page.slots:
        # Cover direct hits, replacement, compaction, pressure release
        # and a new allocation. Verify each against the original bank.
        single = x[:, :1]
        for cap, start in ((2*k, 1), (2*k, k), (2*k, 1), (k, 2*k+2), (0, 6), (3*k, 1)):
            page.trim(min(count, cap))
            index = mx.array([[[j % count for j in range(start, start + k)]]], mx.uint32)
            expected = full(single, index)
            actual = page(single, index)
            if mx.max(mx.abs(expected - actual)).item() != 0:
                raise ValueError("Expert slot mismatch")
        log("Expert slot replacement and resize passed")


def load(store, alias, plan, live):
    gb = plan.gb
    cfg = store.cfg
    module = importlib.import_module(store.adapter.module)
    if psutil.virtual_memory().available < (
        plan.resident if plan.mode == "resident" else plan.hybrid
    ):
        raise MemoryError("Available RAM dropped since planning. Retry after freeing memory.")
    if plan.mode == "resident" and mx.metal.is_available():
        # Process-local only. Keep weights available to Metal within its recommended limit.
        limit = min(plan.resident, mx.device_info()["max_recommended_working_set_size"])
        mx.set_wired_limit(limit)
        log(f"MLX wired limit {limit / 1e9:.2f} GB")
    mx.set_cache_limit(512 * 1024**2)
    m = (
        vlm.build(module, store)
        if store.adapter.vlm
        else module.Model(module.ModelArgs.from_dict(cfg))
    )
    # Remove lazy expert initializers before quantization or evaluation.
    slots = []
    for i, p in enumerate(store.prefixes):
        _, _, num, component, _, _ = p.split(".")
        parent = getattr(m.model.layers[int(num)], component)
        if store.family != "muse_spark" and not isinstance(
            getattr(parent, "switch_mlp", None),
            module.SwitchGLU if store.adapter.vlm else SwitchGLU,
        ):
            raise ValueError("Native layer needs a compatible SwitchGLU")
        parent.switch_mlp = None
        slots.append(parent)
    for layer in m.model.layers:
        for name in ("mlp", "block_sparse_moe", "ffn"):
            if getattr(getattr(layer, name, None), "switch_mlp", None) is not None:
                raise ValueError("Missing expert bank in checkpoint")

    def pred(path, layer):
        paths = vlm.sources(store, path)
        if not any(k + ".scales" in store.index for k in paths):
            return False
        q = store.quant(paths[0])
        if any(k + ".scales" not in store.index or store.quant(k) != q for k in paths):
            raise ValueError(f"Incompatible fused quantization at {path}")
        return q

    if store.family == "muse_spark" and len(slots) != len(m.model.layers):
        raise ValueError("Missing Muse expert bank")
    nn.quantize(m, class_predicate=pred)
    weights = []
    for k in store.index:
        if not EXPERT.match(k):
            check()
            weights.append((k, array(store.tensor(k))))
    if store.family == "glm5_next":
        weights = vlm.fuse(m, weights)
    m.load_weights(weights, strict=True)
    m.eval()
    mx.eval(m.parameters())
    if plan.mode == "resident":
        for parent, prefix in zip(slots, store.prefixes):
            check()
            op = switch(store, prefix, resident=True)
            op.load_weights([(k, array(store.tensor(prefix + k))) for k in KEYS], strict=True)
            mx.eval(op.parameters())
            parent.switch_mlp = op
        m.eval()
        store.budget = ResidentBudget(alias, gb, store.total, live)
        store.budget.tick()
        log("Loaded all", len(slots), "expert banks in resident mode")
        return m
    metal_rows(store, probe=True)
    if store.metal_rows:
        limit = min(int(gb * 1e9), mx.device_info()["max_recommended_working_set_size"])
        mx.set_wired_limit(limit)
        log(f"Metal row cache, wired limit {limit / 1e9:.2f} GB")
    count, _, _, row = next(iter(store.layouts.values()))
    if store.family == "muse_spark" and os.getenv("BADGER_MUSE_GLIMMER"):
        from .muse_neural import load as load_glimmer
        if not store.draft or gb < 80:
            raise ValueError("Glimmer needs Muse drafting and at least an 80 GB target")
        store.glimmer = load_glimmer(os.environ["BADGER_MUSE_GLIMMER"], store.root, log)
    store.budget = Budget(alias, gb, row, count, store.base, live)
    store.budget.metal_rows = store.metal_rows
    store.budget.top_k = store.top_k
    if store.metal_rows and hasattr(store, "policy"):
        store.budget.staging_bytes = 2 * max(n * size for n, _, _, size in store.layouts.values())
    store.budget.adaptive = (
        store.metal_rows and getattr(store, "adaptive", False)
        and len({v[3] for v in store.layouts.values()}) == 1
    )
    for i, parent in enumerate(slots):
        parent.switch_mlp = Page(store, i, 0)
        store.budget.pages.append(parent.switch_mlp)
    store.budget.tick(mx.get_active_memory(), True)
    log(
        "Loaded base weights",
        round(store.base / 1e9, 2),
        "GB. Expert limit/layer",
        store.budget.pages[0].cap,
    )
    return m
