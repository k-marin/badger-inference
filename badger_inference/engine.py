"""Shared expert paging for stacked, affine MLX SwitchGLU weights."""

import importlib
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
        self.row_size = store.layouts[self.prefix][3]
        self.keys = KEYS
        self.cap = cap
        self.freq = np.zeros(self.count, dtype=np.float64)
        self.cache = OrderedDict()
        self.op = switch(self.store, self.prefix)

    def read(self, i):
        return tuple(self.store.tensor(self.prefix + k, i) for k in self.keys)

    def prepare(self, idx):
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
        rows = {i: self.cache.pop(i) for i in unique if i in self.cache}
        self.store.hits += len(rows)
        self.store.reads += len(unique) - len(rows)
        futures = {i: pool.submit(self.read, i) for i in unique if i not in rows}
        while len(self.cache) > max(0, self.cap - len(unique)):
            self.cache.popitem(last=False)
        for i, f in futures.items():
            rows[i] = f.result()
        # Retain frequent prompt experts; decode steps use recency.
        if len(ids) > 32:
            self.freq *= 0.8
            self.freq += np.bincount(ids, minlength=self.count) / len(ids)
            ranked = sorted(unique, key=self.freq.__getitem__)
        else:
            ranked = unique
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
        y = op(x, local)
        mx.eval(y)
        return y


def verify(store):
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
    page = Page(store, i, 8)
    count, dim, _, row = store.layouts[page.prefix]
    if psutil.virtual_memory().available < 12 * G + 2 * count * row:
        raise MemoryError("Not enough headroom to check a full expert bank")
    idx = mx.array(
        [
            [
                [i % count for i in (count - 1, 8, 1, 13, 99, 0, 202, 41)],
                [i % count for i in (2, 99, 1, 32, 25, 0, 8, 7)],
            ]
        ],
        mx.uint32,
    )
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
    count, _, _, row = next(iter(store.layouts.values()))
    store.budget = Budget(alias, gb, row, count, store.base, live)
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
