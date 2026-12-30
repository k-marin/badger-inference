"""Bridge converted DeepSeek V4.1 checkpoints to oMLX's bounded expert loader.

Keep discovery and planning header-only. The runtime comes from the installed
application, never the checkpoint. The editor uses the native DSML protocol.
"""
import os
import sys
import time
from pathlib import Path

import psutil

from ..budget import GB, PROC, status_file
from ..config import save

RESOURCES = Path("/Applications/oMLX.app/Contents/Resources")
RESERVE = 12 * GB


def validate(store):
    cfg = store.cfg
    spec = cfg.get("omlx_deepseek_v41", {})
    if spec.get("version") != 1 or not spec.get("engram_in_index"):
        raise ValueError("Expected oMLX V4.1 version 1 with indexed Engram tables")
    if not (store.root / "model.safetensors.index.json").is_file():
        raise ValueError("Missing V4.1 shard index")
    if not (store.root / "tokenizer.json").is_file():
        raise ValueError("Missing tokenizer.json")
    text = cfg["text_config"]
    n = text["n_routed_experts"]
    dim, inner = text["hidden_size"], text["moe_intermediate_size"]
    if min(n, dim, inner, text["num_hidden_layers"]) < 1 or dim % 32 or inner % 32:
        raise ValueError("Invalid expert geometry")
    if not 1 <= text["num_experts_per_tok"] <= n:
        raise ValueError("Invalid number of routed experts")
    mapping = store.index

    def tensor(key, dtype, shape):
        element = {"F8_E4M3": 1, "F8_E8M0": 1, "U8": 1, "U32": 4}[dtype]
        size = element
        for axis in shape:
            size *= axis
        if key not in mapping or mapping[key][2:] != (size, dtype, shape):
            raise ValueError("Unexpected V4.1 tensor " + key)
        return size

    layers = text["engram_layer_ids"]
    tables = spec.get("engram_tables", {})
    if not layers or len(layers) != len(set(layers)) or len(layers) != len(tables):
        raise ValueError("Engram table count mismatch")
    width = text["engram_head_dim"]
    store.engram_bytes = 0
    for idx, rows in zip(layers, text["engram_num_embeddings"], strict=True):
        prefix = f"language_model.layers.{idx}.engram.embed"
        desc = tables[prefix]
        if desc["mode"] != "mxfp8" or desc["group_size"] != 32 or width % 32:
            raise ValueError("Expected MXFP8 Engram with group size 32")
        for field, suffix, dt, cols in (
            ("weight", ".weight", "F8_E4M3", width),
            ("scale", ".scales", "F8_E8M0", width // 32),
        ):
            key = prefix + suffix
            source = store.files.get(desc[field + "_file"])
            if (source is None or desc[field + "_key"] != key or key not in mapping
                    or source.fileno() != mapping[key][0]):
                raise ValueError("Engram table must reference its indexed shard")
            store.engram_bytes += tensor(key, dt, (rows, cols))

    store.layouts = {}
    for layer in range(text["num_hidden_layers"]):
        prefix = f"language_model.layers.{layer}.ffn.experts"
        size = 0
        for part, out, inp in (("w1", inner, dim), ("w3", inner, dim), ("w2", dim, inner)):
            key = prefix + "." + part
            q = spec["quantized_modules"][key]
            if (q["mode"], q["bits"], q.get("group_size", 32)) != ("mxfp4", 4, 32):
                raise ValueError("Expected MXFP4 expert projection " + key)
            size += tensor(key + ".weight", "U32", (n, out, inp // 8))
            size += tensor(key + ".scales", "U8", (n, out, inp // 32))
        store.layouts[prefix] = (n, dim, inner, size // n)
    store.prefixes = list(store.layouts)
    store.mtp_bytes = sum(v[2] for k, v in mapping.items() if k.startswith("language_model.mtp."))
    store.total = store.indexed_bytes - store.engram_bytes - store.mtp_bytes
    store.base = store.total - sum(v[0] * v[3] for v in store.layouts.values())
    if store.base <= 0:
        raise ValueError("Incomplete V4.1 base")
    return store


def check_depth(store, depth):
    from .deepseek_dspark import MAX_DEPTH

    text = store.cfg["text_config"]
    if type(depth) is not int or not 0 <= depth <= MAX_DEPTH:
        raise ValueError("DeepSeek V4.1 --mtp-depth must be 0..5")
    if depth and (not store.mtp_bytes or text.get("dspark_block_size", 0) < depth
                  or not text.get("dspark_target_layer_ids")):
        raise ValueError("DeepSeek DSpark draft stages missing or requested depth unsupported")


def placement(store, requested, gb, usable):
    from ..planning import Plan

    if requested == "resident":
        raise ValueError("V4.1 Engram and expert offload use --mode auto or hybrid")
    k = store.cfg["text_config"]["num_experts_per_tok"]
    floor = sum(v[3] for v in store.layouts.values()) * k
    depth = getattr(store, "mtp_depth", 0)
    extra = store.mtp_bytes if depth else 0
    draft = f"DSpark depth {depth} ({extra / GB:.2f} GB)" if depth else "MTP off"
    minimum = (store.base + extra + floor) * 105 // 100 + RESERVE
    if usable < minimum:
        raise MemoryError(f"V4.1 needs at least {minimum / GB:.2f} GB available")
    return Plan("hybrid", gb, store.indexed_bytes + RESERVE, minimum, usable,
                f"oMLX V4.1, {store.engram_bytes / GB:.2f} GB Engram mapped on SSD, "
                f"{(usable - RESERVE) / GB:.2f} GB admission budget, {draft}")


def runtime():
    if RESOURCES.is_dir() and str(RESOURCES) not in sys.path:
        sys.path.insert(0, str(RESOURCES))
    from omlx.patches.deepseek_v41 import loading, moe_offload
    from omlx.patches.mlx_lm_mtp import is_mtp_active

    if is_mtp_active():
        raise ValueError("Badger must own the oMLX MTP construction flag during loading")
    return loading, moe_offload


def verify(store):
    """Compare real decoded loader slices to direct reads from the validated index."""
    import numpy as np

    _, offload = runtime()
    plan = offload._plan(store.root, 0.1)
    try:
        for prefix in (store.prefixes[0], store.prefixes[-1]):
            expert = store.layouts[prefix][0] - 1
            for proj in ("w1", "w3", "w2"):
                actual = plan.fetch(prefix, proj, expert)
                for field in ("weight", "scales"):
                    key = f"{prefix}.{proj}.{field}"
                    if not np.array_equal(np.asarray(actual[field]), store.tensor(key, expert)):
                        raise ValueError("Offloaded expert mismatch: " + key)
        print("V4.1 first and last bank MXFP4 weights and scales match direct reads")
    finally:
        plan.close()


class ExpertProfile:
    """Measure the synchronous bank separately from route-ID materialization.

    The server processes one request at a time. Sample cumulatively so a
    speculative block contributes once even if it yields several tokens.
    """

    def __init__(self, banks):
        self.banks = banks
        path = os.getenv("BADGER_DEEPSEEK_ROUTE_TRACE")
        if path:
            # Explicit local diagnostic only. Never append to a prior trace.
            sink = os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w")
            for layer, bank in enumerate(banks):
                bank._route_trace = (sink, layer)
        self.route_seconds = self.bank_seconds = 0.0
        self.phases = [0.0] * 4 + [0, 0]
        # Diagnostic only. A sampled fence changes CPU/GPU scheduling.
        self.gaps = [] if os.getenv("BADGER_DEEPSEEK_GPU_PROBE") == "1" else None
        for bank in banks:
            bank._badger_phases = self.phases
            if self.gaps is not None:
                bank._badger_gaps = self.gaps
            bank.route = self._timed(bank.route, "route_seconds")
            bank.ensure_ids = self._timed(bank.ensure_ids, "bank_seconds")

    def _timed(self, fn, field):
        def measured(*args, **kwargs):
            before = time.perf_counter()
            result = fn(*args, **kwargs)
            setattr(self, field, getattr(self, field) + (time.perf_counter() - before))
            return result
        return measured

    def sample(self):
        # Avoid the one-second reporting lag in Budget.tick. No GPU fences.
        return (time.monotonic(), sum(b.misses for b in self.banks),
                sum(b.hits for b in self.banks), self.bank_seconds, self.route_seconds, *self.phases)


class Budget:
    # Slots are allocated by the vendor at startup, populated on demand.
    mode = "deepseek_v41"

    def __init__(self, store, alias, gb, live):
        self.store, self.alias, self.gb, self.live = store, alias, gb, live
        self.phase = "idle"
        self.last = 0

    def tick(self, active=None, force=False):
        now = time.monotonic()
        if not force and now - self.last < 1:
            return
        self.last = now
        slots = self.store.vendor._moe_offload_slots
        self.store.hits = sum(bank.hits for bank in slots)
        self.store.reads = sum(bank.misses for bank in slots)
        if self.live:
            save(status_file(self.alias), dict(
                started=PROC.create_time(), pid=os.getpid(), mode=self.mode,
                target=self.gb, phase=self.phase,
                cap=sum(b.capacity for b in slots) // len(slots),
                cap_min=min(b.capacity for b in slots), cap_max=max(b.capacity for b in slots),
                count=slots[0].plan.count, layers=len(slots),
                cached=sum(len(b.slot_of) * b.expert_bytes for b in slots),
                allocated=sum(b.capacity * b.expert_bytes for b in slots),
                mapped=self.store.engram_bytes, hits=self.store.hits, reads=self.store.reads,
            ))


def fit_budget(available, width):
    # The 20K editor prefill reached 13.49 GB above the active allocation.
    # Retain additional slack for wider prompts before growing empty banks.
    return available - (15 * GB if width > 16384 else RESERVE)


def load(store, alias, plan, live):
    import mlx.core as mx

    loading, offload = runtime()
    available = min(plan.usable, psutil.virtual_memory().available)
    budget = available - RESERVE
    depth = getattr(store, "mtp_depth", 0)
    check_depth(store, depth)
    forecast = os.getenv("BADGER_DEEPSEEK_NEXT_ROUTER", "off")
    direct = os.getenv("BADGER_DEEPSEEK_ZERO_COPY", "0")
    if direct not in ("0", "1"):
        raise ValueError("BADGER_DEEPSEEK_ZERO_COPY must be 0 or 1")
    if direct == "1" and (not depth or os.getenv("BADGER_DEEPSEEK_PREFETCH") != "draft"
                          or os.getenv("BADGER_DEEPSEEK_OVERLAP") != "1"):
        raise ValueError("Direct slots require draft prefetch, overlap and DSpark")
    if forecast not in ("off", "shadow", "auto"):
        raise ValueError("BADGER_DEEPSEEK_NEXT_ROUTER must be off, shadow or auto")
    if forecast != "off":
        if (not depth or os.getenv("BADGER_DEEPSEEK_PREFETCH") != "draft"
                or os.getenv("BADGER_DEEPSEEK_OVERLAP") != "1"):
            raise ValueError("Next router requires draft prefetch, overlap and DSpark")
        from omlx.patches.deepseek_v41 import decode_moe
        if not callable(getattr(decode_moe, "route", None)):
            raise ValueError("This oMLX build lacks the next-layer gate")
    if depth and not getattr(store, "prefill_width", None):
        raise ValueError("DeepSeek DSpark requires the optimized prefill path")
    layout = {"mtp_resident": True} if depth else {}
    fraction = offload.fit_resident_fraction(
        store.root, budget, engram_ssd_offload=True, **layout)
    if fraction is None or offload.admission_bytes(store.root, fraction, **layout) > budget:
        raise MemoryError("Insufficient RAM for the V4.1 offload floor")
    mx.set_cache_limit(512 * 1024**2)
    mx.set_wired_limit(min(available, mx.device_info()["max_recommended_working_set_size"]))
    fast = bool(getattr(store, "prefill_width", None))
    if depth:
        from omlx.patches import mlx_lm_mtp

        mlx_lm_mtp.set_mtp_active(True)
    try:
        model, processor = loading.load(
            store.root, engram_ssd_offload=True, moe_expert_offload_resident_fraction=fraction,
            ced_prefill=fast and os.getenv("BADGER_DEEPSEEK_CED", "1") == "1",
        )
    finally:
        if depth:
            mlx_lm_mtp.set_mtp_active(False)
    if depth:
        # Use Badger's slot-aware verifier and explicit context management.
        # Keep the resident DSpark stages, disable upstream scheduler capture.
        model.language_model.configure_mtp(False)
        if not getattr(model.language_model, "mtp", None):
            model.close()
            raise ValueError("The checkpoint does not contain DSpark stages")
        print(f"V4.1 DSpark depth {depth} | {store.mtp_bytes/GB:.2f} GB resident draft",
              file=sys.stderr)
    if fast:
        print(f"V4.1 bounded decoder prefill: {model.language_model._config.ced_prefill}",
              file=sys.stderr)
    store.vendor = model
    lookup = getattr(store, "lookup_depth", 0)
    count = 0
    if fast and os.getenv("BADGER_DEEPSEEK_METAL", "1") == "1":
        from . import deepseek_metal

        try:
            count = deepseek_metal.install(model.language_model, lookup=bool(lookup or depth))
        except (ImportError, AttributeError, ValueError, TypeError) as exc:
            print(f"V4.1 Metal adapter unavailable: {exc}", file=sys.stderr)
            count = 0
        print(f"V4.1 fused Metal decode: {count} layers", file=sys.stderr)
    if (lookup or depth) and not count:
        raise ValueError("DeepSeek verification needs the supported Metal adapter. Disable --lookup and --mtp-depth.")
    if count:
        from . import deepseek_cache

        growth_budget = fit_budget(available, store.prefill_width) if depth else 0
        deepseek_cache.tune(mx, model.language_model, budget=growth_budget)
        if depth:
            deepseek_cache.configure_elastic(store, model._moe_offload_slots, available)
        if (depth or lookup) and os.getenv("BADGER_DEEPSEEK_OVERLAP", "0") == "1":
            mode = os.getenv("BADGER_DEEPSEEK_PREFETCH")
            if mode in ("1", "draft"):
                from .deepseek_ahead import DraftRoutes, NextLayer
                predictor = DraftRoutes if mode == "draft" else NextLayer
                store.ahead = predictor([layer.ffn.experts.slots
                                         for layer in model.language_model.layers])
                if forecast != "off":
                    from .deepseek_forecast import NextRouter
                    store.ahead.router = NextRouter(model.language_model.layers, forecast)
            print("V4.1 overlapping resident Metal projections and SSD reads", file=sys.stderr)
        if lookup:
            print(f"V4.1 verified prompt lookup up to {lookup} tokens", file=sys.stderr)
    if os.getenv("BADGER_PROFILE") == "1":
        store.expert_profile = ExpertProfile(model._moe_offload_slots)
        router = getattr(getattr(store, "ahead", None), "router", None)
        if router is not None:
            # The joint evaluation moves the actual ID readback outside bank.route.
            # Keep that wait in the same profiling bucket as the control.
            router.predict = store.expert_profile._timed(router.predict, "route_seconds")
    store.budget = Budget(store, alias, plan.gb, live)
    store.budget.tick(force=True)
    capacities = [b.capacity for b in model._moe_offload_slots]
    print(f"V4.1 SSD offload | {min(capacities)}-{max(capacities)} slots per layer | "
          f"{mx.get_active_memory() / GB:.2f} GB MLX allocated", file=sys.stderr)
    return model.language_model, processor
