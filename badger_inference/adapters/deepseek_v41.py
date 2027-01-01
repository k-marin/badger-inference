"""Plan and validate V4.1 checkpoints without importing an inference runtime."""
import os
import time

from ..budget import GB, PROC, status_file
from ..config import save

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
    minimum = ((store.base + extra + floor) * 105 + 99) // 100 + RESERVE
    if usable < minimum:
        raise MemoryError(f"V4.1 needs at least {minimum / GB:.2f} GB available")
    return Plan("hybrid", gb, store.indexed_bytes + RESERVE, minimum, usable,
                f"V4.1 standalone, {store.engram_bytes / GB:.2f} GB Engram mapped on SSD, "
                f"{(usable - RESERVE) / GB:.2f} GB admission budget, {draft}")


def verify(store):
    """Compare boundary expert slices against the original indexed bytes."""
    from .deepseek_portable import Bank
    for prefix in (store.prefixes[0], store.prefixes[-1]):
        bank = Bank(store, prefix, 1)
        for expert in (0, bank.plan.count - 1):
            for part, fields in bank.row(expert).items():
                for field, value in fields.items():
                    key = f"{prefix}.{part}.{field}"
                    fd, offset, size, _, shape = store.index[key]
                    count = size // shape[0]
                    if value.tobytes() != os.pread(fd, count, offset + count * expert):
                        raise ValueError("Offloaded expert mismatch: " + key)
    print("Portable V4.1 first and last banks match direct reads")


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
    # Count real routes separately from speculative SSD reads.
    mode = "deepseek_v41"

    def __init__(self, store, alias, gb, live):
        self.store, self.alias, self.gb, self.live = store, alias, gb, live
        self.phase = "idle"
        self.last = 0

    def sample(self):
        slots = self.store.vendor._moe_offload_slots
        return time.monotonic(), sum(b.misses for b in slots), sum(b.hits for b in slots)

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
    from . import deepseek_portable

    if os.getenv("BADGER_V41_BACKEND", "portable") not in ("portable", "standalone"):
        raise ValueError("Only standalone V4.1 is supported. Unset BADGER_V41_BACKEND.")
    return deepseek_portable.load(store, alias, plan, live)
