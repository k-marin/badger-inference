"""Select optional fast paths from validated tensors and the placement plan.

Keep planning independent of MLX and of model-supplied Python. Only the explicit
I/O probe reads weight payloads during planning.
"""
from dataclasses import dataclass
import os
import sys
from pathlib import Path

NATIVE = Path(__file__).resolve().parents[1] / "native"
SWIFT = NATIVE / ".build-xcode/Build/Products/Release/BadgerSwift"


def enabled(name, default=True):
    value = os.getenv(name, "1" if default else "0")
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1")
    return value == "1"


def routing(store):
    cfg = store.cfg.get("text_config", store.cfg)
    count = next(iter(store.layouts.values()))[0]
    k = cfg.get("num_experts_per_tok", cfg.get("moe_top_k", cfg.get("top_k")))
    if not all(row > 0 and dim > 0 and inner > 0 for _, dim, inner, row in store.layouts.values()):
        raise ValueError("Automatic optimization requires non-empty expert banks")
    if type(k) is not int or not 1 <= k <= count:
        raise ValueError(f"Automatic optimization needs a valid experts-per-token count (1..{count})")
    return k


def swift_compatible(store):
    # Same shape and packing checks as Decoder.validate in native/Sources.
    if store.family != "qwen3_next":
        return False
    required = dict(hidden_size=2048, num_hidden_layers=48, num_experts=512,
                    num_experts_per_tok=10, moe_intermediate_size=512,
                    shared_expert_intermediate_size=512, full_attention_interval=4,
                    linear_conv_kernel_dim=4, linear_num_key_heads=16,
                    linear_num_value_heads=32, linear_key_head_dim=128,
                    linear_value_head_dim=128, decoder_sparse_step=1,
                    norm_topk_prob=True, rms_norm_eps=1e-6, hidden_act="silu")
    cfg = store.cfg
    if any(cfg.get(k) != v for k, v in required.items()):
        return False
    if len(store.layouts) != 48 or any(v[:3] != (512, 2048, 512) for v in store.layouts.values()):
        return False
    q = cfg["quantization"]
    for i in range(48):
        for name in ("switch_mlp", "shared_expert"):
            for proj in ("gate", "up", "down"):
                path = f"model.layers.{i}.mlp.{name}.{proj}_proj"
                packed = q.get(path, q)
                if (not isinstance(packed, dict) or packed.get("bits") not in (4, 8)
                        or packed.get("group_size") != 64 or packed.get("mode", "affine") != "affine"
                        or path + ".weight" not in store.index):
                    return False
    return True


@dataclass(frozen=True)
class Policy:
    path: str
    k: int
    bits: tuple
    groups: tuple
    cold_bytes: int
    draft: int = 0
    paired: bool = False
    frequency: bool = False
    adaptive: bool = False
    history: bool = False
    pipeline: bool = False
    reader: bool = False
    prefetch: bool = False
    overlap: bool = False
    gather: bool = False

    @property
    def slots(self):
        return self.path == "Metal slots"


def select(store, mode, optimize, draft=None, swift=False):
    k = routing(store)
    q = [store.quant(prefix + proj + "_proj") for prefix in store.layouts
         for proj in ("gate", "up", "down")]
    widths = tuple(sorted({p["bits"] for p in q}))
    groups = tuple(sorted({p["group_size"] for p in q}))
    cold = sum(row * k for _, _, _, row in store.layouts.values())
    auto = optimize == "auto"
    muse = store.family == "muse_spark"
    if draft is None:
        draft = 6 if auto and muse and mode == "hybrid" else 0
    if draft and (not muse or optimize == "off"):
        raise ValueError("Drafting requires Muse Spark with optimization enabled")

    def policy(path, **flags):
        return Policy(path, k, widths, groups, cold, draft, **flags)

    if mode == "flash-next":
        return policy("Swift Flash Next")
    if mode == "resident":
        if swift or (auto and swift_compatible(store) and SWIFT.is_file() and os.access(SWIFT, os.X_OK)
                     and os.getenv("BADGER_DFLASH") != "1"):
            return policy("Swift fused")
        return policy("MLX resident")
    if not auto or sys.platform != "darwin" or not enabled("BADGER_METAL_ROWS"):
        return policy("NumPy pager")
    # Each registered adapter reaching here passed Store.validate's affine
    # SwitchGLU checks. Flash Next relies on its own worker and mapped PLE.
    if store.family == "qwen4_exp":
        raise ValueError("Flash Next requires the mapped Swift worker")
    native = enabled("BADGER_NATIVE_READS") and (NATIVE / ".build-muse/rows.dylib").is_file()
    same_size = len({v[3] for v in store.layouts.values()}) == 1
    history = enabled("BADGER_MUSE_HISTORY" if muse else "BADGER_HISTORY") and (not muse or draft > 0)
    pair = (muse and k == 8 and enabled("BADGER_MUSE_PAIR")
            and all(v[1:3] == (4096, 4096) for v in store.layouts.values())
            and all(p == dict(bits=2, group_size=64) for p in q))
    # Bound the per-token working set on wide, small-row banks. The
    # compact layout helped Qwen Q4. Avoid copying large rows such as Muse.
    gather = (not muse and all(n >= 4 * k and row * k <= 32 * 2**20
                               for n, _, _, row in store.layouts.values())
              and enabled("BADGER_GATHER"))
    return policy("Metal slots", paired=pair, reader=native, history=history, gather=gather,
                  adaptive=same_size and enabled("BADGER_MUSE_ADAPT" if muse else "BADGER_ADAPT"),
                  pipeline=enabled("BADGER_MUSE_PIPELINE" if muse else "BADGER_PIPELINE"),
                  frequency=enabled("BADGER_MUSE_FREQUENCY" if muse else "BADGER_FREQUENCY"),
                  overlap=muse and native and enabled("BADGER_MUSE_OVERLAP"),
                  prefetch=native and enabled("BADGER_LOOKAHEAD") and
                  ((muse and k == 8 and all(v[0] > 8 for v in store.layouts.values()))
                   or (not muse and history)))


def describe(store, policy, plan=None):
    p = policy
    n = next(iter(store.layouts.values()))[0]
    rows = sorted({round(v[3] / 2**20, 3) for v in store.layouts.values()})
    lines = [f"{store.family} | {len(store.layouts)} expert banks | {p.k} of {n} per token | "
             f"expert bits {list(p.bits)} | groups {list(p.groups)} | MiB/row {rows}",
             f"Execution: {p.path}" + (f" | draft {p.draft}" if store.family == "muse_spark" else "")]
    if p.slots:
        flags = [name for name in ("reader", "frequency", "adaptive", "history", "pipeline",
                                   "prefetch", "paired", "overlap", "gather") if getattr(p, name)]
        lines.append("Eligible: " + ", ".join(flags))
    if plan is not None and plan.mode == "hybrid":
        one = p.cold_bytes // p.k
        slots = min(n, max(0, (plan.usable - plan.hybrid) // one))
        lines.append(f"After startup reserves: ~{slots}/{n} rows per bank | "
                     f"cold token {p.cold_bytes / 1e9:.3f} GB | live cache varies")
    return lines


def probe(store, reader, limit=64 * 2**20):
    """Time disjoint row groups on this checkpoint with the actual C reader.

    Each trial reads the same number of rows. Use private file descriptions
    so macOS F_NOCACHE cannot change a caller's access policy.
    """
    import fcntl
    import time
    from contextlib import ExitStack

    import numpy as np

    from .checkpoint import KEYS
    from .muse_io import read_rows

    if not reader or not hasattr(fcntl, "F_NOCACHE"):
        return None
    prefix = max(store.layouts, key=lambda name: store.layouts[name][3])
    count, _, _, row = store.layouts[prefix]
    n = min(16, limit // row, count // 3)
    if n < 2:
        return None
    widths = sorted({1, min(4, n), n})
    specs, views = [], []
    names = {f.fileno(): f.name for f in store.files.values()}
    with ExitStack() as context:
        opened = {}
        for key in KEYS:
            fd, start, total, dtype, shape = store.index[prefix + key]
            if fd not in opened:
                other = context.enter_context(open(names[fd], "rb", buffering=0))
                opened[fd] = other.fileno()
                fcntl.fcntl(opened[fd], fcntl.F_NOCACHE, 1)
            specs.append((opened[fd], start, total, dtype, shape))
            views.append(np.empty((n, total // count), dtype=np.uint8))
        for view in views:
            view.fill(0)
        rates = {}
        for i, width in enumerate(widths):
            jobs = [(j * (count // n) + i, j) for j in range(n)]
            start = time.perf_counter()
            for offset in range(0, n, width):
                read_rows(reader, specs, views, jobs[offset:offset + width])
            elapsed = time.perf_counter() - start
            rates[width] = n * row / max(elapsed, 1e-9) / 1e9
    return max(rates, key=rates.get), rates, n * row * len(widths)


def tune_io(store, reader, log):
    try:
        result = probe(store, reader)
    except OSError as exc:
        log(f"I/O probe unavailable ({exc}). Using normal read batches.")
        return
    if result is None:
        log("I/O probe skipped. Using normal read batches.")
        return
    store.read_batch, rates, size = result
    summary = ", ".join(f"{n} rows {v:.2f}" for n, v in rates.items())
    log(f"Checkpoint read sample {size / 2**20:.1f} MiB | effective GB/s {summary} | "
        f"selected {store.read_batch} rows per native call")
