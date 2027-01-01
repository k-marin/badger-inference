"""Estimate startup requirements without importing MLX or reading weights."""

from dataclasses import dataclass

import psutil

G = 2**30
GB = 10**9


@dataclass(frozen=True)
class Plan:
    mode: str
    gb: int
    resident: int
    hybrid: int
    usable: int
    reason: str


def flash_available(vm, stats):
    """Estimate reclaimable file cache without adding inactive pages twice."""
    import re

    page = re.search(r"page size of (\d+) bytes", stats)
    files = re.search(r"File-backed pages:\s+(\d+)", stats)
    if not page or not files:
        return vm.available
    # Leave 3 GiB of file pages alone in addition to the 12 GiB runtime reserve.
    cache = int(page[1]) * int(files[1])
    return max(vm.available, vm.free + cache - 3 * G)


def choose(store, profile, requested, gb, memory=None, *, optimize=False):
    vm = memory or psutil.virtual_memory()
    available = vm.available
    if memory is None and store.family == "qwen4_exp" and profile.get("ple_ram_shards"):
        import subprocess
        import sys

        if sys.platform == "darwin":
            from .budget import pressure
            if pressure() == 1:
                try:
                    stats = subprocess.check_output(["/usr/bin/vm_stat"], text=True, timeout=2)
                    available = flash_available(vm, stats)
                except (OSError, subprocess.SubprocessError):
                    pass
    usable = min(gb * GB, available, max(0, vm.total - 8 * G))
    cfg = store.cfg.get("text_config", store.cfg)
    if store.family == "deepseek_v41":
        from .adapters.deepseek_v41 import placement

        return placement(store, requested, gb, usable)
    if store.family == "qwen4_moe":
        from .adapters.qwen4_moe import choose_plan

        return choose_plan(store, profile, requested, gb, usable)
    if store.family == "qwen4_exp":
        from .adapters.flash_next import choose_plan

        return choose_plan(store, profile, requested, gb, usable)
    layers = cfg.get("num_hidden_layers", len(store.layouts))
    if store.family == "qwen3_next":
        interval = cfg.get("full_attention_interval", 4)
        layers = (layers + interval - 1) // interval
    heads = cfg.get("num_key_value_heads") or cfg.get("num_attention_heads", 1)
    dim = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    # Two 16-bit vectors per KV head per token. Count sliding layers conservatively.
    kv = 4 * heads * dim * layers * (profile["input"] + profile["output"])
    resident = store.total + kv + 6 * G
    # One full context plus recurrent state per extra decode lane. Prompt
    # processing is limited to a single lane to bound temporary activations.
    extra = getattr(store, "concurrency", 1) - 1
    if extra:
        recurrent = (cfg["num_hidden_layers"] - layers) * cfg["linear_num_value_heads"]
        recurrent *= cfg["linear_key_head_dim"] * cfg["linear_value_head_dim"] * 4
        resident += extra * (kv + recurrent + 256 * 2**20)
    if getattr(store, "ane_layers", 0):
        resident += 2 * G + store.ane_layers * 32 * 2**20
    hybrid = store.base + max(12 * G, store.total // 25, kv + 4 * G)
    if optimize:
        from .optimization import routing
        k = routing(store)
        # A prompt may touch every row of a bank. Allow a second bank for
        # repacking or the next layer while the GPU is using the first.
        largest = max(row * min(count, profile["batch"] * k)
                      for count, _, _, row in store.layouts.values())
        hybrid = max(hybrid, store.base + kv + 4 * G + 2 * largest)
    mode = (
        ("resident" if usable >= resident else "hybrid") if requested == "auto" else requested
    )
    need = resident if mode == "resident" else hybrid
    if usable < need:
        hint = (
            "Try --mode hybrid."
            if mode == "resident" and usable >= hybrid
            else "Free memory, increase the target or reduce context."
        )
        if extra or getattr(store, "ane_layers", 0):
            hint = "Free memory, increase the target, or reduce concurrency, ANE layers or context."
        raise MemoryError(
            f"{mode} needs an estimated {need / GB:.2f} GB, usable {usable / GB:.2f} GB. {hint}"
        )
    reason = (
        "explicit selection"
        if requested != "auto"
        else (
            "weights and runtime fit"
            if mode == "resident"
            else "weights and runtime exceed usable RAM"
        )
    )
    return Plan(mode, gb, resident, hybrid, usable, reason)


def forecast_q4(store, profile, requested, gb, memory=None):
    """Replace just the expert payload sizes in a read-only placement forecast."""
    from types import SimpleNamespace
    from .optimization import routing

    if store.family == "qwen4_exp":
        raise ValueError("Flash Next requires the exact mapped checkpoint. Use plan without --estimate-q4.")
    layouts = {}
    for prefix, (count, dim, inner, row) in store.layouts.items():
        # Three dense projections. Scales, biases, groups and base stay fixed.
        payload = sum(store.index[prefix + name + "_proj.weight"][2]
                      for name in ("gate", "up", "down"))
        if payload % count or dim * inner % 2 or row * count < payload:
            raise ValueError("Cannot estimate this expert packing")
        size = row - payload // count + 3 * dim * inner // 2
        layouts[prefix] = (count, dim, inner, size)
    one = sum(v[3] for v in layouts.values())
    total = store.base + sum(v[0] * v[3] for v in layouts.values())
    estimate = SimpleNamespace(family=store.family, base=store.base, total=total,
                               cfg=store.cfg, layouts=layouts)
    plan = choose(estimate, profile, requested, gb, memory, optimize=True)
    n = next(iter(layouts.values()))[0]
    rows = n if plan.mode == "resident" else min(n, (plan.usable - plan.hybrid) // one)
    return [
        "Estimate only. Q4 routed experts with unchanged base, group sizes, scales and biases.",
        f"{store.total / GB:.2f} GB actual -> {total / GB:.2f} GB projected | "
        f"base {store.base / GB:.2f} GB | cold token {one * routing(store) / GB:.3f} GB",
        f"Target {gb} GB | usable {plan.usable / GB:.2f} GB | resident {plan.resident / GB:.2f} GB | "
        f"hybrid {plan.hybrid / GB:.2f} GB | {plan.mode} | ~{rows}/{n} rows per bank after reserves",
    ]
