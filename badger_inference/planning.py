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


def choose(store, profile, requested, gb, memory=None):
    vm = memory or psutil.virtual_memory()
    usable = min(gb * GB, vm.available, max(0, vm.total - 8 * G))
    cfg = store.cfg.get("text_config", store.cfg)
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
    hybrid = store.base + max(12 * G, store.total // 25, kv + 4 * G)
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
