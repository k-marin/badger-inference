"""Named Flash Next and Qwen4 Q4 launches. Keep manual launches independent."""

import os

from .adapters.flash_next import DEFAULT_DFLASH2

PRESETS = {
    "normal": "Swift MTP depth 4, all 10 experts, no separate draft",
    "fast": "M5 DFlash2 Q8, adaptive verification, all 10 experts",
    "fastest": "M5 DFlash2 Q8, 10 anchor / 5 later experts (approximate, output can change)",
}

# Both DFlash2 presets use the same kernels and scheduler. Keep the reduced
# expert count independent of compact agent prompts and compact checkpoints.
M5_SWITCHES = (
    "BADGER_HYBRID_MOE", "BADGER_COLUMN_MOE", "BADGER_FUSED_RESIDUAL",
    "BADGER_VECTOR_Q4", "BADGER_DIRECT_METAL", "BADGER_COMPACT_DELTA",
    "BADGER_COMPACT_THREE", "BADGER_TILED_HEAD", "BADGER_TILED_INPUTS",
    "BADGER_DRAFT_TOPK", "BADGER_WIDE_SHORTLIST", "BADGER_CONFIDENCE_RERANK",
    "BADGER_COLUMN_COST", "BADGER_TRIM_DRAFT", "BADGER_AGENT_RESUME",
    "BADGER_BLOCKED_QSA", "BADGER_DRAFT_KV", "BADGER_DFLASH_LOOKUP",
    "BADGER_BLEND_LOOKUP", "BADGER_WIDE_LOOKUP", "BADGER_ADAPTIVE_FORK",
)


def describe(name):
    return f"Flash Next Q4 preset {name} | {PRESETS[name]}"


def configure(args, store):
    """Expand before draft validation and RAM planning, without changing os.environ."""
    name = args.preset
    if name is None:
        return
    if store.family == "qwen4_moe":
        from .adapters.qwen4_moe import DEFAULT_DFLASH2 as qwen4_default

        if (name not in PRESETS or (name != "fastest" and args.dflash2)
                or args.mtp_depth not in ((None,) if name == "fastest" else (None, 3))
                or args.optimize == "off"
                or args.ane_draft or args.ane_prefetch is not None or getattr(args, "ane_layers", 0)
                or getattr(args, "max_concurrent_requests", 1) != 1 or getattr(args, "swift", False)):
            raise ValueError("Qwen4-35B presets require native MLX and one request. "
                             "Use normal or fast for MTP depth 3, fastest for DFlash2.")
        if name == "fastest":
            args.dflash2 = args.dflash2 or qwen4_default
        else:
            args.mtp_depth = 3
        store.native_fast = name != "normal"
        return
    if store.family != "qwen4_exp" or store.cfg.get("quantization", {}).get("bits") != 4:
        raise ValueError("--preset requires a Flash Next Q4 checkpoint")
    if (args.ane_draft
            or args.ane_prefetch is not None or getattr(args, "ane_layers", 0)
            or getattr(args, "max_concurrent_requests", 1) != 1
            or getattr(args, "estimate_q4", False) or args.optimize == "off"):
        raise ValueError("--preset requires native Swift Q4 with one request, without "
                         "ANE, SSD paging, --estimate-q4 or --optimize off")

    m5 = name != "normal"
    if m5:
        if (args.mtp_depth is not None or args.m5_matmul not in (None, "heads")
                or args.verify_rows not in (None, "auto") or args.m5_experts
                or args.wide_verify or args.activations == "int8"):
            raise ValueError(f"--preset {name} requires DFlash2, --verify-rows auto, "
                             "--m5-matmul heads and --paired-experts. Omit conflicting flags.")
        args.dflash2 = args.dflash2 or DEFAULT_DFLASH2
        args.verify_rows = "auto"
        args.m5_matmul = "heads"
        args.draft_q8 = args.draft_shortlist = args.paired_experts = True
    else:
        if (args.mtp_depth not in (None, 4) or args.dflash2 or args.verify_rows or args.m5_matmul
                or args.draft_q8 or args.draft_shortlist or args.paired_experts or args.m5_experts
                or args.wide_verify or args.activations == "int8"):
            raise ValueError("--preset normal uses --mtp-depth 4 without DFlash2 or M5 flags")
        args.mtp_depth = 4

    settings = dict.fromkeys(M5_SWITCHES, "1" if m5 else "0")
    settings.update(BADGER_TAIL_EXPERTS="5" if name == "fastest" else "10",
                    BADGER_COMPACT_FORK="0", BADGER_FLASH_FAST="0")
    # Catch stale shell exports before loading weights. In particular a
    # reduced tail must never leak into a full-expert preset.
    for key, value in settings.items():
        if os.environ.get(key, value) != value:
            raise ValueError(f"Unset {key} or omit --preset {name} to use custom settings")
    if m5:
        settings["BADGER_PROFILE"] = os.environ.get("BADGER_PROFILE", "1")
    store.flash_env = settings
    store.flash_preset = name
