"""Badger Inference CLI."""

import argparse
import struct
import sys
from pathlib import Path

from . import flash_presets
from .adapters import flash_next
from .checkpoint import Store
from .config import (
    MODES,
    resolve_alias,
    PROFILES,
    path_of,
    profiles,
    resolve,
    save,
    validate_id,
    validate_profiles,
)
from .listing import show, unknown
from .vscode import register, token

COMPACT_FAMILIES = ("qwen4_exp", "qwen4_moe", "qwen3_next", "deepseek_v41", "muse_spark")


def _compact_agent(args, family):
    if args.command != "serve":
        return False
    supported = family in COMPACT_FAMILIES
    if args.compact_agent and not supported:
        raise ValueError("--compact-agent requires Qwen4-35B, Flash Next, Qwen3-Next, Muse Spark or DeepSeek V4.1")
    return supported if args.compact_agent is None else args.compact_agent


def parser():
    p = argparse.ArgumentParser(
        prog="badger", description="Local MLX expert offloading for Apple Silicon"
    )
    sub = p.add_subparsers(dest="command", required=True)
    manager = sub.add_parser("manager", help="load a single model on demand across profile ports")
    manager.add_argument("--idle-minutes", type=int, default=30, help="0 disables idle unload")
    sub.add_parser("init", help="initialize local profiles from examples")
    ls = sub.add_parser("list", help="discover checkpoint directories")
    ls.add_argument("--root", type=Path, help="scan only this model library")
    ls.add_argument(
        "--by-size", action="store_true", help="one table, largest checkpoints first"
    )
    ls.add_argument("--configured", action="store_true", help="only show profiles with aliases")
    trials = sub.add_parser("ane-trial", help="run isolated Flash Next Q4 Neural Engine experiments")
    trials.add_argument("model", metavar="ALIAS")
    trials.add_argument("--trial", choices=("all", "draft", "routes", "shared", "ssd"), default="all")
    sub.add_parser("profiles", help="list configured endpoints")
    sub.add_parser("presets", help="list native speed presets without loading a model")
    sub.add_parser("inspect", help="read model headers without loading MLX").add_argument(
        "model"
    )
    fetch = sub.add_parser("download", help="download MLX weights from Hugging Face and register a profile")
    fetch.add_argument("repo", help="publisher/model")
    fetch.add_argument("--revision", help="branch, tag or preferably a commit hash")
    fetch.add_argument("--alias", type=validate_id)
    fetch.add_argument("--ram-gb", type=int, default=100)
    fetch.add_argument("--no-register", action="store_true")
    auto = sub.add_parser(
        "auto-add", help="match a supported checkpoint and create a local profile"
    )
    auto.add_argument("path")
    auto.add_argument("--alias", type=validate_id,
                      help="override the default Publisher-Checkpoint or OBadger conversion name")
    auto.add_argument("--ram-gb", type=int, default=100)
    auto.add_argument("--dry-run", action="store_true")
    add = sub.add_parser("add", help="register a supported checkpoint locally")
    add.add_argument("model", type=validate_id)
    add.add_argument("path")
    add.add_argument("--port", type=int, required=True)
    add.add_argument("--ram-gb", type=int, default=48)
    add.add_argument("--input", type=int)
    add.add_argument("--output", type=int)
    add.add_argument("--batch", type=int)
    add.add_argument("--mode", choices=MODES, default="auto")
    for cmd in ["plan", "verify", "serve", "run", "status", "set-ram", "vscode"]:
        q = sub.add_parser(cmd)
        q.add_argument("model", metavar="ALIAS", help="use the ALIAS column in ./badger list")
        if cmd in ("serve", "run", "plan", "verify"):
            q.add_argument("--optimize", choices=("auto", "off"),
                           help="select compatible kernels and paging, or use the reference pager")
        if cmd == "plan":
            q.add_argument("--estimate-q4", action="store_true",
                           help="estimate Q4 routed experts with unchanged group metadata, no conversion")
            q.add_argument("--probe-io", action="store_true",
                           help="sample checkpoint reads for an auto-optimized hybrid plan")
        if cmd in ("serve", "run", "plan"):
            q.add_argument("--mode", choices=MODES, help="override profile mode (default auto)")
            q.add_argument("--ram-gb", type=int)
            q.add_argument("--output-tokens", type=int, help="temporary generation limit")
        if cmd in ("serve", "run", "plan"):
            q.add_argument("--ane-prefetch", type=int, choices=(0, 4, 5, 6, 7, 8),
                           help="Flash Next SSD paging with ANE lookahead in layers (0 for demand only)")
            q.add_argument("--preset", choices=flash_presets.PRESETS,
                           help="Qwen4-35B normal and fast use MTP, fastest uses local DFlash2. Flash Next Q4 normal uses MTP, fast uses M5 DFlash2, "
                                "fastest reduces later experts to five and can change output")
            q.add_argument("--activations", choices=("int8",),
                           help="use experimental INT8 Swift DFlash2 verification")
            q.add_argument("--m5-matmul", choices=("draft", "heads", "full"),
                           help="Metal 4 tensor matmul for draft, both vocabulary heads or also wide verification")
            q.add_argument("--draft-q8", action="store_true",
                           help="pack Swift DFlash2 projection weights to Q8 in memory")
            q.add_argument("--draft-shortlist", action="store_true",
                           help="score common and control tokens in the M5 DFlash2 draft head")
            q.add_argument("--m5-experts", action="store_true",
                           help="use Metal 4 tensor tiles for shared and routed Swift Q4 experts")
            q.add_argument("--paired-experts", action="store_true",
                           help="share routed Q4 gate/up weights across pairs of Swift DFlash2 rows")
            q.add_argument("--wide-verify", action="store_true",
                           help="pack Swift DFlash2 recurrent projections through eight rows")
            q.add_argument("--verify-rows", choices=("auto", "all", "measured"),
                           help="adaptive or full width, or measured costs for Swift DFlash2 or DeepSeek V4.1 DSpark")
            q.add_argument("--dflash2", type=Path, metavar="DIR",
                           help="local DFlash2 directory for Qwen4-35B or Flash Next Q4")
            q.add_argument("--ane-draft", action="store_true",
                           help="verify a background ANE draft in Flash Next SSD mode")
            q.add_argument("--muse-draft", type=int, choices=range(7),
                           help="Muse n-gram draft tokens verified together (experimental)")
            q.add_argument("--mtp-depth", type=int, choices=range(7),
                           help="MTP depth for Qwen4-35B or Flash Next (0-6) or DeepSeek V4.1 (0-5, default 0)")
        if cmd in ("serve", "plan"):
            q.add_argument("--max-concurrent-requests", type=int, choices=range(1, 5), default=1,
                           help="continuous batching for Qwen4-35B, Qwen3-Next or Flash Next Q4 (default 1)")
            q.add_argument("--ane-layers", type=int, default=0, metavar="N",
                           help="experimental Core ML shared-expert prefill on N Qwen3-Next or Flash Next Q4 layers")
        if cmd == "serve":
            q.add_argument("--reasoning-effort", choices=("low", "medium", "high", "xhigh"),
                           help="thinking effort for Flash Next (low, medium, xhigh) or Qwen4-35B (low, high, xhigh)")
            q.add_argument(
                "--swift",
                action="store_true",
                help="require resident Qwen Coder 4-bit or 8-bit fused Swift decode",
            )
            q.add_argument(
                "--lookup",
                type=int,
                default=0,
                metavar="N",
                help="verify N prompt tokens for edits (Swift max 256, V4.1 auto max 15, default off)",
            )
            q.add_argument(
                "--compact-agent",
                action=argparse.BooleanOptionalAction,
                default=None,
                help="reduce narration and redundant tool calls (on by default for Flash Next, Qwen3-Next, Muse Spark and DeepSeek V4.1 tool chats)",
            )
            q.add_argument(
                "--pattern",
                type=int,
                default=0,
                metavar="N",
                help="verify patterns in newly generated numerical sequences (0 disables, max 256)",
            )
            q.add_argument("--vscode", action="store_true", help="register after loading")
        if cmd == "set-ram":
            q.add_argument("gb", type=int)
            q.add_argument("--ple-shards", type=int, help="Flash Next: preload 0..128 embedding shards on restart")
        if cmd == "run":
            q.add_argument("prompt")
            q.add_argument("--tokens", type=int, default=128)
        if cmd == "vscode":
            q.add_argument("--remove", action="store_true")
            q.add_argument("--dry-run", action="store_true")
    return p


def inspect(root):
    s = Store(root)
    try:
        print(root, s.family, sep="\n")
        print(f"{len(s.files)} shards, {s.indexed_bytes / 1e9:.3f} GB indexed")
        if s.indexed_bytes != s.total:
            print(
                f"{s.total / 1e9:.3f} GB selected text tensors"
            )
        if s.prefixes:
            print(
                f"{s.base / 1e9:.3f} GB base, {(s.total - s.base) / 1e9:.3f} GB stacked experts"
            )
        s.validate()
        if s.family == "deepseek_v41":
            print(f"{s.base/1e9:.3f} GB base including vision, "
                  f"{(s.total - s.base)/1e9:.3f} GB MXFP4 experts, "
                  f"{s.engram_bytes/1e9:.3f} GB SSD Engram, {s.mtp_bytes/1e9:.3f} GB MTP excluded")
            print(f"{len(s.layouts)} banks, {s.layouts[s.prefixes[0]][0]} experts/bank")
            print("V4.1 header checks passed")
            return
        n, dim, inner, row = next(iter(s.layouts.values()))
        sizes = ", ".join(
            f"{r / 2**20:.3f}" for r in sorted({v[3] for v in s.layouts.values()})
        )
        bits = sorted(
            {
                s.quant(p + k + "_proj")["bits"]
                for p in s.prefixes
                for k in ("gate", "up", "down")
            }
        )
        print(
            f"{len(s.layouts)} banks, {n} experts/bank, {dim} → {inner} → {dim}, {sizes} MiB/row, bits {bits}"
        )
        if not s.adapter.tested:
            print("Experimental adapter. No local end-to-end validation.")
        print("Header checks passed. Use verify and run for inference checks.")
    finally:
        s.close()


def context(s, p):
    window = s.cfg.get("text_config", s.cfg).get("max_position_embeddings")
    if s.family == "qwen4_exp" and not window:
        window = flash_next.LEGACY_CONTEXT
    if s.family in ("qwen4_exp", "qwen4_moe") and (
        p["input"] + p["output"] > flash_next.MAX_CONTEXT or p["output"] > flash_next.MAX_OUTPUT
    ):
        raise ValueError(
            f"Flash Next supports up to {flash_next.MAX_CONTEXT} total "
            f"and {flash_next.MAX_OUTPUT} output tokens"
        )
    if window and p["input"] + p["output"] > window:
        raise ValueError(f"Input + output exceeds model window {window}")
    if p["batch"] > s.adapter.batch:
        raise ValueError(f"Choose --batch {s.adapter.batch} or smaller for {s.family}")


def main():
    args = parser().parse_args()
    cmd = args.command
    if cmd == "presets":
        from .adapters.qwen4_moe import DEFAULT_DFLASH2

        print("Qwen4-35B Q4 | normal and fast use embedded MTP depth 3. Fast adds adaptive copy verification.")
        print(f"Qwen4-35B Q4 | fastest uses native DFlash2 with all eight experts from {DEFAULT_DFLASH2}")
        print("Flash Next Q4")
        for name, description in flash_presets.PRESETS.items():
            print(f"--preset {name:8}  {description}")
        print(f"\nFast and fastest look for DFlash2 in {flash_next.DEFAULT_DFLASH2}")
        print("Use --dflash2 DIR to choose another local draft directory.")
        print("\n./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --preset fastest --vscode")
        return
    if cmd == "list":
        return show(args.root, args.configured, args.by_size)
    if cmd == "inspect":
        return inspect(resolve(args.model))
    if cmd == "download":
        from .download import download
        args.path = str(download(args.repo, args.revision))
        print(f"Downloaded to {args.path}")
        if args.no_register:
            return
        cmd, args.dry_run = "auto-add", False
    data = profiles()
    if cmd == "manager":
        from .manager import serve

        return serve(data, args.idle_minutes)
    if cmd == "init":
        if not PROFILES.exists():
            save(PROFILES, data)
        print(PROFILES)
        return
    if cmd == "profiles":
        for alias, p in data.items():
            print(alias, p["port"], p["ram_gb"], "GB", path_of(p))
        return
    if cmd == "auto-add":
        from .onboard import suggest

        s = Store(resolve(args.path))
        try:
            alias, p = suggest(s.validate(), data, args.alias, args.ram_gb)
            context(s, p)
            print(
                f"{s.family} -> {alias} | port {p['port']} | {p['ram_gb']} GB target | input {p['input']} | output {p['output']}"
            )
            if args.dry_run:
                print("Preview only. No profile saved.")
            else:
                data[alias] = p
                save(PROFILES, data)
                print(f"Saved. Check with ./badger verify {alias} and ./badger plan {alias}")
        finally:
            s.close()
        return
    alias = args.model
    if cmd == "add":
        if alias in data or args.port in [v["port"] for v in data.values()]:
            raise ValueError("Use a new model ID and unused profile port")
        root = resolve(args.path)
        s = Store(root).validate()
        if s.family in ("qwen4_exp", "qwen4_moe"):
            default_input, output = flash_next.profile_limits(s.cfg, args.output)
        else:
            default_input = 32768
            output = args.output if args.output is not None else 4096
        p = dict(
            path=str(root),
            ram_gb=args.ram_gb,
            mode=args.mode,
            port=args.port,
            input=args.input if args.input is not None else default_input,
            output=output,
            batch=args.batch if args.batch is not None else s.adapter.batch,
        )
        context(s, p)
        data[alias] = p
        validate_profiles(data)
        save(PROFILES, data)
        print("Added", alias, "to", PROFILES)
        return
    alias = resolve_alias(alias, data)
    if alias not in data:
        raise ValueError(unknown(alias, data))
    p = data[alias]
    if cmd == "status":
        from .budget import report

        return report(alias)
    if cmd == "set-ram":
        if args.ple_shards is not None:
            from .config import config
            if not 0 <= args.ple_shards <= 128 or config(path_of(p))["model_type"] != "qwen4_exp":
                raise ValueError("--ple-shards requires Flash Next and a count from 0 to 128")
            p["ple_ram_shards"] = args.ple_shards
        p["ram_gb"] = args.gb
        validate_profiles(data)
        save(PROFILES, data)
        print("Saved", alias, args.gb, "GB")
        return
    if cmd == "vscode" and args.remove:
        print(register(alias, p, False, True, args.dry_run))
        return
    if getattr(args, "output_tokens", None) is not None:
        p = dict(p, output=args.output_tokens)
        validate_profiles({alias: p})
    s = Store(path_of(p)).validate()
    context(s, p)
    try:
        if cmd == "ane-trial":
            from .ane_trials import run
            return run(s, alias, p, args.trial)
        if cmd == "vscode":
            print(register(alias, p, s.adapter.tools, False, args.dry_run, family=s.family))
        elif cmd == "verify":
            if s.family == "inkling_mm_model":
                from .adapters.inkling import verify
                return verify(s)
            if s.family == "deepseek_v41":
                from .adapters.deepseek_v41 import verify

                return verify(s)
            from .engine import verify

            if args.optimize:
                from .optimization import describe, select
                if s.family == "qwen4_exp":
                    raise ValueError("Flash Next uses its own mapped worker. Use plan and run.")
                s.policy = select(s, "hybrid", args.optimize)
                for line in describe(s, s.policy):
                    print(line, file=sys.stderr)
            verify(s)
        else:
            from .planning import choose

            ram = args.ram_gb if args.ram_gb is not None else p["ram_gb"]
            validate_profiles({alias: dict(p, ram_gb=ram)})
            requested = args.mode or p.get("mode", "auto")
            flash_presets.configure(args, s)
            if args.preset and s.family == "qwen4_exp":
                print(flash_presets.describe(args.preset), file=sys.stderr)
            if args.draft_shortlist and not args.m5_matmul:
                raise ValueError("--draft-shortlist requires --m5-matmul draft, heads or full")
            if args.m5_experts and args.paired_experts:
                raise ValueError("Choose either --m5-experts or --paired-experts")
            if args.m5_matmul == "full" and args.activations == "int8":
                raise ValueError("--m5-matmul full uses FP16 tensor inputs and conflicts with --activations int8")
            kernels = [key for key, enabled in (
                ("BADGER_FLASH_PAIR", args.paired_experts),
                ("BADGER_FLASH_WIDE", args.wide_verify),
                ("BADGER_FLASH_INT8", args.activations == "int8"),
                ("BADGER_FLASH_M5", args.m5_matmul == "full"),
                ("BADGER_FLASH_M5_DRAFT", args.m5_matmul == "draft"),
                ("BADGER_FLASH_M5_HEADS", args.m5_matmul == "heads"),
                ("BADGER_FLASH_M5_MOE", args.m5_experts),
                ("BADGER_FLASH_SHORT", args.draft_shortlist),
                ("BADGER_FLASH_DRAFT_Q8", args.draft_q8),
            ) if enabled]
            if kernels and args.dflash2 is None:
                raise ValueError("Experimental verification kernels require native Swift --dflash2 DIR")
            if args.verify_rows and args.dflash2 is None:
                if s.family != "deepseek_v41" or not args.mtp_depth:
                    raise ValueError("--verify-rows requires --dflash2 or DeepSeek V4.1 with --mtp-depth")
                if args.verify_rows == "all":
                    raise ValueError("DeepSeek V4.1 supports --verify-rows auto or measured")
                s.measured_rows = args.verify_rows == "measured"
            if s.family == "deepseek_v41":
                if getattr(args, "estimate_q4", False) or getattr(args, "probe_io", False):
                    raise ValueError("V4.1 already uses MXFP4 expert paging")
            if getattr(args, "estimate_q4", False):
                if args.dflash2 is not None:
                    raise ValueError("--dflash2 needs a real Flash Next Q4 checkpoint")
                if (args.max_concurrent_requests > 1 or args.ane_layers
                        or args.ane_prefetch is not None or args.ane_draft):
                    raise ValueError("Use a real checkpoint to plan batching or ANE")
                if args.probe_io or args.optimize == "off" or args.mtp_depth is not None or args.muse_draft is not None:
                    raise ValueError("Q4 estimation accepts only placement and automatic optimization flags")
                from .planning import forecast_q4
                for line in forecast_q4(s, p, requested, ram):
                    print(line)
                return
            swift = getattr(args, "swift", False)
            s.concurrency = getattr(args, "max_concurrent_requests", 1)
            s.ane_layers = getattr(args, "ane_layers", 0)
            s.ane_prefetch = args.ane_prefetch or 0
            s.ane_draft = args.ane_draft
            s.flash_ssd = args.ane_prefetch is not None or args.ane_draft
            mlx_only = s.concurrency > 1 or s.ane_layers != 0 or s.flash_ssd
            if args.dflash2 is not None and s.family == "qwen4_moe":
                from .adapters.qwen4_moe import dflash2_weights
                if (kernels or swift or mlx_only or args.mtp_depth is not None
                        or args.optimize == "off" or args.verify_rows == "measured"):
                    raise ValueError("Qwen4 DFlash2 requires native MLX, one request, auto or all "
                                     "verification and no MTP, ANE or Swift options")
                s.qwen4_dflash = dflash2_weights(args.dflash2)
                s.native_fast = True
                s.adaptive_rows = args.verify_rows != "all"
            elif args.dflash2 is not None:
                if (s.family != "qwen4_exp" or s.cfg.get("quantization", {}).get("bits") != 4
                        or mlx_only or args.mtp_depth is not None or args.optimize == "off"):
                    raise ValueError("--dflash2 requires Swift Flash Next Q4 without --mtp-depth, "
                                     "batching, ANE, SSD paging or --optimize off")
                s.dflash2 = flash_next.dflash2_weights(args.dflash2)
                s.adaptive_rows = args.verify_rows in ("auto", "measured")
                s.measured_rows = args.verify_rows == "measured"
                s.flash_kernels = kernels
            if s.flash_ssd:
                if s.family != "qwen4_exp" or requested == "resident" or swift or args.mtp_depth:
                    raise ValueError("ANE prefetch and drafting require Flash Next auto/hybrid without Swift MTP")
                if s.concurrency != 1 or s.ane_layers:
                    raise ValueError("Flash Next SSD mode needs a single request and --ane-layers 0")
            elif mlx_only:
                if swift or requested == "hybrid" or s.family not in ("qwen3_next", "qwen4_exp", "qwen4_moe"):
                    raise ValueError("Batching requires MLX Qwen3-Next, Qwen4-35B or Flash Next Q4")
                if s.family == "qwen4_moe" and s.ane_layers:
                    raise ValueError("Qwen4-35B batching does not support ANE layers")
                if s.family in ("qwen4_exp", "qwen4_moe") and args.mtp_depth:
                    raise ValueError("Flash Next and Qwen4 batching require --mtp-depth 0")
                if not 0 <= s.ane_layers <= len(s.layouts):
                    raise ValueError(f"--ane-layers must be 0..{len(s.layouts)}")
                if s.family == "qwen3_next":
                    requested = "resident"
                print(f"MLX resident | concurrency {s.concurrency} | ANE layers {s.ane_layers}",
                      file=sys.stderr)
            lookup = getattr(args, "lookup", 0)
            pattern = getattr(args, "pattern", 0)
            compact = _compact_agent(args, s.family)
            s.reasoning_effort = getattr(args, "reasoning_effort", None)
            if s.reasoning_effort and s.family not in ("qwen4_exp", "qwen4_moe"):
                raise ValueError("--reasoning-effort requires Flash Next or Qwen4-35B")
            if ((s.family == "qwen4_moe" and s.reasoning_effort == "medium")
                    or (s.family == "qwen4_exp" and s.reasoning_effort == "high")):
                raise ValueError(f"Unsupported reasoning effort for {s.family}")
            s.draft = args.muse_draft or 0
            if s.draft and s.family != "muse_spark":
                raise ValueError("--muse-draft requires Muse Spark")
            depth = getattr(args, "mtp_depth", None)
            if s.family == "qwen4_exp":
                if lookup or pattern:
                    raise ValueError("Flash Next uses --mtp-depth instead of lookup or pattern")
                if depth and args.optimize == "off":
                    raise ValueError("--mtp-depth conflicts with --optimize off")
                s.mtp_depth = (0 if args.optimize == "off" else 4) if depth is None else depth
                swift = not mlx_only
                if mlx_only or args.dflash2 is not None:
                    s.mtp_depth = 0
            elif s.family == "qwen4_moe":
                if swift or lookup or pattern or (depth and args.optimize == "off"):
                    raise ValueError("Qwen4-35B uses MLX MTP")
                default_depth = 0 if args.optimize == "off" or args.dflash2 or mlx_only else 3
                s.mtp_depth = default_depth if depth is None else depth
            elif s.family == "deepseek_v41" and depth is not None:
                from .adapters.deepseek_v41 import check_depth

                if swift:
                    raise ValueError("DeepSeek DSpark uses the offloaded Metal adapter without --swift")
                if depth and args.optimize == "off":
                    raise ValueError("DeepSeek DSpark requires --optimize auto")
                check_depth(s, depth)
                s.mtp_depth = depth
            elif depth is not None:
                raise ValueError("--mtp-depth requires Flash Next, Qwen4-35B or DeepSeek V4.1")
            elif swift:
                if s.family != "qwen3_next" or requested == "hybrid":
                    raise ValueError("--swift requires resident Qwen3-Next 4-bit or 8-bit")
                requested = "resident"
            if swift and s.family == "qwen3_next" and args.optimize == "off":
                raise ValueError("--swift conflicts with --optimize off")
            plan = choose(s, p, requested, ram, optimize=args.optimize == "auto")
            if s.family == "inkling_mm_model":
                if getattr(args, "probe_io", False):
                    raise ValueError("Inkling uses its own slot reader")
                from .adapters.inkling import capacity
                print(f"Inkling REAP25 | {capacity(s, plan)}/192 expert slots per layer", file=sys.stderr)
            if (args.optimize and s.family not in ("deepseek_v41", "inkling_mm_model")
                    and plan.mode not in ("flash-mlx", "flash-ssd")):
                from .optimization import describe, select
                s.policy = select(s, plan.mode, "off" if mlx_only else args.optimize, args.muse_draft, swift)
                swift = s.policy.path.startswith("Swift ")
                s.draft = s.policy.draft
                for line in describe(s, s.policy, plan):
                    print(line, file=sys.stderr)
            for flag, value in (("lookup", lookup), ("pattern", pattern)):
                if flag == "lookup" and s.family == "deepseek_v41":
                    if not 0 <= value <= 15 or (value and args.optimize != "auto"):
                        raise ValueError("DeepSeek --lookup requires --optimize auto and 0..15")
                    continue
                if not 0 <= value <= 256 or (value and not swift):
                    raise ValueError(f"--{flag} requires Swift decode and an integer from 0 to 256")
            if getattr(args, "probe_io", False):
                if args.optimize != "auto" or not getattr(getattr(s, "policy", None), "reader", False):
                    raise ValueError("--probe-io requires --optimize auto with a native hybrid reader")
                from .muse_io import load_reader
                from .optimization import tune_io
                tune_io(s, load_reader(), lambda msg: print(msg, file=sys.stderr))
            print(
                f"{alias} | weights {s.total / 1e9:.2f} GB | base {s.base / 1e9:.2f} GB | target {ram} GB | usable {plan.usable / 1e9:.2f} GB",
                file=sys.stderr,
            )
            if s.family == "qwen4_moe":
                backend = f"MLX MTP depth {s.mtp_depth}"
                if getattr(s, "qwen4_dflash", None):
                    backend = "Badger MLX DFlash2 | " + ("adaptive" if s.adaptive_rows else "8 rows")
                elif getattr(s, "native_fast", False):
                    backend += " | Badger fast, adaptive copy"
                print(f"Qwen4-35B | {backend} | mapped PLE {s.ple_bytes/1e9:.2f} GB | "
                      f"estimated working set {plan.resident/1e9:.2f} GB", file=sys.stderr)
            elif s.family == "qwen4_exp":
                if getattr(s, "q8_slots", 0):
                    print(f"Swift Q8 {s.q8_slots}/512 experts per layer | "
                          f"resident weights {(s.total-s.ple_bytes-s.q8_offloaded)/1e9:.2f} GB | "
                          f"paged experts {s.q8_offloaded/1e9:.2f} GB", file=sys.stderr)
                if s.flash_ssd:
                    print(f"Flash SSD | {s.ssd_slots}/512 slots per layer | "
                          f"ANE lookahead {s.ane_prefetch} | draft {s.ane_draft}", file=sys.stderr)
                backend = "MLX" if mlx_only else "Swift"
                draft_label = ("DFlash2, 7 proposals" if args.dflash2 is not None
                               else f"MTP depth {s.mtp_depth}")
                if getattr(s, "adaptive_rows", False):
                    policy = "measured" if s.measured_rows else "adaptive"
                    draft_label = f"DFlash2, {policy} verification up to 7 proposals"
                if kernels:
                    draft_label += " | experimental " + ", ".join(k.removeprefix("BADGER_FLASH_") for k in kernels)
                print(f"{backend} Flash Next | PLE in RAM {s.ple_ram_bytes / 1e9:.2f} GB | "
                      f"PLE mapped {(s.ple_bytes - s.ple_ram_bytes) / 1e9:.2f} GB | "
                      f"estimated working set {plan.resident / 1e9:.2f} GB | "
                      f"usable {plan.usable / 1e9:.2f} GB | {draft_label}", file=sys.stderr)
            else:
                print(
                    f"Estimated startup GB | resident {plan.resident / 1e9:.2f} | hybrid {plan.hybrid / 1e9:.2f} | {requested} -> {plan.mode} ({plan.reason})",
                    file=sys.stderr,
                )
            if cmd == "plan":
                return
            if cmd == "serve" and s.family in COMPACT_FAMILIES:
                print(f"Compact agent mode: {'on' if compact else 'off'}", file=sys.stderr)
            from .server import start

            start(
                alias,
                p,
                s,
                plan,
                getattr(args, "prompt", None),
                getattr(args, "tokens", 0),
                token(alias) if cmd == "serve" else None,
                getattr(args, "vscode", False),
                swift,
                lookup,
                compact,
                pattern,
            )
    finally:
        s.close()


if __name__ == "__main__":
    try:
        main()
    except (
        ValueError,
        KeyError,
        OSError,
        RuntimeError,
        MemoryError,
        ImportError,
        struct.error,
    ) as exc:
        sys.exit(f"Badger: {exc}")
