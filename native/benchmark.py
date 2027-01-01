"""Single-model, fixed-length GPU benchmark. Each process owns its own weights."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter, sleep

from badger_inference.checkpoint import Store
from badger_inference.config import path_of, profiles
from badger_inference.listing import server_state
from badger_inference.planning import choose

BINARY = Path(__file__).parent / ".build-xcode/Build/Products/Release/BadgerSwift"
PROMPT = "Write a Swift function that merges two sorted arrays of integers. Include comments and a complete example."


def python_runs(job, store, plan, alias):
    import mlx.core as mx
    from badger_inference import server
    from badger_inference.engine import load
    from mlx_lm.models.cache import make_prompt_cache

    model = load(store, alias, plan, False)
    server.model, server.store, server.BATCH = model, store, 2048

    def measure(pipelined):
        if pipelined:
            cache = make_prompt_cache(model)

            def step(x):
                return mx.argmax(model(x.reshape(1, -1), cache=cache)[0, -1]).astype(
                    mx.int32
                )

            start = perf_counter()
            token = step(mx.array(job["prompt"]))
            tokens = [token.item()]
            first = perf_counter()
            pending = step(token)
            mx.async_eval(pending)
            for _ in range(2, job["count"]):
                token = pending
                pending = step(token)
                mx.async_eval(pending)
                tokens.append(token.item())
            tokens.append(pending.item())
        else:
            prefix = server.Prefix()
            prefix.reset()
            start = perf_counter()
            tokens = [mx.argmax(prefix.feed(job["prompt"])).item()]
            first = perf_counter()
            for _ in range(1, job["count"]):
                tokens.append(mx.argmax(prefix.feed([tokens[-1]])).item())
        return {
            "first": first - start,
            "decode": perf_counter() - first,
            "tokens": tokens,
        }

    runs = {"badger": [], "python-async": []}
    for i in range(job["repeats"] + 1):
        for name in list(runs) if i % 2 == 0 else list(reversed(runs)):
            runs[name].append(measure(name == "python-async"))
    print(json.dumps(runs))


def summarize(name, runs, ref):
    if any(len(r["tokens"]) != len(ref) for r in runs):
        raise ValueError("Unexpected output length")
    warm = runs[1:]
    mismatch = next(
        (i for i, t in enumerate(ref) if any(r["tokens"][i] != t for r in runs)), None
    )
    speed = (len(ref) - 1) / median(r["decode"] for r in warm)
    print(
        f"{name:14} first {median(r['first'] for r in warm) * 1000:7.1f} ms   decode {speed:6.2f} tok/s   "
        + ("IDs match" if mismatch is None else f"IDs diverge at token {mismatch + 1}")
    )
    return speed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("alias", nargs="?", default="NexVeridian-Qwen3-Coder-Next-8bit")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--generate",
        action="store_true",
        help="stream a single Swift completion instead of timing",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="experimentally cast Swift BF16 tensors to FP16 in memory",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="profile Swift CPU time and token readback depth without loading Python weights",
    )
    parser.add_argument(
        "--tune-metal",
        action="store_true",
        help="use larger Metal command buffers for the Swift and Python workers",
    )
    parser.add_argument(
        "--fused",
        action="store_true",
        help="opt into Qwen Coder 4-bit or 8-bit Metal decode, FP16 and tuned buffers for both workers",
    )
    parser.add_argument(
        "--compare-metal", action="store_true",
        help="compare fused Swift baseline with local SwiftMetal expert projections",
    )
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--python-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.compare_metal:
        if args.profile or args.generate or args.python_worker:
            parser.error("--compare-metal needs a standalone benchmark")
        args.fused = True
    if args.fused:
        args.fp16 = True
        args.tune_metal = True
    if args.profile and args.generate:
        parser.error("Choose profiling or generation")
    if not 2 <= args.tokens <= 512 or not 1 <= args.repeats <= 20:
        parser.error("Choose 2–512 tokens and 1–20 repeats")
    if args.alias not in profiles():
        parser.error("Unknown Badger alias")
    p = profiles()[args.alias]
    if server_state(args.alias) != "stopped":
        parser.error(
            "Stop the selected server first to avoid a second weight allocation"
        )
    s = Store(path_of(p)).validate()
    if s.family != "qwen3_next":
        parser.error("This benchmark supports Qwen3-Next only")
    plan = choose(s, p, "resident", p["ram_gb"])
    if args.fused and (
        len(s.layouts) != 48
        or {x[:3] for x in s.layouts.values()} != {(512, 2048, 512)}
        or any(
            s.quant(k + part + "_proj") not in ({"bits": 4, "group_size": 64}, {"bits": 8, "group_size": 64})
            for k in s.layouts
            for part in ("gate", "up", "down")
        )
    ):
        parser.error(
            "--fused requires the Qwen3-Coder-Next 4-bit or 8-bit layout with group size 64"
        )
    if args.python_worker:
        return python_runs(json.load(sys.stdin), s, plan, args.alias)
    if not BINARY.exists():
        parser.error("Run ./build first")
    from badger_inference.adapters.qwen import prepare
    from transformers import AutoTokenizer

    chat = AutoTokenizer.from_pretrained(
        str(s.root), local_files_only=True, trust_remote_code=False
    )
    ids, _, _ = prepare(chat, {"messages": [{"role": "user", "content": args.prompt}]})
    if not 1 <= len(ids) <= min(p["input"], 2048):
        parser.error("Prompt must fit one batch (up to 2048 tokens)")
    job = {
        "directory": str(s.root),
        "prompt": ids,
        "count": args.tokens,
        "repeats": args.repeats,
        "wired": plan.resident,
        "fp16": args.fp16,
        "fused": args.fused,
    }
    # These thresholds control command submission, not allocation limits.
    # Set them before either worker initializes MLX. Leave the parent untouched.
    env = os.environ.copy()
    if args.tune_metal:
        env.update(MLX_MAX_MB_PER_BUFFER="4096", MLX_MAX_OPS_PER_BUFFER="128")
    if args.generate:
        eos = s.cfg.get("eos_token_id", chat.eos_token_id)
        job["stops"] = eos if isinstance(eos, list) else [eos]
        with subprocess.Popen(
            [BINARY], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        ) as proc:
            proc.stdin.write(json.dumps(job))
            proc.stdin.close()
            result = []
            emitted = ""
            for line in proc.stdout:
                result.append(int(line))
                text = chat.decode(result, skip_special_tokens=True)
                if not text.endswith("\ufffd") and text.startswith(emitted):
                    print(text[len(emitted) :], end="", flush=True)
                    emitted = text
            print()
            if proc.wait():
                raise RuntimeError("Swift generation failed")
        return
    print(
        f"{len(ids)} input IDs, {args.tokens} fixed output steps, one warm-up + {args.repeats} timed runs per configuration"
    )

    def execute(command):
        return subprocess.check_output(
            command, input=json.dumps(job), text=True, env=env
        )

    mismatch = False
    if args.compare_metal:
        job["compareMetal"] = True
        samples = [json.loads(line) for line in execute([BINARY]).splitlines()
                   if line.startswith("{")]
        results = {"swift-metal": samples}
        if not samples or samples[0].get("metalRows") != 0:
            raise ValueError("Missing SwiftMetal baseline. Rebuild the native binary.")
        reference = samples[0]["tokens"]
        print("rows   tok/s    change   token IDs vs. baseline")
        for width in (0, 2, 4, 8):
            runs = [r for r in samples if r["metalRows"] == width]
            if len(runs) != args.repeats + 1 or any(len(r["tokens"]) != args.tokens for r in runs):
                raise ValueError("Missing SwiftMetal samples or token IDs")
            speed = (args.tokens - 1) / median(r["decode"] for r in runs[1:])
            if width == 0:
                baseline = speed
            match = all(r["tokens"] == reference for r in runs)
            mismatch |= not match
            label = str(width) if width else "base"
            print(f"{label:>4} {speed:7.2f} {speed / baseline - 1:+9.2%}   "
                  f"{'match' if match else 'DIFFER'}")
    elif args.profile:
        job["profile"] = True
        samples = [
            json.loads(line)
            for line in execute([BINARY]).splitlines()
            if line.startswith("{")
        ]
        if len(samples) != 1 + 4 * args.repeats:
            raise ValueError(
                "Missing Swift profile samples. Rebuild the native binary."
            )
        results = {"swift-profile": samples}
        print(
            "Median ms per generated token after the first. CPU sums all process threads."
        )
        print("depth  tok/s   graph   submit   read   CPU    token IDs vs. warm-up")
        for depth in (0, 1, 2, 4):
            rows = [s for s in samples[1:] if s["depth"] == depth]
            if len(rows) != args.repeats:
                raise ValueError("Missing depth samples")

            def ms(key, rows=rows):
                return median(r[key] for r in rows) * 1000 / (args.tokens - 1)

            match = all(s["tokens"] == samples[0]["tokens"] for s in rows)
            print(
                f"{depth:5d} {1000 / ms('decode'):6.2f} {ms('graph'):7.2f} {ms('submit'):8.2f} {ms('read'):6.2f} {ms('cpu'):6.2f}   {'match' if match else 'DIFFER'}"
            )
    else:
        results = compare(execute, args, s, p, chat)
    if args.output:
        with args.output.open("x") as f:
            json.dump(
                {
                    "alias": args.alias,
                    "input_ids": ids,
                    "swift_fp16": args.fp16,
                    "fused": args.fused,
                    "tuned_metal": args.tune_metal,
                    "runs": results,
                },
                f,
                indent=2,
            )
    if mismatch:
        raise SystemExit("Token mismatch in SwiftMetal comparison")


def compare(execute, args, s, p, chat):
    results = json.loads(
        execute([sys.executable, "-u", __file__, args.alias, "--python-worker"])
    )
    ref = results["badger"][1]["tokens"]
    for name, runs in results.items():
        summarize(name, runs, ref)
    print("Reference:", chat.decode(ref)[:180])
    # macOS can finish reclaiming Metal buffers after the child exits.
    for attempt in range(31):
        try:
            choose(s, p, "resident", p["ram_gb"])
            break
        except MemoryError:
            if attempt == 30:
                raise
            if attempt == 0:
                print("Waiting for macOS to reclaim the Python weights...")
            sleep(1)
    print("Loading Swift...")
    results["swift"] = [
        json.loads(line)
        for line in execute([BINARY]).splitlines()
        if line.startswith("{")
    ]
    if len(results["swift"]) != args.repeats + 1:
        raise ValueError("Missing Swift samples")
    summarize("swift-fused" if args.fused else "swift", results["swift"], ref)
    return results


if __name__ == "__main__":
    try:
        main()
    except (
        RuntimeError,
        MemoryError,
        ValueError,
        OSError,
        subprocess.CalledProcessError,
    ) as exc:
        sys.exit(str(exc))
