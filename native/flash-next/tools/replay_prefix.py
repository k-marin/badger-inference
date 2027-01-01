"""Replay a saved bench.py response as the same teacher-forced token sequence.

This diagnostic influences branch selection with the known reference. Never
report its elapsed time or coverage as free-running generation performance.
The output includes aggregate counts, row costs and ranks, never token IDs.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess


def parse_round(line, start, remaining):
    _, *fields = line.split(maxsplit=10)
    start_at, rows, primary, depth, hits, emitted, recovered, disagreements = map(int, fields[:8])
    ms = float(fields[8])
    ranks = json.loads(fields[9])
    anchor_only = remaining == 1 and rows == 1 and primary == depth == 0
    if (start != start_at or not (anchor_only or 2 <= rows <= 16 and 1 <= primary < rows)
            or not 0 <= hits <= depth <= min(7, remaining) or not 0 <= recovered <= hits
            or emitted != min(hits + 1, remaining) or not 0 <= disagreements <= emitted
            or not math.isfinite(ms) or ms < 0 or len(ranks) != min(7, remaining)
            or any(type(r) is not int or not -1 <= r <= 16 for r in ranks)):
        raise ValueError("Malformed replay telemetry")
    rank = ranks[hits] if hits < len(ranks) else None
    if hits == remaining or (hits == depth and hits < 7 and emitted == remaining):
        outcome = "end"
    elif hits == 7:
        outcome = "full_block"
    elif hits == depth:
        outcome = "cut_correct" if rank == 1 else "cut_incorrect"
    elif rank == -1:
        outcome = "outside_shortlist"
    elif rank == 0:
        outcome = "outside_top16"
    else:
        outcome = "unselected_candidate"
    return dict(start=start, rows=rows, primary_depth=primary, selected_depth=depth,
                accepted=hits, emitted=emitted, rescued=recovered, target_mismatches=disagreements,
                verify_ms=ms, outcome=outcome, next_rank=rank, ranks=ranks)


def read_trace(lines, count):
    initial = None
    rounds = []
    start = 1
    for raw in lines:
        line = raw.strip()
        if line.startswith("replayStart "):
            initial = int(line.split()[1])
        elif line.startswith("replay "):
            record = parse_round(line, start, count - start)
            start += record["emitted"]
            rounds.append(record)
        elif line == "done":
            if initial not in (0, 1) or start != count:
                raise ValueError("Incomplete forced-prefix replay")
            return dict(
                cycles=len(rounds),
                emitted_after_first=start-1,
                rows=sum(r["rows"] for r in rounds),
                target_mismatches=initial + sum(r["target_mismatches"] for r in rounds),
                rescued=sum(r["rescued"] for r in rounds),
                outcomes=dict(Counter(r["outcome"] for r in rounds)),
                miss_ranks=dict(Counter(r["next_rank"] for r in rounds
                                        if r["accepted"] < r["selected_depth"])),
                median_verify_ms={n: round(median(r["verify_ms"] for r in rounds if r["rows"] == n), 4)
                                  for n in sorted({r["rows"] for r in rounds})},
                rounds=rounds)
        elif not line.startswith("prefill "):
            raise ValueError("Unexpected worker output. Rebuild the Flash Next worker for replay.")
    raise RuntimeError("Worker stopped during replay")


def references(model, captures, task, repeat, count):
    from transformers import AutoTokenizer
    from bench_prompts import TASKS
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True, trust_remote_code=False)
    records = json.loads(captures.read_text())
    for name in TASKS if task == "all" else [task]:
        matches = [r for r in records if r["task"] == name and r["repeat"] == repeat]
        if len(matches) != 1 or matches[0].get("thinking_chars", 0):
            raise ValueError(f"Need one non-thinking bench.py capture for {name}, repeat {repeat}")
        prompt = tokenizer.apply_chat_template(
            [dict(role="user", content=TASKS[name])], tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=False)
        text = matches[0]["text"]
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) != matches[0]["visible"] or tokenizer.decode(ids) != text:
            raise ValueError("Reference text did not round-trip through the target tokenizer")
        if count is not None and not 2 <= count <= len(ids):
            raise ValueError("Count must be between two and the reference length")
        yield name, list(prompt), ids[:count]


def run(worker, model, draft, bench, task, repeat, count, output):
    requests = list(references(model, bench, task, repeat, count))
    env = dict(os.environ, BADGER_REPLAY="1", BADGER_PROFILE="0", BADGER_PREFIX_CACHE="0",
               BADGER_FLASH_DISK_PREFIX="0", BADGER_FLASH_DFLASH2_FILE=str(draft / "model.safetensors"),
               BADGER_FLASH_PAIR="1", BADGER_FLASH_M5_HEADS="1", BADGER_FLASH_SHORT="1",
               BADGER_FLASH_DRAFT_Q8="1", BADGER_REQUIRE_AUTO_ROWS="1", BADGER_DFLASH_FUSED="1",
               BADGER_COMPACT_DELTA="1", BADGER_DFLASH_LOOKUP="0", BADGER_DFLASH_OVERLAP="0",
               BADGER_GPU_PLAN="0", BADGER_TREE_CHECK="0", MLX_MAX_MB_PER_BUFFER="128",
               MLX_MAX_OPS_PER_BUFFER="16")
    for key in ("BADGER_COLUMN_MOE", "BADGER_DIRECT_METAL", "BADGER_COMPACT_THREE",
                "BADGER_TILED_HEAD", "BADGER_WIDE_SHORTLIST"):
        env.setdefault(key, "1")
    results = []
    with subprocess.Popen([str(worker), str(model)], env=env, text=True,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        if not proc.stdout.readline().startswith("ready"):
            raise RuntimeError("Replay worker failed at startup")
        for name, prompt, ids in requests:
            request = dict(prompt=prompt, count=len(ids), replay=ids, depth=7, adaptiveRows=True, stops=[])
            proc.stdin.write(json.dumps(request) + "\n")
            proc.stdin.flush()
            stats = read_trace(proc.stdout, len(ids))
            rounds = stats.pop("rounds")
            reference = hashlib.sha256(json.dumps([prompt, ids]).encode()).hexdigest()
            result = dict(task=name, reference_sha256=reference, **stats)
            results.append(dict(**result, rounds=rounds))
            print(json.dumps(result), flush=True)
        proc.stdin.close()
        if proc.wait(timeout=60):
            raise RuntimeError("Replay worker failed")
    if output:
        output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("draft", type=Path)
    parser.add_argument("bench", type=Path, help="Raw bench.py JSON containing generated text")
    parser.add_argument("--task", choices=("csv", "swift", "todo", "all"), default="csv")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--count", type=int)
    parser.add_argument("--output", type=Path, help="Save per-cycle diagnostics")
    parser.add_argument("--worker", type=Path, default=Path(__file__).resolve().parents[2] /
                        ".build-flash-next/BadgerSwift")
    run(**vars(parser.parse_args()))
