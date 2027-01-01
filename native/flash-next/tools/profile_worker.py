"""Trace a short greedy code completion through the local Q4 worker."""
import argparse
import json
import os
from pathlib import Path
import subprocess


def run(worker, model, draft, mode, count, trace):
    env = dict(os.environ, BADGER_GPU_TRACE=mode, BADGER_PROFILE="1",
               BADGER_FLASH_DFLASH2_FILE=str(draft / "model.safetensors"),
               BADGER_FLASH_PAIR="1", BADGER_FLASH_M5_HEADS="1",
               BADGER_FLASH_SHORT="1", BADGER_FLASH_DRAFT_Q8="1",
               BADGER_REQUIRE_AUTO_ROWS="1", BADGER_DFLASH_FUSED="1",
               BADGER_COMPACT_DELTA="1", BADGER_FLASH_DISK_PREFIX="0",
               BADGER_PREFIX_CACHE="0", MLX_MAX_MB_PER_BUFFER="128",
               MLX_MAX_OPS_PER_BUFFER="16")
    # Token IDs for an indented Python factorial function signature.
    prompt = [727, 51184, 1393, 1590, 198, 257]
    request = dict(prompt=prompt, count=count, stops=[], depth=7, adaptiveRows=True)
    with trace.open("x") as log, subprocess.Popen(
            [str(worker), str(model)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=log, env=env, text=True) as proc:
        if proc.stdout.readline().strip() != "ready":
            raise RuntimeError(f"Worker startup failed, see {trace}")
        for _ in range(2):
            proc.stdin.write(json.dumps(request) + "\n")
            proc.stdin.flush()
            tokens = []
            for line in proc.stdout:
                if line.strip() == "done":
                    break
                if line.startswith("prefill "):
                    continue
                tokens.append(int(line))
            if len(tokens) != count:
                raise RuntimeError(f"Incomplete generation, see {trace}")
            print(json.dumps(tokens), flush=True)
        proc.stdin.close()
        if proc.wait(timeout=60):
            raise RuntimeError(f"Worker failed, see {trace}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("draft", type=Path)
    parser.add_argument("mode", choices=("stages", "timeline"))
    parser.add_argument("trace", type=Path)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--worker", type=Path, default=Path(__file__).resolve().parents[2] /
                        ".build-flash-next/BadgerSwift")
    run(**vars(parser.parse_args()))
