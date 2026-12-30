"""Single-flight token stream from a persistent local Swift worker."""

import json
import os
import subprocess
from pathlib import Path

from .budget import ResidentBudget


class SwiftWorker:
    def __init__(self, store, alias, plan, batch, live=True, window=None):
        binary = (
            Path(__file__).resolve().parents[1]
            / "native/.build-xcode/Build/Products/Release/BadgerSwift"
        )
        self.flash_next = store.family == "qwen4_exp"
        self.dflash = not self.flash_next and os.environ.get("BADGER_DFLASH") == "1"
        if self.flash_next:
            binary = Path(__file__).resolve().parents[1] / "native/.build-flash-next/BadgerSwift"
            if getattr(store, "q8_slots", 0):
                binary = binary.with_name("BadgerSwiftQ8")
            if not binary.is_file():
                raise ValueError("Build Flash Next with ./native/flash-next/build")
        environment = dict(
            os.environ,
            MLX_MAX_MB_PER_BUFFER="128" if self.flash_next else "4096",
            MLX_MAX_OPS_PER_BUFFER="16" if self.flash_next else "128",
        )
        if self.flash_next:
            slots = getattr(store, "q8_slots", 0)
            environment.pop("BADGER_FLASH_Q8_SLOTS", None)
            if slots:
                if environment.get("BADGER_FLASH_FAST") == "1":
                    raise ValueError("Q8 paging requires full target verification")
                environment["BADGER_FLASH_Q8_SLOTS"] = str(slots)
                environment.setdefault("BADGER_ADAPTIVE_MTP", "1")
            # macOS may release a standing Metal residency request after GPU idle.
            environment.setdefault("MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS", "500")
            environment["BADGER_FLASH_REPORT_LIMITS"] = "1"
            if not slots:
                environment["BADGER_FLASH_Q4_TARGET_BYTES"] = str(min(plan.gb * 10**9, plan.usable))
            # Shortlist drafts only. Keep full target verification and honor overrides.
            if environment.get("BADGER_EXPERTS", "grouped") == "grouped" and environment.get("BADGER_FLASH_FAST") != "1":
                environment.setdefault("BADGER_DRAFT_HEAD", "shortlist")
            shards = getattr(store, "ple_ram_shards", 0)
            environment["BADGER_FLASH_PLE_SHARDS"] = str(shards)
        if self.dflash:
            import hashlib

            root = Path(__file__).resolve().parents[1] / "native/.build-dflash"
            binary = root / "BadgerSwift"
            draft = root / "model.safetensors"
            if (
                store.root.name != "Qwen3-Coder-Next-8bit"
                or store.cfg.get("quantization", {}).get("bits") != 8
            ):
                raise ValueError("DFlash mode requires Qwen3-Coder-Next-8bit")
            if not binary.is_file() or not draft.is_file():
                raise ValueError("See native/dflash/README.md for DFlash setup")
            with draft.open("rb") as stream:
                if (
                    hashlib.file_digest(stream, "sha256").hexdigest()
                    != "3daba9d790c38c2141376043dd8eff69b3699ea166a5c1003049aed2feb403ef"
                ):
                    raise ValueError("Unrecognized DFlash weights")
            environment["FLASH_FILE"] = str(draft)
            environment.pop("FLASH_REPLAY", None)
        if not binary.is_file():
            raise ValueError("Build the Swift worker with ./native/build first")
        self.store = store
        self.batch = batch
        self.zero = None
        self.proc = subprocess.Popen(
            [str(binary), str(store.root) if self.flash_next else "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=environment,
        )
        try:
            if not self.flash_next:
                self.send(dict(directory=str(store.root), wired=plan.resident, fp16=True,
                               fused=True, prompt=[], count=0, repeats=0))
            ready = self.read()
            if self.flash_next:
                from .adapters.flash_next import MAX_CONTEXT, check_worker

                check_worker(ready, window or MAX_CONTEXT, shards, slots)
            elif ready != "ready":
                raise ValueError("Swift worker failed to start")
            store.budget = ResidentBudget(
                alias, plan.gb, store.total - getattr(store, "q8_offloaded", 0) - getattr(store, "ple_bytes", 0) + getattr(store, "ple_ram_bytes", 0), live
            )
            if self.flash_next:
                store.budget.mode = "flash-next"
            store.budget.worker_pid = self.proc.pid
            store.budget.tick()
        except BaseException:
            self.close()
            raise

    def read(self):
        line = self.proc.stdout.readline()
        if not line:
            raise ValueError("Swift worker stopped. Check the server log.")
        return line.strip()

    def send(self, request):
        self.proc.stdin.write(json.dumps(request) + "\n")
        self.proc.stdin.flush()

    def tokens(self, ids, limit, stops, lookup=0, pattern=0, *, agent=False):
        if self.flash_next:
            from .adapters.flash_next import WORKER_OUTPUT, MAX_CONTEXT, MAX_OUTPUT

            if not 0 < limit <= MAX_OUTPUT or len(ids) + limit > MAX_CONTEXT:
                raise ValueError("Flash Next request exceeds the worker context")
            if limit > WORKER_OUTPUT:
                # Resume from the exact token prefix, without a new chat turn.
                # A short chunk means EOS. Never restart after EOS or cancellation.
                prompt = list(ids)
                remaining = limit
                while remaining:
                    size = min(remaining, WORKER_OUTPUT)
                    start = len(prompt)
                    chunk = self._tokens(prompt, size, stops, lookup, pattern, agent)
                    try:
                        for token in chunk:
                            prompt.append(token)
                            yield token
                    finally:
                        chunk.close()
                    if len(prompt) - start < size:
                        return
                    remaining -= size
                return
        yield from self._tokens(ids, limit, stops, lookup, pattern, agent)

    def _tokens(self, ids, limit, stops, lookup, pattern, agent=False):
        self.send(
            dict(
                prompt=ids,
                **(dict(depth=self.store.mtp_depth, agent=agent) if self.flash_next else {}),
                **(dict(learned=16, threshold=0.60, fusedTrial=True) if self.dflash else {}),
                lookup=0 if self.dflash else lookup,
                pattern=pattern if self.zero is not None and not self.dflash else 0,
                zero=self.zero,
                count=limit,
                batch=self.batch,
                stops=sorted(i for i in stops if i is not None),
            )
        )
        finished = False
        try:
            budget = self.store.budget
            budget.phase = f"prompt 0 of {len(ids)}"
            budget.tick()
            while True:
                line = self.read()
                if line == "done":
                    finished = True
                    return
                if line.startswith("prefill "):
                    count = int(line.split()[1])
                    budget.phase = (
                        "generating" if count == len(ids) else f"prompt {count} of {len(ids)}"
                    )
                    budget.tick()
                    if getattr(self.store, "pulse", None):
                        self.store.pulse()
                else:
                    yield int(line)
        finally:
            if not finished and self.proc.poll() is None:
                self.proc.stdin.write("cancel\n")
                self.proc.stdin.flush()
                while self.read() != "done":
                    pass

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.proc.stdin.close()
        self.proc.stdout.close()
