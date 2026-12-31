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
            dflash2 = getattr(store, "dflash2", None)
            kernels = getattr(store, "flash_kernels", ())
            for key in ("BADGER_FLASH_PAIR", "BADGER_FLASH_WIDE", "BADGER_FLASH_INT8",
                        "BADGER_FLASH_M5", "BADGER_FLASH_M5_DRAFT", "BADGER_FLASH_M5_HEADS", "BADGER_FLASH_M5_MOE",
                        "BADGER_FLASH_SHORT", "BADGER_FLASH_DRAFT_Q8"):
                environment.pop(key, None)
            if kernels and environment.get("BADGER_EXPERTS", "grouped") != "grouped":
                raise ValueError("Experimental verification kernels require grouped experts")
            environment.update(dict.fromkeys(kernels, "1"))
            environment.pop("BADGER_FLASH_DFLASH2_FILE", None)
            auto_rows = bool(dflash2 and getattr(store, "adaptive_rows", False))
            if environment.get("BADGER_DFLASH_TREE") == "1" and not auto_rows:
                raise ValueError("BADGER_DFLASH_TREE requires --dflash2 and --verify-rows auto or measured")
            rows = environment.get("BADGER_DFLASH_TREE_ROWS")
            if rows is not None and (environment.get("BADGER_DFLASH_TREE") != "1"
                                     or rows not in {str(n) for n in range(4, 17)}):
                raise ValueError("BADGER_DFLASH_TREE_ROWS requires BADGER_DFLASH_TREE=1 and 4 to 16 rows")
            if environment.get("BADGER_DFLASH_OVERLAP") == "1" and not dflash2:
                raise ValueError("BADGER_DFLASH_OVERLAP requires --dflash2")
            environment.pop("BADGER_REQUIRE_AUTO_ROWS", None)
            if auto_rows:
                measured = getattr(store, "measured_rows", False)
                environment["BADGER_REQUIRE_AUTO_ROWS"] = "measured" if measured else "1"
                environment.setdefault("BADGER_DFLASH_FUSED", "1")
            if dflash2:
                environment["BADGER_FLASH_DFLASH2_FILE"] = str(dflash2)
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
            if (not dflash2 and environment.get("BADGER_EXPERTS", "grouped") == "grouped"
                    and environment.get("BADGER_FLASH_FAST") != "1"):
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

                if kernels:
                    flags = " kernels=" + ",".join(kernels)
                    if not ready.endswith(flags):
                        raise ValueError("Requested Metal kernels need ./native/flash-next/build")
                    ready = ready.removesuffix(flags)
                if auto_rows:
                    suffix = " measured" if measured else " auto"
                    if not ready.endswith(" dflash2" + suffix):
                        raise ValueError("Adaptive verification needs ./native/flash-next/build")
                    ready = ready.removesuffix(suffix)
                check_worker(ready, window or MAX_CONTEXT, shards, slots, bool(dflash2))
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
            raise ValueError(f"{type(self).__name__} stopped. Check the server log.")
        return line.strip()

    def send(self, request):
        self.proc.stdin.write(json.dumps(request) + "\n")
        self.proc.stdin.flush()

    def tokens(self, ids, limit, stops, lookup=0, pattern=0, *, agent=False):
        if self.flash_next:
            from .adapters.flash_next import MAX_CONTEXT, MAX_OUTPUT, WORKER_OUTPUT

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
        flash = {}
        if self.flash_next:
            depth = 7 if getattr(self.store, "dflash2", None) else self.store.mtp_depth
            flash = dict(depth=depth, agent=agent)
            if getattr(self.store, "adaptive_rows", False):
                flash["adaptiveRows"] = True
        self.send(
            dict(
                prompt=ids,
                **flash,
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


class SplashWorker(SwiftWorker):
    """Adapt the native Splash engine to Badger's single-flight token interface."""

    def __init__(self, store, alias, plan, batch, live, window):
        self.store, self.batch = store, batch
        self.flash_next, self.dflash, self.zero = True, False, None
        root = store.splash
        self.proc = subprocess.Popen(
            [str(root / "python/bin/python3"), "-I", "-u",
             str(Path(__file__).with_name("splash_bridge.py")), str(root),
             str(store.root), str(store.dflash2.parent), str(window),
             str(plan.gb * 10**9), *store.splash_options],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, start_new_session=True,
        )
        try:
            ready = self.read().split()
            if len(ready) != 2 or ready[0] != "ready":
                raise ValueError("Splash did not confirm startup")
            store.budget = ResidentBudget(alias, plan.gb, 0, live)
            store.budget.mode = "splash"
            store.budget.worker_pid = int(ready[1])
            store.budget.tick()
        except BaseException:
            self.close()
            raise

    def tokens(self, ids, limit, stops, lookup=0, pattern=0, *, agent=False):
        # Native Splash accepts the entire generation in one request.
        if lookup or pattern:
            raise ValueError("Splash handles its own speculative proposals")
        yield from self._tokens(ids, limit, stops, lookup, pattern, agent=agent)

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                import signal
                os.killpg(self.proc.pid, signal.SIGKILL)
        super().close()
