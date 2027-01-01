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
            environment.update(getattr(store, "flash_env", {}))
            dflash2 = getattr(store, "dflash2", None)
            kernels = getattr(store, "flash_kernels", ())
            for key in ("BADGER_FLASH_PAIR", "BADGER_FLASH_WIDE", "BADGER_FLASH_INT8",
                        "BADGER_FLASH_M5", "BADGER_FLASH_M5_DRAFT", "BADGER_FLASH_M5_HEADS", "BADGER_FLASH_M5_MOE",
                        "BADGER_FLASH_SHORT", "BADGER_FLASH_DRAFT_Q8"):
                environment.pop(key, None)
            if kernels and environment.get("BADGER_EXPERTS", "grouped") != "grouped":
                raise ValueError("Experimental verification kernels require grouped experts")
            environment.update(dict.fromkeys(kernels, "1"))
            if environment.get("BADGER_TILED_HEAD", "0") not in ("0", "1"):
                raise ValueError("BADGER_TILED_HEAD must be 0 or 1")
            if environment.get("BADGER_TILED_HEAD") == "1" and not set(kernels).intersection(
                {"BADGER_FLASH_M5_HEADS", "BADGER_FLASH_M5"}
            ):
                raise ValueError("BADGER_TILED_HEAD requires --m5-matmul heads or full")
            if environment.get("BADGER_TILED_HEAD") == "1" and environment.get("BADGER_SPLIT_HEAD") == "1":
                raise ValueError("BADGER_TILED_HEAD and BADGER_SPLIT_HEAD are mutually exclusive")
            environment.pop("BADGER_FLASH_DFLASH2_FILE", None)
            auto_rows = bool(dflash2 and getattr(store, "adaptive_rows", False))
            for flag in ("BADGER_FUSED_RESIDUAL", "BADGER_COST_TREE", "BADGER_RANK_TREE", "BADGER_TRIM_DRAFT",
                         "BADGER_TILED_INPUTS", "BADGER_CONFIDENCE_RERANK",
                         "BADGER_AGENT_RESUME", "BADGER_BLOCKED_QSA", "BADGER_DRAFT_KV",
                         "BADGER_WIDE_LOOKUP", "BADGER_BLEND_LOOKUP", "BADGER_ADAPTIVE_FORK", "BADGER_COMPACT_FORK",
                         "BADGER_DRAFT_TOPK", "BADGER_VECTOR_Q4", "BADGER_FULLK_MOE", "BADGER_STREAM_Q4"):
                if environment.get(flag, "0") not in ("0", "1"):
                    raise ValueError(f"{flag} must be 0 or 1")
            if environment.get("BADGER_RANK_TREE") == "1" and environment.get("BADGER_COST_TREE") != "1":
                raise ValueError("BADGER_RANK_TREE requires BADGER_COST_TREE=1")
            if environment.get("BADGER_DRAFT_TOPK") == "1" and (
                not auto_rows or getattr(store, "measured_rows", False) or environment.get("BADGER_TILED_HEAD") != "1"
            ):
                raise ValueError("BADGER_DRAFT_TOPK requires BADGER_TILED_HEAD=1 and --dflash2 --verify-rows auto")
            if environment.get("BADGER_VECTOR_Q4") == "1" and environment.get("BADGER_HYBRID_MOE") not in ("1", "2", "3"):
                raise ValueError("BADGER_VECTOR_Q4 requires BADGER_HYBRID_MOE=1, 2 or 3")
            if environment.get("BADGER_FUSED_RESIDUAL") == "1" and not dflash2:
                raise ValueError("BADGER_FUSED_RESIDUAL requires --dflash2")
            if environment.get("BADGER_COST_TREE") == "1":
                if (not auto_rows or getattr(store, "measured_rows", False)
                        or any(environment.get(key) == "1" for key in (
                            "BADGER_CALIBRATE", "BADGER_GPU_PLAN", "BADGER_TUNE_ROWS", "BADGER_DFLASH_LOOKUP",
                            "BADGER_DRAFT_LOOKAHEAD", "BADGER_PRUNE_TREE", "BADGER_EXPERT_BUDGET", "BADGER_FLASH_FAST"))
                        or "BADGER_CYCLE_MS" in environment):
                    raise ValueError("BADGER_COST_TREE requires strict DFlash2 with --verify-rows auto "
                                     "and no other scheduler")
                for key in ("BADGER_DFLASH_TREE", "BADGER_BEST_TREE", "BADGER_SHARED_BRANCH"):
                    if environment.setdefault(key, "1") != "1":
                        raise ValueError(f"BADGER_COST_TREE requires {key}=1")
            if environment.get("BADGER_DFLASH_TREE") == "1" and not auto_rows:
                raise ValueError("BADGER_DFLASH_TREE requires --dflash2 and --verify-rows auto or measured")
            if environment.get("BADGER_PRUNE_TREE") == "1" and environment.get("BADGER_DFLASH_TREE") != "1":
                raise ValueError("BADGER_PRUNE_TREE requires BADGER_DFLASH_TREE=1")
            if environment.get("BADGER_DRAFT_LOOKAHEAD") == "1" and not auto_rows:
                raise ValueError("BADGER_DRAFT_LOOKAHEAD requires --dflash2 and --verify-rows auto or measured")
            tree = environment.get("BADGER_DFLASH_TREE") == "1"
            best = environment.get("BADGER_BEST_TREE") == "1"
            planned = environment.get("BADGER_GPU_PLAN") == "1"
            tuning = environment.get("BADGER_TUNE_ROWS") == "1"
            if "BADGER_CYCLE_MS" in environment:
                try:
                    cycle_ms = float(environment["BADGER_CYCLE_MS"])
                except ValueError:
                    cycle_ms = 0
                if (not 1 <= cycle_ms <= 1000 or not auto_rows or getattr(store, "measured_rows", False)
                        or tree or planned or tuning or any(environment.get(key) == "1" for key in (
                            "BADGER_DRAFT_LOOKAHEAD", "BADGER_EXPERT_BUDGET", "BADGER_CALIBRATE",
                            "BADGER_FLASH_FAST", "BADGER_DFLASH_LOOKUP"))):
                    raise ValueError("BADGER_CYCLE_MS requires 1–1000 ms, strict single-path DFlash2 "
                                     "and --verify-rows auto without other schedulers")
                environment["BADGER_CYCLE_MS"] = str(cycle_ms)
            if best and (not tree or environment.get("BADGER_PRUNE_TREE") == "1"
                         or environment.get("BADGER_DRAFT_LOOKAHEAD") == "1"):
                raise ValueError("BADGER_BEST_TREE requires BADGER_DFLASH_TREE=1 without pruning or lookahead")
            if environment.get("BADGER_SHARED_BRANCH") == "1" and not tree:
                raise ValueError("BADGER_SHARED_BRANCH requires BADGER_DFLASH_TREE=1")
            if (planned or tuning) and (
                not auto_rows or getattr(store, "measured_rows", False) or (tree and not best)
                or (tuning and not planned and not best)
                or any(environment.get(key) == "1" for key in (
                    "BADGER_DRAFT_LOOKAHEAD", "BADGER_EXPERT_BUDGET", "BADGER_CALIBRATE", "BADGER_FLASH_FAST"))
            ):
                raise ValueError("BADGER_GPU_PLAN and BADGER_TUNE_ROWS require --dflash2 --verify-rows auto "
                                 "without competing schedulers. Use BADGER_BEST_TREE for trees and "
                                 "BADGER_GPU_PLAN for single-path tuning.")
            packed = environment.get("BADGER_PACKED_Q4") == "1"
            if environment.get("BADGER_FULLK_MOE") == "1" and (
                not packed or environment.get("BADGER_PACKED_EXACT") == "1"
            ):
                raise ValueError("BADGER_FULLK_MOE requires BADGER_PACKED_Q4=1 without BADGER_PACKED_EXACT")
            hybrid = environment.get("BADGER_HYBRID_MOE", "0")
            tail = environment.get("BADGER_TAIL_EXPERTS", "10")
            if tail not in {str(n) for n in range(1, 11)}:
                raise ValueError("BADGER_TAIL_EXPERTS must be an integer from 1 to 10")
            trim = environment.get("BADGER_TRIM_DRAFT") == "1"
            rerank = environment.get("BADGER_CONFIDENCE_RERANK") == "1"
            tiled_inputs = environment.get("BADGER_TILED_INPUTS") == "1"
            adaptive_fork = environment.get("BADGER_ADAPTIVE_FORK") == "1"
            compact_fork = environment.get("BADGER_COMPACT_FORK") == "1"
            if compact_fork and not adaptive_fork:
                raise ValueError("BADGER_COMPACT_FORK requires BADGER_ADAPTIVE_FORK")
            if adaptive_fork and (
                not trim or not tiled_inputs or packed or tree or getattr(store, "q8_slots", 0)
                or environment.get("BADGER_TREE_CHECK", "0") not in ("0", "isolated")
                or environment.get("BADGER_STREAM_Q4") == "1"
                or any(environment.get(key) != "1" for key in (
                    "BADGER_COMPACT_DELTA", "BADGER_DRAFT_TOPK", "BADGER_FLASH_PAIR",
                    "BADGER_HYBRID_MOE", "BADGER_COLUMN_MOE", "BADGER_DIRECT_METAL"))
            ):
                raise ValueError("BADGER_ADAPTIVE_FORK requires trimmed, tiled DFlash2 with compact state, "
                                 "ranked drafts and direct paired hybrid Q4 columns")
            if environment.get("BADGER_BLEND_LOOKUP") == "1" and (
                not trim or getattr(store, "q8_slots", 0) or environment.get("BADGER_DFLASH_LOOKUP") != "1"
                or environment.get("BADGER_DRAFT_TOPK") != "1" or environment.get("BADGER_FLASH_COPY") == "0"
            ):
                raise ValueError("BADGER_BLEND_LOOKUP requires Q4, draft trimming, ranked candidates and history lookup")
            if environment.get("BADGER_WIDE_LOOKUP") == "1" and (
                not trim or not tiled_inputs or environment.get("BADGER_DFLASH_LOOKUP") != "1"
                or environment.get("BADGER_COMPACT_DELTA") != "1"
            ):
                raise ValueError("BADGER_WIDE_LOOKUP requires lookup, draft trimming, tiled inputs and compact delta")
            if tiled_inputs and (not dflash2 or tree or "BADGER_FLASH_M5_HEADS" not in kernels
                                 or "BADGER_FLASH_INT8" in kernels):
                raise ValueError("BADGER_TILED_INPUTS requires single-path DFlash2 and --m5-matmul heads "
                                 "without INT8 activations")
            if (trim or tail != "10" or rerank) and (
                not auto_rows or getattr(store, "measured_rows", False) or tree or planned or tuning
                or "BADGER_CYCLE_MS" in environment or any(environment.get(key) == "1" for key in (
                    "BADGER_FLASH_FAST", "BADGER_DFLASH_OVERLAP", "BADGER_EXPERT_BUDGET",
                    "BADGER_CALIBRATE", "BADGER_DRAFT_LOOKAHEAD"))
            ):
                raise ValueError("BADGER_TRIM_DRAFT, BADGER_TAIL_EXPERTS and BADGER_CONFIDENCE_RERANK "
                                 "require single-path DFlash2 with --verify-rows auto and no competing scheduler")
            if tail != "10" and (hybrid not in ("1", "2", "3") or packed or environment.get("BADGER_STREAM_Q4") == "1"):
                raise ValueError("BADGER_TAIL_EXPERTS requires hybrid resident Q4 columns without packing")
            if environment.get("BADGER_STREAM_Q4") == "1" and (packed or hybrid not in ("1", "2", "3")):
                raise ValueError("BADGER_STREAM_Q4 requires BADGER_HYBRID_MOE=1, 2 or 3 without BADGER_PACKED_Q4")
            if hybrid != "0" and (hybrid not in ("1", "2", "3") or packed or getattr(store, "q8_slots", 0)
                                  or environment.get("BADGER_COLUMN_MOE") != "1"):
                raise ValueError("BADGER_HYBRID_MOE requires mode 1, 2 or 3 with resident Q4 "
                                 "and BADGER_COLUMN_MOE=1 without BADGER_PACKED_Q4")
            if environment.get("BADGER_COLUMN_COST") == "1" and (
                not auto_rows or not (packed or environment.get("BADGER_COLUMN_MOE") == "1")
            ):
                raise ValueError("BADGER_COLUMN_COST requires adaptive rows and column experts")
            if environment.get("BADGER_PACKED_EXACT") == "1" and not packed:
                raise ValueError("BADGER_PACKED_EXACT requires BADGER_PACKED_Q4=1")
            if environment.get("BADGER_COMPACT_THREE") == "1" and environment.get("BADGER_COMPACT_DELTA") != "1":
                raise ValueError("BADGER_COMPACT_THREE requires BADGER_COMPACT_DELTA=1")
            for flag in ("BADGER_WIDE_SHORTLIST", "BADGER_ADAPTIVE_SHORTLIST"):
                if environment.get(flag) == "1" and "BADGER_FLASH_SHORT" not in kernels:
                    raise ValueError(f"{flag} requires --draft-shortlist")
            if environment.get("BADGER_DRAFT_QKV") == "1" and not dflash2:
                raise ValueError("BADGER_DRAFT_QKV requires --dflash2")
            if packed and getattr(store, "q8_slots", 0):
                raise ValueError("BADGER_PACKED_Q4 requires resident grouped Q4 experts")
            if (packed or environment.get("BADGER_COLUMN_MOE") == "1") and (
                not dflash2 or any(environment.get(key) == "1" for key in
                                   ("BADGER_CHAIN_EXPERTS", "BADGER_DENSITY", "BADGER_FLASH_FAST"))
                or not set(kernels).intersection({"BADGER_FLASH_M5", "BADGER_FLASH_M5_HEADS", "BADGER_FLASH_M5_MOE"})
            ):
                flag = "BADGER_PACKED_Q4" if packed else "BADGER_COLUMN_MOE"
                raise ValueError(f"{flag} requires DFlash2 with M5 heads, moe or full "
                                 "without fast, chain or density mode")
            if environment.get("BADGER_DENSITY") == "1" and (
                not dflash2 or environment.get("BADGER_CHAIN_EXPERTS") == "1"
                or not set(kernels).intersection({"BADGER_FLASH_M5", "BADGER_FLASH_M5_HEADS", "BADGER_FLASH_M5_MOE"})
            ):
                raise ValueError("BADGER_DENSITY requires DFlash2 and M5 heads, moe or full without chained experts")
            if environment.get("BADGER_GPU_TRACE") not in (None, "stages", "timeline"):
                raise ValueError("BADGER_GPU_TRACE must be stages or timeline")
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
                # Three-row replay kept all control tokens on the paired
                # M5 Q4 path. Preserve the four-row threshold elsewhere.
                if (not measured and not packed and not tree and not getattr(store, "q8_slots", 0)
                        and environment.get("BADGER_COMPACT_DELTA") == "1"
                        and environment.get("BADGER_COLUMN_MOE") == "1"
                        and {"BADGER_FLASH_PAIR", "BADGER_FLASH_M5_HEADS"}.issubset(kernels)):
                    environment.setdefault("BADGER_COMPACT_THREE", "1")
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
                options = (" tiled-inputs" if tiled_inputs else "") + (" rerank" if rerank else "")
                if environment.get("BADGER_BLEND_LOOKUP") == "1":
                    options += " blend"
                if adaptive_fork:
                    options += " adaptive-fork"
                if compact_fork:
                    options += " compact-fork"
                if options:
                    if not ready.endswith(options):
                        raise ValueError("Tiled inputs, confidence reranking, blended lookup or adaptive fork unconfirmed. "
                                         "Rebuild with ./native/flash-next/build")
                    ready = ready.removesuffix(options)
                if auto_rows:
                    work = (" trim" if trim else "") + (f" tail={tail}" if tail != "10" else "")
                    if work:
                        if not ready.endswith(work):
                            raise ValueError("Draft trimming or expert count unconfirmed. Rebuild with ./native/flash-next/build")
                        ready = ready.removesuffix(work)
                    suffix = " measured" if measured else " auto"
                    if not ready.endswith(" dflash2" + suffix):
                        raise ValueError("Adaptive verification needs ./native/flash-next/build")
                    ready = ready.removesuffix(suffix)
                check_worker(ready, window or MAX_CONTEXT, shards, slots, bool(dflash2))
            elif ready != "ready":
                raise ValueError("Swift worker failed to start")
            resident = (store.total - getattr(store, "q8_offloaded", 0) - getattr(store, "ple_bytes", 0)
                        + getattr(store, "ple_ram_bytes", 0) + getattr(store, "tiled_input_bytes", 0))
            store.budget = ResidentBudget(alias, plan.gb, resident, live)
            if self.flash_next:
                store.budget.mode = "flash-next"
                if getattr(store, "flash_preset", None):
                    store.budget.flash_settings = {"preset": store.flash_preset}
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
