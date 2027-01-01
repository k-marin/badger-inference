"""One authenticated, loopback server per model."""

import json
import os
import secrets
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
from threading import BoundedSemaphore, Thread

import mlx.core as mx
import psutil
from mlx_lm.models.cache import make_prompt_cache
from tokenizers import Tokenizer

from . import responses
from .adapters import agent_checks, dsml, protocol, qwen
from .budget import status_file
from .engine import G, load, log
from .speed import SpeedMeter

worker = None
meter = None


def tokens(s):
    return tok.encode(s, add_special_tokens=False).ids


class Prefix:
    def reset(self):
        self.ids = []
        self.kv = make_prompt_cache(model)
        self.boundary = 0
        self.recurrent = {}
        self.branches = None
        self.deepseek_anchor = None
        self.deepseek_snapshot = None
        if (store.family == "deepseek_v41" and getattr(store, "prefill_width", None)
                and os.getenv("BADGER_DEEPSEEK_BRANCHES",
                              "1" if getattr(store, "cache_system", False) else "0") == "1"):
            from .adapters.deepseek_prefix import Boundaries
            self.branches = Boundaries(early=getattr(store, "early_cap", 0))
        self.save_batches = (
            store.family == "qwen3_next" and getattr(store, "metal_rows", False)
            and getattr(store, "policy", None) is not None and BATCH > 1
            and os.getenv("BADGER_RECURRENT_REUSE", "1") == "1"
        )

    @staticmethod
    def copy_deepseek(kv):
        # V4.1 cannot trim compressor tails or Engram history. Capture one
        # complete, unpadded prompt boundary before generating a tool call.
        # Never share the live layer's in-place growth registry.
        if any(c.has_pending() for c in kv):
            return
        states = [c.state for c in kv]
        if any(pad is not None or lengths is not None or len(arrays) != 7
               for arrays, pad, lengths in states):
            return
        if sum(v.nbytes for a, _, _ in states for v in a if v is not None) > 256 * 2**20:
            return
        snapshot = make_prompt_cache(model)
        if getattr(store, "decode_slots", None):
            from .adapters.deepseek_cache import copy_layers
            copies = copy_layers(mx, states)
        else:
            copies = [[mx.array(v) if v is not None else None for v in a] for a, _, _ in states]
        for layer, arrays in zip(snapshot, copies, strict=True):
            layer.state = (arrays, None, None)
        mx.eval(*[v for c in snapshot for v in c.state[0] if v is not None])
        return snapshot

    def save_deepseek(self):
        if self.branches is not None:
            self.branches.add(self.ids, self.copy_deepseek(self.kv))
            return
        self.deepseek_snapshot = self.copy_deepseek(self.kv)
        self.boundary = len(self.ids) if self.deepseek_snapshot is not None else 0

    def reopen_deepseek(self, saved):
        """Restore a detached snapshot into fresh per-request cache objects."""
        if os.getenv("BADGER_DEEPSEEK_VIEW_RESTORE", "0") == "1":
            from .adapters.deepseek_prefix import reopen

            restored = reopen(saved, lambda: make_prompt_cache(model))
            if restored is not None:
                return restored
        return self.copy_deepseek(saved)

    def restore_deepseek(self, ids, same, reuse):
        if reuse and self.branches is not None:
            live = same if same == len(self.ids) else 0
            best = self.branches.match(ids, live)
            if best is not None:
                fixed, saved, system = best
                started = time.perf_counter()
                restored = self.reopen_deepseek(saved)
                if restored is not None:
                    self.kv, self.ids = restored, list(fixed)
                    kind = "system" if system else "prompt"
                    log(f"V4.1 restored {kind} prefix {len(fixed)} in "
                        f"{time.perf_counter()-started:.3f}s | "
                        f"{self.branches.size / 2**20:.1f} MiB saved")
                    return len(fixed)
            if not live:
                # An ordinary miss discards only the working state. Full
                # reset (including failed verification) drops all snapshots.
                self.kv = make_prompt_cache(model)
                self.ids = []
            return live
        if reuse and same and same == len(self.ids) and getattr(store, "prefill_width", None):
            self.deepseek_snapshot = None
            return same
        if reuse and self.deepseek_snapshot is not None and same >= self.boundary:
            self.kv, self.deepseek_snapshot = self.deepseek_snapshot, None
            return self.boundary
        if reuse and self.deepseek_anchor is not None:
            fixed, saved = self.deepseek_anchor
            if len(ids) > len(fixed) and ids[:len(fixed)] == fixed:
                started = time.perf_counter()
                restored = self.copy_deepseek(saved)
                if os.getenv("BADGER_PROFILE") == "1":
                    log(f"V4.1 system prefix copy {time.perf_counter()-started:.3f}s")
                if restored is not None:
                    self.kv = restored
                    self.ids = fixed.copy()
                    self.boundary = 0
                    self.deepseek_snapshot = None
                    log("V4.1 restored system prefix", len(fixed))
                    return len(fixed)
        self.reset()
        return 0

    def save_batch(self):
        # A recurrent state has no trim operation. Keep one exact full
        # prompt-batch boundary with the original causal batching.
        from mlx_lm.models.cache import ArraysCache, KVCache

        states = {}
        for i, c in enumerate(self.kv):
            if type(c) is ArraysCache:
                arrays, padding, lengths = c.state
                if padding is not None or lengths is not None or any(x is None for x in arrays):
                    return
                states[i] = tuple(arrays)
            elif type(c) is not KVCache or c.offset != len(self.ids):
                return
        if states:
            tensors = [a for pair in states.values() for a in pair]
            if sum(x.nbytes for x in tensors) > 256 * 2**20:
                return
            mx.eval(*tensors)
            self.recurrent, self.boundary = states, len(self.ids)

    def restore_batch(self, common):
        if not self.boundary or common < self.boundary:
            return False
        for i, c in enumerate(self.kv):
            if i in self.recurrent:
                # ArraysCache writes into its list on each forward.
                c.state = (list(self.recurrent[i]), None, None)
            elif c.offset < self.boundary:
                return False
            else:
                remove = c.offset - self.boundary
                if c.trim(remove) != remove or c.offset != self.boundary:
                    return False
        return True

    def start(self, ids, *, capture=False):
        if capture and getattr(store, "portable_v41", False):
            self.reset()
            window = model._config.sliding_window
            taps = None
            for start in range(0, len(ids), BATCH):
                self.heartbeat()
                chunk = ids[start:start + BATCH]
                output, hidden = model(mx.array([chunk]), cache=self.kv, return_dspark_hidden=True)
                scores = output[0, -1]
                taps = hidden if taps is None else mx.concatenate([taps, hidden], axis=1)
                taps = mx.contiguous(taps[:, -window:])
                mx.eval(scores, taps)
                self.ids.extend(chunk)
            return scores, taps
        if not hasattr(self, "kv"):
            self.reset()
        same = 0
        for a, b in zip(self.ids, ids[:-1]):
            if a != b:
                break
            same += 1
        if store.family == "deepseek_v41":
            reuse = os.getenv("BADGER_DEEPSEEK_REUSE", "1") == "1"
            log("V4.1 exact common tokens", same, "live", len(self.ids))
            exact = self.branches.exact(ids) if reuse and capture and self.branches else None
            if exact:
                snapshot, (logits, taps) = exact
                restored = self.reopen_deepseek(snapshot)
                if restored is not None:
                    self.kv, self.ids = restored, ids.copy()
                    if meter and meter.current is not None:
                        meter.current["cached"] = len(ids)
                    log("V4.1 exact DSpark prompt restored", len(ids))
                    return logits, taps
            same = self.restore_deepseek(ids, same, reuse)
            disk = getattr(store, "disk", None)
            if reuse and disk:
                try:
                    hit = disk.restore(mx, ids, same, lambda: make_prompt_cache(model))
                    if hit:
                        same, self.kv = hit
                        self.ids = ids[:same]
                        log("V4.1 SSD system restore", same)
                except (OSError, RuntimeError, ValueError) as exc:
                    log("V4.1 disk cache unavailable", str(exc))
        elif self.save_batches:
            log("Qwen common prefix", same, "saved boundary", self.boundary)
            if self.restore_batch(same):
                same = self.boundary
            else:
                self.reset()
                same = 0
        elif (
            store.adapter.vlm
            or same == 0
            or not all(
                callable(getattr(c, "trim", None)) and hasattr(c, "offset") for c in self.kv
            )
        ):
            self.reset()
            same = 0
        else:
            for c in self.kv:
                c.trim(c.offset - same)
        self.ids = self.ids[:same]
        log("Prefix reuse", same, "of", len(ids))
        if meter and meter.current is not None and "cached" not in meter.current:
            meter.current["cached"] = same
        if store.family == "deepseek_v41" and getattr(store, "prefill_width", None):
            from .adapters.deepseek_prefill import run

            try:
                if (reuse and (not same or self.branches is not None)
                        and getattr(store, "cache_system", False)):
                    # Finish a snapshot before the user text. A chat can only reuse
                    # this state on exact token equality, including editor tools.
                    cut = dsml.system_end(
                        ids, tok.token_to_id("<｜User｜>"), store.system_cap
                    )
                    early = getattr(store, "early_cap", 0) if self.branches is not None else 0
                    for cut in dsml.system_cuts(early, cut):
                        if cut <= same:
                            continue
                        run(model, self.kv, ids[same:cut], store, log)
                        self.ids.extend(ids[same:cut])
                        same = cut
                        saved = self.copy_deepseek(self.kv)
                        if saved is not None:
                            if self.branches is None:
                                self.deepseek_anchor = (ids[:cut], saved)
                            else:
                                self.branches.add(self.ids, saved, system=True)
                            log("V4.1 saved system prefix", cut)
                            if disk:
                                try:
                                    disk.write(mx, self.ids, saved)
                                except (OSError, RuntimeError, ValueError) as exc:
                                    log("V4.1 disk save skipped", str(exc))
                        else:
                            log("V4.1 skipped system snapshot", cut)
                suffix = ids[same:]
                if capture:
                    scores = run(model, self.kv, suffix, store, log, capture=True)
                    self.ids.extend(suffix)
                elif len(suffix) == 1:
                    scores = self.feed(suffix)
                else:
                    scores = run(model, self.kv, suffix, store, log)
                    self.ids.extend(suffix)
                # Save at the exact prompt end even for short tool results.
                # Never publish incomplete CED state as a reusable snapshot.
                if os.getenv("BADGER_DEEPSEEK_REUSE", "1") == "1":
                    self.save_deepseek()
                    if capture and self.branches and len(ids) <= 4096:
                        self.branches.prime(ids, *scores)
                return scores
            except BaseException:
                self.reset()
                raise
        # A small suffix can evict experts needed by a nearly identical answer.
        # Use an isolated bank for this pass, subject to the per-layer size check.
        if (getattr(store, "history_enabled", False) and getattr(store, "draft", 0)
                and same >= 32 and 1 < len(ids) - same <= 16):
            store.preserve = True
            try:
                return self.feed(ids[same:])
            finally:
                store.preserve = False
        return self.feed(ids[same:])

    def heartbeat(self):
        store.budget.tick(mx.get_active_memory())
        if getattr(store, "pulse", None) and time.monotonic() - getattr(store, "last", 0) > 5:
            store.pulse()
            store.last = time.monotonic()

    def feed(self, ids):
        for n in range(0, len(ids), BATCH):
            chunk = ids[n : n + BATCH]
            store.budget.phase = (
                f"prompt {n + 1}-{n + len(chunk)} of {len(ids)}"
                if len(ids) > 1
                else "generating"
            )
            try:
                if store.budget.mode in ("resident", "deepseek_v41"):
                    self.heartbeat()
                result = model(mx.array([chunk]), cache=self.kv)
                scores = (result.logits if store.adapter.vlm else result)[0, -1]
                mx.eval(scores)
                self.ids.extend(chunk)
                if (store.family == "deepseek_v41" and not getattr(store, "portable_v41", False)
                        and len(chunk) == BATCH
                        and len(ids) - n < 2 * BATCH
                        and os.getenv("BADGER_DEEPSEEK_REUSE", "1") == "1"):
                    self.save_deepseek()
                if self.save_batches and len(chunk) == BATCH and len(self.ids) % BATCH == 0:
                    self.save_batch()
            except BaseException:
                try:
                    if getattr(store, "pipeline", False):
                        mx.synchronize()
                finally:
                    self.reset()
                raise
        return scores


prefix = Prefix()


def generate(ids, limit, recipients=("user",), tools=None, lookup=0, pattern=0,
             file_path="", mtp_depth=None, bundle=(), agent=False, verify_rows=None, request=None):
    request = request or {}
    if store.family == "inkling_mm_model":
        yield from model.generate(ids, limit, tools or {}, recipients, meter)
        return
    batch = getattr(store, "scheduler", None)
    speed = None if batch else meter
    started = time.monotonic()
    old = store.reads, store.hits
    track = getattr(store, "history_enabled", False)
    if track:
        store.tracking = False
        for p in store.budget.pages:
            p.slots.predict()
    profile = store.budget.mode in ("hybrid", "deepseek_v41") and os.getenv("BADGER_PROFILE") == "1"
    experts = getattr(store, "expert_profile", None) if profile else None
    if profile and getattr(store, "portable_v41", False):
        experts = store.budget
    first = None
    stages = getattr(store, "stages", 0)
    ahead = getattr(store, "ahead", None)
    if profile and ahead:
        queued, used = ahead.scheduled, ahead.used
        if hasattr(ahead, "pipeline"):
            partial_before = ahead.partial_sent, ahead.partial_hits, ahead.rejected
            previous_wait = ahead.wait_seconds, ahead.late, ahead.failed
    emitted = ""
    result = []
    # Detect Flash Next XML even in chats with no tools. Never leak a
    # fabricated workspace operation as a successful text response.
    native = store.family in qwen.FLASH_FAMILIES or (store.family == "qwen3_next" and bool(tools))
    file_tools = {name for name, _, _ in protocol.creation_schemas(tools)} if (
        store.family == "deepseek_v41" and agent and tools
    ) else set()
    required = native and recipients == ("required",)
    pending = required
    # Qwen4-35B registers the XML wrappers as special tokens. Retain them
    # for schema validation and avoid re-decoding long file bodies per token.
    q4_xml = store.family == "qwen4_moe"
    parallel = q4_xml and bool(tools) and request.get("parallel_tool_calls") is True
    call_start = None
    seen_calls = set()
    close_id = tok.token_to_id(qwen.CLOSE) if q4_xml else None
    decoder = None
    if q4_xml and isinstance(tok, Tokenizer):
        from tokenizers.decoders import DecodeStream

        decoder = DecodeStream(skip_special_tokens=False)
    partial = ""
    reasoning = qwen.request_effort(request, store.family, getattr(store, "reasoning_effort", None)) and not required
    reasoning_end = tok.token_to_id("</think>") if reasoning else None
    visible_start = 0
    stream = None
    failed = False
    if speed:
        speed.begin(started, len(ids))
    try:
        if getattr(store, "flash_ssd", False):
            from .ane_trials import generate as paged_generate
            stats = {}
            store.budget.phase = "prefill"
            stream = paged_generate(model, ids, limit, stops, stats, model.draft,
                                    chunk=BATCH, pulse=prefix.heartbeat)
            target = "user"
        elif store.family == "qwen4_moe" and worker is None and not batch:
            from .adapters.qwen4_moe import tokens as qwen4_tokens

            prediction = request.get("prediction")
            stream = qwen4_tokens(
                model, ids, limit, store.mtp_depth, BATCH, prefix.heartbeat,
                speed.current if speed else None, agent=agent,
                cache_key=request.get("prompt_cache_key"),
                prediction=tokens(prediction["content"]) if prediction else None,
            )
            target = "user"
        elif batch:
            stream = batch.tokens(ids, limit)
            target = "user"
        elif worker is not None:
            stream = worker.tokens(ids, limit, stops, lookup, pattern, **({"agent": True} if agent else {}))
            target = "user"
        elif store.family != "muse_spark":
            neural = None
            if mtp_depth is None and store.family == "deepseek_v41":
                mtp_depth = getattr(store, "mtp_depth", 0)
            if mtp_depth and store.family == "deepseek_v41":
                from .adapters.deepseek_dspark import Draft

                scores, taps = prefix.start(ids, capture=True)
                measured = getattr(store, "measured_rows", False) and verify_rows != "auto"
                neural = Draft(mx, model, taps, len(prefix.ids), mtp_depth, measured=measured)
                neural.predict = getattr(ahead, "begin", None)
                store.budget.phase = "generating"
            else:
                scores = prefix.start(ids)
            if (lookup or neural) and store.family == "deepseek_v41":
                from .adapters import deepseek_lookup

                marker = tok.token_to_id("<｜User｜>")
                # Exclude the system prompt, tool definitions and older turns.
                start = next((i+1 for i in reversed(range(len(ids))) if ids[i] == marker), len(ids))
                if neural or len(ids) - start > deepseek_lookup.WIDTH:
                    stream = deepseek_lookup.tokens(mx, model, prefix, scores, ids[start:],
                                                    limit, lookup, stops, log, neural=neural)
            store.tracking = track
            target = "user"
        else:
            # In Muse's template a pre-tool update ends a message, not the
            # turn. Give it one bounded slot, then require a tool or final reply.
            progress = tools and "user" in recipients and limit > 1
            choices = [*recipients, "commentary"] if progress else recipients
            scores, target = route(ids, choices)
            if target == "commentary":
                log("Muse progress update, continuing generation")
                for _ in range(min(96, limit - 1)):
                    i = mx.argmax(scores).item()
                    limit -= 1
                    if i in stops:
                        break
                    scores = prefix.feed([i])
                # The update is provisional. Don't stream it as a final answer
                # or interpret its text as instructions to execute.
                scores, target = route(
                    prefix.ids + tokens("<|eom|><|start|>assistant to"), recipients
                )
            if file_path:
                # Pre-fill only the trusted destination. Muse supplies the
                # actual contents. The editor retains filesystem authority.
                lead = (
                    f'<atem:parameter name="path">{file_path}</atem:parameter>\n'
                    '<atem:parameter name="file_text">'
                )
                scores = prefix.feed(tokens(lead))
            if tools:
                log("Muse recipient", target)
            if getattr(store, "draft", 0) and (
                target == "user" or os.getenv("BADGER_MUSE_TOOL_DRAFT", "1") == "1"
            ):
                from .muse_draft import frame_proposals
                from .muse_draft import tokens as draft_tokens

                frames = None
                if (target != "user" and not file_path and tools and
                        os.getenv("BADGER_MUSE_FRAMES") == "1"):
                    frames = frame_proposals(tools[target]["parameters"], tokens)
                store.tracking = track
                stream = draft_tokens(
                    model, prefix, scores, stops, limit, store.draft, log if profile else None,
                    neural=getattr(store, "glimmer", None), frames=frames,
                )
        # V4 chat prompts already close thinking. Feeding either delimiter
        # back into the model can restart a preamble indefinitely.
        blocked = None
        if store.family == "deepseek_v4":
            ids_to_mask = [tok.token_to_id(t) for t in ("<think>", "</think>")]
            if any(i is not None for i in ids_to_mask):
                blocked = mx.array([i for i in ids_to_mask if i is not None])
        forced = []
        for step in range(limit):
            if blocked is not None:
                scores[blocked] = -float("inf")
            if forced:
                i = forced.pop()
            else:
                i = next(stream, None) if stream is not None else mx.argmax(scores).item()
                if bundle and i in stops:
                    from .adapters.deepseek_text import continuation

                    extra = continuation(emitted, bundle)
                    if extra:
                        forced = tokens(extra)[::-1]
                        i = forced.pop()
            if i is None or i in stops:
                if reasoning:
                    raise ValueError("Flash Next ended before closing its reasoning block")
                if pending and native:
                    raise qwen.InvalidCall("Incomplete tool request")
                if target != "user" or pending:
                    raise ValueError("Incomplete tool request")
                return
            if profile:
                last = experts.sample() if experts else (time.monotonic(), store.reads, store.hits)
                if first is None:
                    first = last
            result.append(i)
            if store.family == "deepseek_v4" and len(result) % 512 == 0:
                mx.clear_cache()
            if speed:
                speed.token(len(result), last[0] if profile else time.monotonic())
            if reasoning:
                # Count the private prefix in usage, never decode it as visible
                # content or parse a proposed tool call from inside it.
                if i == reasoning_end:
                    reasoning = False
                    visible_start = len(result)
                    log("Flash Next thinking tokens", visible_start - 1)
                elif len(result) % 256 == 0 and getattr(store, "pulse", None):
                    store.pulse()
                continue
            if call_start is not None:
                # Qwen4 emits the delimiters as individual special tokens.
                # Only accept adjacent, independently validated XML calls.
                if not pending:
                    if i == tok.token_to_id(qwen.OPEN):
                        pending = True
                        call_start = len(result)
                    elif tok.decode([i], skip_special_tokens=False).strip():
                        return
                    continue
                if i == close_id:
                    call = tok.decode(result[call_start:-1], skip_special_tokens=False)
                    item = qwen.parse(call, tools)
                    signature = protocol.dump(item["function"])
                    if signature in seen_calls:
                        return
                    seen_calls.add(signature)
                    yield item
                    if len(seen_calls) >= 8:
                        return
                    pending = False
                continue
            if pending and close_id is not None and i != close_id:
                continue
            if decoder is not None and not pending:
                chunk = decoder.step(tok, i)
                if not chunk:
                    continue
                chunk = partial + chunk
                partial = ""
                if qwen.OPEN not in chunk:
                    # Only the suffix can start a delimiter. A full opener
                    # falls through for line-start and code-fence checks.
                    visible = qwen.split(chunk)[0] if "<" in chunk else chunk
                    partial = chunk[len(visible):]
                    if visible:
                        emitted += visible
                        yield visible
                    continue
            # Once inside XML there is no text to stream. Decode the entire
            # payload only when the closing marker can be complete. The
            # marker is ASCII, at most one byte per fallback token.
            if (
                worker is not None and not q4_xml
                and pending
                and qwen.CLOSE
                not in tok.decode(result[-(len(qwen.CLOSE) + 1) :], skip_special_tokens=True)
            ):
                continue
            text = tok.decode(result[visible_start:] if visible_start else result, skip_special_tokens=not q4_xml)
            if native:
                visible, call = qwen.split(
                    (qwen.OPEN if required else "") + text,
                    guard_inline=q4_xml and bool(tools),
                )
                pending = call is not None
                if decoder is not None and not pending:
                    partial = text[len(visible):]
                if pending and not tools:
                    raise qwen.InvalidCall("No functions available")
                if pending and qwen.CLOSE in call:
                    item = qwen.parse(call.split(qwen.CLOSE, 1)[0], tools)
                    yield item
                    if not parallel:
                        return
                    seen_calls.add(protocol.dump(item["function"]))
                    call_start = len(result)
                    pending = False
                    continue
                text = visible
            if file_path:
                if "</atem:parameter>" in text:
                    contents = text.split("</atem:parameter>", 1)[0]
                    if not contents.strip():
                        raise ValueError("Empty file content")
                    yield protocol.validated(
                        "create", dict(path=file_path, file_text=contents),
                        tools["create"]["parameters"],
                    )
                    return
            elif target != "user":
                if "</atem:invoke>" in text:
                    yield protocol.parse(
                        target,
                        text.split("</atem:invoke>", 1)[0] + "</atem:invoke>",
                        tools,
                    )
                    return
            elif not text.endswith("\ufffd") and text.startswith(emitted):
                yield text[len(emitted) :]
                emitted = text
                # Only constrain the outer delimiter. The model must supply the entire
                # invocation, and dsml.response still validates it before dispatch.
                if file_tools:
                    suffix = dsml.file_boundary(text, file_tools)
                    if suffix:
                        end = tokens(suffix)
                        if len(end) <= limit - step - 1:
                            forced = end[::-1]
                            file_tools.clear()
                if bundle and "```" in text[-8:]:
                    from .adapters.deepseek_text import complete

                    if complete(text, bundle):
                        log("V4 text response finished three requested web blocks")
                        return
            if step + 1 < limit and stream is None:
                scores = prefix.feed([i])
        if seen_calls:
            return
        if pending and native:
            raise qwen.InvalidCall("Tool request exceeded output budget")
        if target != "user" or pending:
            raise ValueError("Tool request exceeded output budget")
        yield None
    except Exception:
        failed = True
        raise
    finally:
        if speed:
            speed.finish(time.monotonic(), failed)
        if track:
            store.tracking = False
        if ahead:
            ahead.finish()
        if stream is not None:
            stream.close()
            if getattr(store, "flash_ssd", False):
                log("Flash SSD decode", json.dumps(stats, sort_keys=True))
        if first is not None:
            dt, reads, hits, *costs = (end - begin for begin, end in zip(first, last))
            n = len(result) - 1
            label = "Hybrid" if store.budget.mode == "hybrid" else "V4.1"
            log(f"{label} profile | first {first[0]-started:.3f}s | {n} after first "
                f"in {dt:.4f}s | {n/dt if dt else 0:.2f} t/s | {reads} reads | {hits} hits")
            if costs and n > 0:
                bank, route_time, *phases = costs
                log(f"V4.1 experts | {reads/n:.2f} misses/token | "
                    f"{1000*bank/n:.2f} ms/token in bank | "
                    f"{1000*(route_time-bank)/n:.2f} ms/token in route outside bank")
                if phases:
                    reserve, fence, launch, read, groups, rows = phases
                    log(f"V4.1 split | {rows} rows in {groups} groups | ms/token "
                        f"reserve {1000*reserve/n:.3f} fence {1000*fence/n:.3f} "
                        f"submit {1000*launch/n:.3f} read {1000*read/n:.3f}")
        gaps = getattr(getattr(store, "expert_profile", None), "gaps", None)
        if gaps:
            waits = sorted(gap for _, _, gap in gaps)
            log(f"Expert GPU probe | samples {len(gaps)} | "
                f"hot fence {1000*sum(hot for _, hot, _ in gaps)/len(gaps):.3f} ms | "
                f"post-fence join mean {1000*sum(waits)/len(gaps):.3f} ms "
                f"p50 {1000*waits[len(waits)//2]:.3f} ms "
                f"p95 {1000*waits[int(.95*len(waits))]:.3f} ms")
            gaps.clear()
        if profile and getattr(store, "portable_v41", False):
            banks = store.vendor._moe_offload_slots
            log("V4.1 cumulative prefetch used/scheduled",
                sum(b.useful for b in banks), sum(b.scheduled for b in banks),
                "replayed blocks", model.replays)
        if profile and getattr(store, "stages", 0) > stages:
            log("Muse staged layers", store.stages - stages)
        if profile and ahead:
            count, useful = ahead.scheduled - queued, ahead.used - used
            kind = "Muse" if store.family == "muse_spark" else "Expert"
            log(f"{kind} prefetch | scheduled {count} | used {useful} | extra {count-useful}")
            if hasattr(ahead, "pipeline"):
                if getattr(ahead, "router", None):
                    log(ahead.router.report())
                if getattr(ahead, "direct", None):
                    log(ahead.direct.report())
                if ahead.suffix:
                    log(f"Expert suffix | sent {ahead.partial_sent-partial_before[0]} "
                        f"| matched {ahead.partial_hits-partial_before[1]} "
                        f"| gated {ahead.rejected-partial_before[2]} | threshold {ahead.suffix.threshold}")
                wait, late, failed_reads = previous_wait
                log(f"Expert pipeline | layers {ahead.depth} | late {ahead.late-late} "
                    f"| wait {ahead.wait_seconds-wait:.4f}s | failed {ahead.failed-failed_reads}")
        if not batch:
            store.budget.phase = "idle"
            hold = getattr(store, "idle_residency", None)
            if hold is not None and not failed and result:
                hold.arm(time.monotonic())
            store.budget.tick(mx.get_active_memory(), True)
            log(
                ("\n" if not store.budget.live else "")
                + f"{len(result)} generated in {time.monotonic() - started:.1f}s including prompt,",
                store.reads - old[0],
                "expert reads,",
                store.hits - old[1],
                "cache hits,",
                round(psutil.Process(getattr(store.budget, "worker_pid", worker.proc.pid) if worker else None).memory_info().rss / G, 1),
                "GiB resident",
            )


def chat_response(body, ids, limit, recipients, tools, compact=False):
    if store.family == "deepseek_v4":
        if tools:
            from .adapters import deepseek_agent
            pieces = generate(ids, min(limit, 6144))
            try:
                output = list(deepseek_agent.response(
                    pieces, tools, required=recipients == ("required",),
                    parallel=body.get("parallel_tool_calls") is not False,
                    single_create=len(tools) == 1 and next(iter(tools)) in ("create", "create_file")))
                for item in output:
                    if isinstance(item, dict):
                        deepseek_agent.prevent_duplicate(body, item)
                yield from output
            except ValueError as error:
                if recipients == ("required",):
                    raise
                log("Rejected V4 tool response", type(error).__name__)
                yield ("The model did not finish a valid tool call. No action was taken "
                       "on this turn. Try requesting a smaller edit.")
            finally:
                pieces.close()
            return
        from .adapters.deepseek_text import web_bundle

        yield from generate(ids, limit, recipients, tools, bundle=web_bundle(body))
        return
    if store.family == "inkling_mm_model":
        yield from generate(ids, limit, recipients, tools)
        return
    if store.family == "deepseek_v41":
        pieces = generate(ids, limit, tools=tools, agent=compact and recipients == ("auto",),
                          lookup=body.get("badger_lookup", 0),
                          mtp_depth=body.get("badger_mtp_depth"), verify_rows=body.get("badger_verify_rows"))
        try:
            yield from dsml.response(
                pieces, tools, required=recipients == ("required",),
                parallel=body.get("parallel_tool_calls") is not False, limit=limit, log=log,
            )
        finally:
            pieces.close()
        return
    step = protocol.file_step(body, tools) if store.family == "muse_spark" and tools else None
    if step:
        if step.reply:
            yield step.reply
            return
        recipients = ["create"]
        log("Muse explicit file list, requesting next file")
    # A client retry would replay the same greedy output. Retry locally with
    # explicit tool guidance. Flash can stream progress before the XML
    # even with thinking off. Only a dispatched tool may have side effects.
    retry_after_status = store.family in qwen.FLASH_FAMILIES and bool(tools)
    dispatched = False
    sent = False
    guarded = compact and bool(tools) and store.family in qwen.FAMILIES and recipients == ("auto",)
    terminal = agent_checks.terminal_report(body) if guarded else None
    for attempt in range(2):
        try:
            pieces = generate(
                ids,
                limit,
                recipients,
                tools,
                body.get("badger_lookup", 0),
                body.get("badger_pattern", 0),
                file_path=step.path if step else "",
                agent=compact and bool(tools) and store.family in qwen.FLASH_FAMILIES,
                request=body,
            )
            if store.family == "muse_spark" and tools:
                pieces = protocol.checked_reply(body, tools, pieces)
            for piece in pieces:
                if piece == "":
                    continue
                if isinstance(piece, dict):
                    if terminal:
                        pieces.close()
                        raise qwen.InvalidCall("Verification reached the requested stopping point")
                    if (guarded and tools.keys() & {"write", "create_file", "create"}
                            and agent_checks.premature_check(body, piece)):
                        pieces.close()
                        raise qwen.PrematureCheck("One-time verification before file creation")
                    if guarded and agent_checks.redundant(body, piece):
                        # Release the single-flight worker before local regeneration.
                        pieces.close()
                        raise qwen.RepeatedCall("Repeated denied call or unchanged verification")
                    dispatched = True
                sent = True
                yield piece
            return
        except qwen.InvalidCall as exc:
            log("Rejected tool call", str(exc))
            if dispatched:
                return
            if terminal:
                yield ("\n\n" if sent else "") + terminal
                return
            if recipients == ("required",):
                raise
            withheld = isinstance(exc, (qwen.RepeatedCall, qwen.PrematureCheck))
            if not attempt and not dispatched and (not sent or retry_after_status or withheld):
                revised, recipients, tools = prepare(body, compact, retry=exc)
                if len(revised) <= INPUT:
                    log("Retrying undelivered tool call once")
                    ids = revised
                    if sent:
                        yield "\n\n"
                    continue
            if isinstance(exc, qwen.PrematureCheck):
                yield "\n\nI couldn't start file creation. The final check did not run."
                return
            if isinstance(exc, qwen.RepeatedCall):
                yield "\n\nI skipped a repeated tool request. No new action ran for that call."
                return
            if not tools:
                yield (
                    "\n\nNo tools were available. No command ran and no file was changed. "
                    "Ask for the code in chat or start a new Agent chat with tools enabled."
                )
                return
            if isinstance(exc, qwen.InvalidArguments):
                yield (f"\n\nThe arguments for `{exc.tool}` failed validation. "
                       "That call was not sent to the editor.")
                return
            yield (
                "\n\nI couldn't produce a valid call for the tools available in this chat. "
                "No tool ran for that call. Please attach the relevant file or paste the code."
            )
            return


def route(ids, recipients):
    routes = {n: tokens("=" + n + "<|message|>") for n in recipients}
    if len(routes) == 1:
        target = next(iter(routes))
        ids = (
            ids
            + routes[target]
            + (tokens(protocol.opening(target)) if target not in ("user", "commentary") else [])
        )
        scores = prefix.start(ids)
    else:
        scores = prefix.start(ids)
        while len(routes) > 1:
            options = sorted({v[0] for v in routes.values()})
            pick = (
                options[mx.argmax(scores[mx.array(options)]).item()]
                if len(options) > 1
                else options[0]
            )
            routes = {k: v[1:] for k, v in routes.items() if v[0] == pick}
            extra = [pick]
            if len(routes) == 1:
                target = next(iter(routes))
                extra += routes[target]
                if target not in ("user", "commentary"):
                    extra += tokens(protocol.opening(target))
            scores = prefix.feed(extra)
    return scores, target


def prepare(body, compact=False, *, retry=False):
    if store.family == "inkling_mm_model":
        return model.prepare(body)
    if store.family == "deepseek_v41":
        ids, recipients, tools = dsml.prepare(chat, body, compact=compact)
        if recipients == ("required",):
            ids += tokens("\n\n" + dsml.OPEN + "\n")
        return ids, recipients, tools
    if store.family in qwen.FAMILIES:
        if store.family == "qwen4_moe":
            qwen.validate_options(body, getattr(store, "mtp_depth", 0) or getattr(store, "qwen4_dflash", None))
            if body.get("prompt_cache_key") and getattr(store, "scheduler", None):
                raise ValueError("Keyed prompt caching requires a single Qwen4 lane")
        return qwen.prepare(
            chat, body, compact=compact, retry=retry, flash=store.family in qwen.FLASH_FAMILIES,
            effort=qwen.request_effort(body, store.family, getattr(store, "reasoning_effort", None)),
        )
    if store.family == "muse_spark":
        text, recipients, tools = protocol.prompt(body, compact=compact)
        return [200000] + tokens(text), recipients, tools
    if body.get("tools") and body.get("tool_choice") != "none":
        if store.family == "deepseek_v4":
            from .adapters import deepseek_agent
            return deepseek_agent.prepare(tok, body)
        raise ValueError("This adapter is text only. Select Ask and disable tools.")
    messages = []
    for msg in body["messages"]:
        role = msg["role"]
        if role == "developer":
            role = "system"
        if role not in ("system", "user", "assistant"):
            raise ValueError("Text messages only")
        messages.append(dict(role=role, content=protocol.clean(msg["content"])))
    if store.family == "deepseek_v4":
        from mlx_vlm.models.deepseek_v4.encoding_dsv4 import encode_messages

        # Keep the capability reminder near the request even after a long
        # editor prompt. Preserve the user message and prior instructions.
        if messages and messages[-1]["role"] == "user":
            messages.insert(-1, dict(role="system", content=(
                "This is text-only Ask mode. You have no tools, terminal, browser or filesystem. "
                "Answer directly. Never claim to inspect, create or test files. "
                "When asked to create files, provide their complete contents in this reply, "
                "each in a separate fenced code block preceded by its filename. "
                "Start with the first filename. Do not narrate planned actions."
            )))

        return (
            tok.encode(
                encode_messages(messages, thinking_mode="chat"), add_special_tokens=False
            ).ids,
            ("user",),
            None,
        )
    ids = chat.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=False,
    )
    if store.family == "glm5_next" and tok.decode(ids, skip_special_tokens=False).endswith(
        "<think>"
    ):
        ids = list(ids) + tok.encode("</think>", add_special_tokens=False).ids
    return list(ids), ("user",), None


class Server(HTTPServer):
    def get_request(self):
        sock, address = super().get_request()
        sock.settimeout(30)
        return sock, address

    def service_actions(self):
        if worker is not None and worker.proc.poll() is not None:
            raise RuntimeError("Inference worker exited. Free memory before restarting Badger.")
        hold = getattr(store, "idle_residency", None)
        if hold is not None and store.budget.phase == "idle":
            hold.poll(mx, time.monotonic(), log)
        store.budget.tick(mx.get_active_memory())


class BatchServer(ThreadingMixIn, Server):
    daemon_threads = True

    def service_actions(self):
        # The accept thread must never touch MLX or the model budget.
        pass

    def process_request(self, request, address):
        if not self.handlers.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except Exception:
            self.handlers.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.handlers.release()

    def run_batches(self, scheduler):
        self.handlers = BoundedSemaphore(3 * scheduler.capacity + 4)
        listener = Thread(target=self.serve_forever, args=(0.1,), daemon=True)
        listener.start()
        try:
            while listener.is_alive():
                if not scheduler.active:
                    scheduler.ready.wait(0.5)
                    scheduler.ready.clear()
                scheduler.step()
                store.budget.phase = f"batch {len(scheduler.active)}" if scheduler.active else "idle"
                store.budget.tick(mx.get_active_memory())
        finally:
            self.shutdown()
            listener.join()
            scheduler.close()


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/health", "/ready"):
            ready = worker is None or worker.proc.poll() is None
            return self.reply(200 if ready else 503, dict(ready=ready))
        if self.path == "/metrics":
            if not secrets.compare_digest(self.headers.get("Authorization", "").encode(), auth):
                return self.send_error(401)
            if isinstance(self.server, BatchServer):
                return self.send_error(501, "Serial engine counters only")
            data = "".join(f"badger_{k} {v}\n" for k, v in meter.totals.items()).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            return self.wfile.write(data)
        if self.path == "/v1/models":
            return self.reply(
                200,
                dict(
                    object="list",
                    data=[dict(id=NAME, object="model", owned_by="local")],
                ),
            )
        self.send_error(404)

    def do_POST(self):
        if self.path not in ("/v1/chat/completions", "/v1/chat/completions/count_tokens", responses.PATH):
            return self.send_error(404)
        if not any(
            secrets.compare_digest(self.headers.get(k, "").encode(), expected)
            for k, expected in [
                ("Authorization", auth),
                ("X-Badger-Key", auth[7:]),
                ("api-key", auth[7:]),
                ("x-api-key", auth[7:]),
            ]
        ):
            return self.send_error(401)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 2**20:
                raise ValueError("Invalid request length")
            body = json.loads(self.rfile.read(size))
            if self.path == responses.PATH:
                if store.family != "qwen4_moe":
                    raise ValueError("Local Responses currently requires Qwen4-35B")
                body = responses.as_chat(body)
            from .config import resolve_alias
            body["model"] = resolve_alias(body["model"], (NAME,))
            if body["model"] != NAME:
                raise ValueError("Unknown model")
            if "badger_verify_rows" in body and store.family != "deepseek_v41":
                raise ValueError("badger_verify_rows requires DeepSeek V4.1")
            lookup = body.setdefault("badger_lookup", self.server.lookup)
            if store.family == "deepseek_v41":
                ceiling = getattr(store, "mtp_depth", 0)
                depth = body.get("badger_mtp_depth", ceiling)
                if type(depth) is not int or not 0 <= depth <= ceiling:
                    raise ValueError(f"DeepSeek badger_mtp_depth must be 0..{ceiling}")
                if "badger_verify_rows" in body and body["badger_verify_rows"] != "auto":
                    if (body["badger_verify_rows"] != "measured" or not depth
                            or not getattr(store, "measured_rows", False)):
                        raise ValueError("Measured rows need --verify-rows measured and active DSpark")
                if type(lookup) is not int or not 0 <= lookup <= self.server.lookup:
                    raise ValueError(f"DeepSeek badger_lookup must be 0..{self.server.lookup}")
            elif type(lookup) is not int or not 0 <= lookup <= 256 or (lookup and worker is None):
                raise ValueError("badger_lookup requires Swift and an integer from 0 to 256")
            pattern = body.setdefault("badger_pattern", self.server.pattern)
            if (
                type(pattern) is not int
                or not 0 <= pattern <= 256
                or (pattern and worker is None)
            ):
                raise ValueError("badger_pattern requires Swift and an integer from 0 to 256")
            ids, recipients, tools = prepare(body, self.server.compact)
            if self.path == "/v1/chat/completions/count_tokens":
                return self.reply(200, dict(input_tokens=len(ids)))
            # VS Code can omit both token fields for text-only Flash Next chats.
            # A complete file plus the ATEM envelope may exceed 1024 tokens.
            full_budget = store.family in (*qwen.FLASH_FAMILIES, "deepseek_v4", "deepseek_v41", "inkling_mm_model") or (
                tools and (worker is not None or store.family == "muse_spark")
            )
            default_limit = OUTPUT if full_budget else min(1024, OUTPUT)
            if (qwen.request_effort(body, store.family, getattr(store, "reasoning_effort", None))
                    and not (body.get("max_completion_tokens") or body.get("max_tokens"))):
                from .adapters.flash_next import MAX_OUTPUT
                default_limit = min(MAX_OUTPUT, INPUT + OUTPUT - len(ids))
            limit = int(
                body.get("max_completion_tokens") or body.get("max_tokens") or default_limit
            )
            if not 1 <= limit <= max(OUTPUT, default_limit) or len(ids) > INPUT:
                if store.family in qwen.FLASH_FAMILIES:
                    message = (
                        f"Flash Next received {len(ids)} input tokens after formatting "
                        f"and a request for {limit} output tokens. "
                        f"Limits are {INPUT} input and 1–{OUTPUT} output. "
                        "Compact the conversation or start a new chat if the input is too long."
                    )
                    log("Rejected", message)
                    raise ValueError(message)
                raise ValueError(f"Limit is {INPUT} input and {OUTPUT} output tokens.")
            log(f"Accepted {len(ids)} input tokens, output limit {limit} tools {len(tools or {})}")
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            return self.reply(400, dict(error=dict(message=str(e))))
        meta = dict(id="chatcmpl-" + uuid.uuid4().hex, model=NAME, created=int(time.time()))
        stream = body.get("stream", False)
        options = body.get("stream_options")
        include_usage = isinstance(options, dict) and options.get("include_usage") is True
        batch = getattr(store, "scheduler", None)
        before = meter.history
        output = None

        def send(delta, reason=None):
            chunk = dict(
                **meta,
                object="chat.completion.chunk",
                choices=[dict(index=0, delta=delta, finish_reason=reason)],
            )
            self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())

        try:
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                if self.path != responses.PATH:
                    send(dict(role="assistant"))

                def pulse():
                    self.wfile.write(b": processing\n\n")

                if not batch:
                    store.pulse = pulse
            if self.path == responses.PATH:
                output = responses.Output(NAME, self.wfile.write if stream else None)
            answer = ""
            reason = "stop"
            msg = dict(role="assistant")
            for piece in chat_response(
                body, ids, limit, recipients, tools, self.server.compact
            ):
                if piece is None:
                    reason = "length"
                elif isinstance(piece, dict):
                    reason = "tool_calls"
                    if store.family == "muse_spark":
                        log("Muse validated tool call", piece["function"]["name"])
                    calls = msg.setdefault("tool_calls", [])
                    calls.append(piece)
                    if store.family in ("deepseek_v4", "deepseek_v41"):
                        log("DeepSeek validated tool call", piece["function"]["name"])
                    if output:
                        output.call(piece)
                    elif stream:
                        send(dict(tool_calls=[dict(index=len(calls) - 1, **piece)]))
                else:
                    if output:
                        output.text(piece)
                    elif stream:
                        send(dict(content=piece))
                    answer += piece
            msg["content"] = answer or None
            usage = batch.usage() if batch else meter.usage_since(before, len(ids))
            if output:
                response = output.finish(usage, reason == "length")
                if not stream:
                    self.reply(200, response)
            elif stream:
                send({}, reason)
                if include_usage:
                    # A separate terminal event carries usage. No user-visible text
                    # or tool arguments are added to the assistant message.
                    stats = dict(**meta, object="chat.completion.chunk", choices=[], usage=usage)
                    self.wfile.write(("data: " + json.dumps(stats) + "\n\n").encode())
                self.wfile.write(b"data: [DONE]\n\n")
                if os.getenv("BADGER_PROFILE") == "1":
                    log("Streaming usage", "sent" if include_usage else "not requested",
                        usage["prompt_tokens"], "input", usage["completion_tokens"], "output")
            else:
                self.reply(
                    200,
                    dict(
                        **meta,
                        object="chat.completion",
                        usage=usage,
                        choices=[dict(index=0, message=msg, finish_reason=reason)],
                    ),
                )
        except ValueError as e:
            log("Tool validation failed", str(e))
            if not stream:
                self.reply(422, dict(error=dict(message=str(e))))
            elif output:
                output.fail(str(e))
            else:
                self.wfile.write(
                    ("data: " + json.dumps(dict(error=dict(message=str(e)))) + "\n\n").encode()
                )
        except (BrokenPipeError, ConnectionResetError):
            log("Client disconnected")
        except MemoryError as e:
            if not batch:
                if worker is None:
                    prefix.reset()
                for page in store.budget.pages:
                    page.trim(0)
            log(str(e))
            if not stream:
                self.reply(503, dict(error=dict(message=str(e))))
            elif output:
                output.fail(str(e))
            else:
                self.wfile.write(
                    ("data: " + json.dumps(dict(error=dict(message=str(e)))) + "\n\n").encode()
                )
        finally:
            if not batch:
                store.pulse = None


def start(
    alias,
    p,
    checkpoint,
    plan,
    prompt,
    limit,
    key,
    vscode=False,
    swift=False,
    lookup=0,
    compact=False,
    pattern=0,
):
    global worker, meter, NAME, INPUT, OUTPUT, BATCH, store, model, tok, stops, chat, auth
    NAME, INPUT, OUTPUT, BATCH = alias, p["input"], p["output"], p["batch"]
    store = checkpoint
    tokenizer_root = getattr(store, "tokenizer_root", store.root)
    tok = Tokenizer.from_file(str(tokenizer_root / "tokenizer.json"))
    if store.family == "muse_spark":
        stops = {
            200001,
            tok.token_to_id("<|eot|>"),
            tok.token_to_id("<|eom|>"),
            tok.token_to_id("<|start|>"),
        }
    elif store.family in ("deepseek_v4", "deepseek_v41", "inkling_mm_model"):
        stops = {store.cfg["eos_token_id"]}
    else:
        from transformers import AutoTokenizer

        chat = AutoTokenizer.from_pretrained(
            str(tokenizer_root), local_files_only=True, trust_remote_code=False
        )
        eos = store.cfg.get("text_config", store.cfg).get("eos_token_id", chat.eos_token_id)
        stops = set(eos if isinstance(eos, list) else [eos])
        stops.add(chat.eos_token_id)
        if store.family in qwen.FLASH_FAMILIES:
            stops.update(store.cfg["eos_token_id"])
            if getattr(store, "reasoning_effort", None):
                if tok.token_to_id("</think>") is None or tok.token_to_id("</think>") in stops:
                    raise ValueError("Flash Next needs a dedicated thinking terminator")
                log("Flash Next thinking enabled", store.reasoning_effort)
    if prompt is None:
        ready_file = os.getenv("BADGER_MANAGER_READY")
        if ready_file:
            p = dict(p, port=0)
            key = os.environ.pop("BADGER_MANAGER_KEY")
        auth = ("Bearer " + key).encode()
        concurrency = getattr(store, "concurrency", 1)
        batched = concurrency > 1 or (plan.mode == "flash-mlx" and store.family != "qwen4_moe")
        server_type = BatchServer if batched else Server
        server = server_type(("127.0.0.1", p["port"]), Handler)
        server.lookup = lookup
        server.pattern = pattern
        server.compact = compact
    if store.family == "inkling_mm_model":
        from .adapters.inkling import Inkling
        model = Inkling(store, alias, plan, BATCH, prompt is None)
    elif swift:
        from .swift import SwiftWorker

        worker = SwiftWorker(store, alias, plan, BATCH, live=prompt is None, window=INPUT + OUTPUT)
        digits = [tok.token_to_id(str(n)) for n in range(10)]
        if digits[0] is not None and digits == list(range(digits[0], digits[0] + 10)):
            worker.zero = digits[0]
        log("Swift worker ready", worker.proc.pid)
    elif store.family == "deepseek_v41":
        from .adapters import deepseek_v41

        if getattr(store, "measured_rows", False):
            log("V4.1 DSpark measured verification enabled")
        store.cache_system = os.getenv(
            "BADGER_DEEPSEEK_SYSTEM_CACHE", "1" if compact else "0"
        ) == "1"
        store.early_cap = int(os.getenv("BADGER_DEEPSEEK_EARLY_TOKENS", "0"))
        if store.early_cap and not 3072 <= store.early_cap <= 22528:
            raise ValueError("BADGER_DEEPSEEK_EARLY_TOKENS must be 0 or 3072..22528")
        store.system_cap = int(os.getenv("BADGER_DEEPSEEK_SYSTEM_TOKENS", "12288"))
        if not 4096 <= store.system_cap <= 22528:
            raise ValueError("BADGER_DEEPSEEK_SYSTEM_TOKENS must be 4096..22528")
        store.lookup_depth = lookup
        if prompt is None:
            from .adapters.deepseek_cache import IdleResidency

            hold = IdleResidency(os.getenv("BADGER_DEEPSEEK_WARM_SECONDS", "0"))
            if hold.seconds:
                store.idle_residency = hold
                log(f"V4.1 Metal idle residency up to {hold.seconds}s after generation")
        model, chat = deepseek_v41.load(store, alias, plan, prompt is None)
        if store.cache_system and os.getenv("BADGER_DEEPSEEK_DISK") == "1":
            from .adapters.deepseek_disk import Disk, fingerprint
            from pathlib import Path
            try:
                store.disk = Disk(Path.home()/".cache"/"badger-inference"/"deepseek"/alias,
                                  fingerprint(store.root, mx), log)
            except OSError as exc:
                log("V4.1 disk cache disabled", str(exc))
        prefix.reset()
    else:
        if plan.mode in ("flash-mlx", "flash-ssd"):
            from .adapters import flash_mlx
            model = flash_mlx.load(store, alias, plan, prompt is None)
            if plan.mode == "flash-ssd":
                model.draft = None
                if store.ane_draft:
                    from .ane_trials import train_draft
                    log("Training local Flash Next draft for background verification")
                    model.draft = train_draft(chat, min_probability=0.5)
        else:
            model = load(store, alias, plan, prompt is None)
        if getattr(store, "ane_layers", 0):
            from .ane import install
            install(model, store.ane_layers, mx, log)
        if prompt is None and batched:
            from mlx_lm.generate import BatchGenerator

            from .batching import Scheduler

            def engine():
                return BatchGenerator(
                    model, stop_tokens=[[t] for t in stops if t is not None],
                    completion_batch_size=concurrency, prefill_batch_size=1,
                    prefill_step_size=min(BATCH, 512),
                )

            store.scheduler = Scheduler(engine, concurrency, log)
        elif plan.mode != "flash-ssd":
            prefix.reset()
    if prompt is not None:
        try:
            ids, recipients, tools = prepare(dict(messages=[dict(role="user", content=prompt)]))
            if len(ids) > INPUT or not 1 <= limit <= OUTPUT:
                raise ValueError("Outside profile token limits")
            for piece in generate(ids, limit, recipients, tools, lookup=lookup):
                print(piece or "", end="", flush=True)
            print()
            return
        finally:
            if worker is not None:
                worker.close()
    if vscode:
        from .vscode import register

        print(register(alias, p, store.adapter.tools, family=store.family))
    meter = SpeedMeter(alias)
    if ready_file:
        from pathlib import Path

        from .config import save

        save(Path(ready_file), dict(port=server.server_port, model=alias, pid=os.getpid()))
    log(f"Badger ready: http://127.0.0.1:{server.server_port}/v1   model={alias}")
    try:
        if batched:
            server.run_batches(store.scheduler)
        else:
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if worker is not None:
            worker.close()
        meter.close()
        meter = None
        server.server_close()
        status_file(alias).unlink(missing_ok=True)
