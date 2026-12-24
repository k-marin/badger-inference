"""One authenticated, single-flight loopback server per model."""

import json
import os
import secrets
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer

import mlx.core as mx
import psutil
from mlx_lm.models.cache import make_prompt_cache
from tokenizers import Tokenizer

from .adapters import protocol, qwen
from .budget import status_file
from .engine import G, load, log

worker = None


def tokens(s):
    return tok.encode(s, add_special_tokens=False).ids


class Prefix:
    def reset(self):
        self.ids = []
        self.kv = make_prompt_cache(model)

    def start(self, ids):
        if not hasattr(self, "kv"):
            self.reset()
        same = 0
        for a, b in zip(self.ids, ids[:-1]):
            if a != b:
                break
            same += 1
        if (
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

    def feed(self, ids):
        for n in range(0, len(ids), BATCH):
            chunk = ids[n : n + BATCH]
            store.budget.phase = (
                f"prompt {n + 1}-{n + len(chunk)} of {len(ids)}"
                if len(ids) > 1
                else "generating"
            )
            try:
                if store.budget.mode == "resident":
                    store.budget.tick(mx.get_active_memory())
                    if (
                        getattr(store, "pulse", None)
                        and time.monotonic() - getattr(store, "last", 0) > 5
                    ):
                        store.pulse()
                        store.last = time.monotonic()
                result = model(mx.array([chunk]), cache=self.kv)
                scores = (result.logits if store.adapter.vlm else result)[0, -1]
                mx.eval(scores)
                self.ids.extend(chunk)
            except BaseException:
                try:
                    if getattr(store, "pipeline", False):
                        mx.synchronize()
                finally:
                    self.reset()
                raise
        return scores


prefix = Prefix()


def generate(ids, limit, recipients=("user",), tools=None, lookup=0, pattern=0):
    started = time.monotonic()
    old = store.reads, store.hits
    track = getattr(store, "history_enabled", False)
    if track:
        store.tracking = False
        for p in store.budget.pages:
            p.slots.predict()
    profile = store.budget.mode == "hybrid" and os.getenv("BADGER_PROFILE") == "1"
    first = None
    stages = getattr(store, "stages", 0)
    ahead = getattr(store, "ahead", None)
    if profile and ahead:
        queued, used = ahead.scheduled, ahead.used
    emitted = ""
    result = []
    # Detect Flash Next XML even in chats with no tools. Never leak a
    # fabricated workspace operation as a successful text response.
    native = store.family == "qwen4_exp" or (store.family == "qwen3_next" and bool(tools))
    required = native and recipients == ("required",)
    pending = required
    stream = None
    try:
        if worker is not None:
            stream = worker.tokens(ids, limit, stops, lookup, pattern)
            target = "user"
        elif store.family != "muse_spark":
            scores = prefix.start(ids)
            store.tracking = track
            target = "user"
        else:
            scores, target = route(ids, recipients)
            if getattr(store, "draft", 0) and target == "user":
                from .muse_draft import tokens as draft_tokens

                store.tracking = track
                stream = draft_tokens(
                    model, prefix, scores, stops, limit, store.draft, log if profile else None
                )
        for step in range(limit):
            i = next(stream, None) if stream is not None else mx.argmax(scores).item()
            if i is None or i in stops:
                if target != "user" or pending:
                    raise ValueError("Incomplete tool request")
                return
            if profile:
                last = (time.monotonic(), store.reads, store.hits)
                if first is None:
                    first = last
            result.append(i)
            # Once inside XML there is no text to stream. Decode the entire
            # payload only when the closing marker can be complete. The
            # marker is ASCII, at most one byte per fallback token.
            if (
                worker is not None
                and pending
                and qwen.CLOSE
                not in tok.decode(result[-(len(qwen.CLOSE) + 1) :], skip_special_tokens=True)
            ):
                continue
            text = tok.decode(result, skip_special_tokens=True)
            if native:
                visible, call = qwen.split((qwen.OPEN if required else "") + text)
                pending = call is not None
                if pending and not tools:
                    raise qwen.InvalidCall("No functions available")
                if pending and qwen.CLOSE in call:
                    try:
                        parsed = qwen.parse(call.split(qwen.CLOSE, 1)[0], tools)
                    except ValueError as exc:
                        raise qwen.InvalidCall(str(exc)) from exc
                    yield parsed
                    return
                text = visible
            if target != "user":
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
            if step + 1 < limit and stream is None:
                scores = prefix.feed([i])
        if target != "user" or pending:
            raise ValueError("Tool request exceeded output budget")
        yield None
    finally:
        if track:
            store.tracking = False
        if ahead:
            ahead.finish()
        if stream is not None:
            stream.close()
        if first is not None:
            dt, reads, hits = (end - begin for begin, end in zip(first, last))
            n = len(result) - 1
            log(f"Hybrid profile | first {first[0]-started:.3f}s | {n} after first "
                f"in {dt:.4f}s | {n/dt if dt else 0:.2f} t/s | {reads} reads | {hits} hits")
        if profile and getattr(store, "stages", 0) > stages:
            log("Muse staged layers", store.stages - stages)
        if profile and ahead:
            count, useful = ahead.scheduled - queued, ahead.used - used
            kind = "Muse" if store.family == "muse_spark" else "Expert"
            log(f"{kind} prefetch | scheduled {count} | used {useful} | extra {count-useful}")
        store.budget.phase = "idle"
        store.budget.tick(mx.get_active_memory(), True)
        log(
            ("\n" if not store.budget.live else "")
            + f"{len(result)} generated in {time.monotonic() - started:.1f}s including prompt,",
            store.reads - old[0],
            "expert reads,",
            store.hits - old[1],
            "cache hits,",
            round(psutil.Process(worker.proc.pid if worker else None).memory_info().rss / G, 1),
            "GiB resident",
        )


def chat_response(body, ids, limit, recipients, tools, compact=False):
    # A client retry would replay the same greedy output. Retry locally with
    # explicit tool guidance only before any assistant content is committed.
    sent = False
    for attempt in range(2):
        try:
            for piece in generate(
                ids,
                limit,
                recipients,
                tools,
                body.get("badger_lookup", 0),
                body.get("badger_pattern", 0),
            ):
                if piece == "":
                    continue
                sent = True
                yield piece
            return
        except qwen.InvalidCall as exc:
            log("Rejected tool call", str(exc))
            if recipients == ("required",):
                raise
            if not sent and not attempt:
                revised, recipients, tools = prepare(body, compact, retry=True)
                if len(revised) <= INPUT:
                    ids = revised
                    continue
            if not tools:
                yield (
                    "\n\nNo tools were available. No command ran and no file was changed. "
                    "Ask for the code in chat or start a new Agent chat with tools enabled."
                )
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
            + (tokens(protocol.opening(target)) if target != "user" else [])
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
                if target != "user":
                    extra += tokens(protocol.opening(target))
            scores = prefix.feed(extra)
    return scores, target


def prepare(body, compact=False, *, retry=False):
    if store.family in qwen.FAMILIES:
        return qwen.prepare(
            chat, body, compact=compact, retry=retry, flash=store.family == "qwen4_exp"
        )
    if store.family == "muse_spark":
        text, recipients, tools = protocol.prompt(body)
        return [200000] + tokens(text), recipients, tools
    if body.get("tools") and body.get("tool_choice") != "none":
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
            raise RuntimeError("Swift worker exited. Free memory before restarting Badger.")
        store.budget.tick(mx.get_active_memory())


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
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
        if self.path != "/v1/chat/completions":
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
            if body["model"] != NAME:
                raise ValueError("Unknown model")
            lookup = body.setdefault("badger_lookup", self.server.lookup)
            if type(lookup) is not int or not 0 <= lookup <= 256 or (lookup and worker is None):
                raise ValueError("badger_lookup requires Swift and an integer from 0 to 256")
            pattern = body.setdefault("badger_pattern", self.server.pattern)
            if (
                type(pattern) is not int
                or not 0 <= pattern <= 256
                or (pattern and worker is None)
            ):
                raise ValueError("badger_pattern requires Swift and an integer from 0 to 256")
            ids, recipients, tools = prepare(body, self.server.compact)
            # VS Code can omit both token fields for text-only Flash Next chats.
            # Keep the advertised reply budget for these and Swift tool calls.
            full_budget = store.family == "qwen4_exp" or (worker is not None and tools)
            default_limit = OUTPUT if full_budget else min(1024, OUTPUT)
            limit = int(
                body.get("max_completion_tokens") or body.get("max_tokens") or default_limit
            )
            if not 1 <= limit <= OUTPUT or len(ids) > INPUT:
                raise ValueError(f"Limit is {INPUT} input and {OUTPUT} output tokens.")
            log(
                "Accepted",
                len(ids),
                "input tokens, output limit",
                limit,
                "tools",
                len(tools or {}),
            )
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            return self.reply(400, dict(error=dict(message=str(e))))
        meta = dict(id="chatcmpl-" + uuid.uuid4().hex, model=NAME, created=int(time.time()))
        stream = body.get("stream", False)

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
                send(dict(role="assistant"))

                def pulse():
                    self.wfile.write(b": processing\n\n")

                store.pulse = pulse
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
                    msg["tool_calls"] = [piece]
                    if stream:
                        send(dict(tool_calls=[dict(index=0, **piece)]))
                else:
                    if stream:
                        send(dict(content=piece))
                    answer += piece
            msg["content"] = answer or None
            if stream:
                send({}, reason)
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                self.reply(
                    200,
                    dict(
                        **meta,
                        object="chat.completion",
                        choices=[dict(index=0, message=msg, finish_reason=reason)],
                    ),
                )
        except ValueError as e:
            log("Tool validation failed", str(e))
            if not stream:
                self.reply(422, dict(error=dict(message=str(e))))
            else:
                self.wfile.write(
                    ("data: " + json.dumps(dict(error=dict(message=str(e)))) + "\n\n").encode()
                )
        except (BrokenPipeError, ConnectionResetError):
            log("Client disconnected")
        except MemoryError as e:
            if worker is None:
                prefix.reset()
            for page in store.budget.pages:
                page.trim(0)
            log(str(e))
            if not stream:
                self.reply(503, dict(error=dict(message=str(e))))
            else:
                self.wfile.write(
                    ("data: " + json.dumps(dict(error=dict(message=str(e)))) + "\n\n").encode()
                )
        finally:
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
    global worker, NAME, INPUT, OUTPUT, BATCH, store, model, tok, stops, chat, auth
    NAME, INPUT, OUTPUT, BATCH = alias, p["input"], p["output"], p["batch"]
    store = checkpoint
    tok = Tokenizer.from_file(str(store.root / "tokenizer.json"))
    if store.family == "muse_spark":
        stops = {
            200001,
            tok.token_to_id("<|eot|>"),
            tok.token_to_id("<|eom|>"),
            tok.token_to_id("<|start|>"),
        }
    elif store.family == "deepseek_v4":
        stops = {store.cfg["eos_token_id"]}
    else:
        from transformers import AutoTokenizer

        chat = AutoTokenizer.from_pretrained(
            str(store.root), local_files_only=True, trust_remote_code=False
        )
        eos = store.cfg.get("text_config", store.cfg).get("eos_token_id", chat.eos_token_id)
        stops = set(eos if isinstance(eos, list) else [eos])
        stops.add(chat.eos_token_id)
        if store.family == "qwen4_exp":
            stops.update(store.cfg["eos_token_id"])
    if prompt is None:
        auth = ("Bearer " + key).encode()
        server = Server(("127.0.0.1", p["port"]), Handler)
        server.lookup = lookup
        server.pattern = pattern
        server.compact = compact
    if swift:
        from .swift import SwiftWorker

        worker = SwiftWorker(store, alias, plan, BATCH, live=prompt is None)
        digits = [tok.token_to_id(str(n)) for n in range(10)]
        if digits[0] is not None and digits == list(range(digits[0], digits[0] + 10)):
            worker.zero = digits[0]
        log("Swift worker ready", worker.proc.pid)
    else:
        model = load(store, alias, plan, prompt is None)
        prefix.reset()
    if prompt is not None:
        try:
            ids, recipients, tools = prepare(dict(messages=[dict(role="user", content=prompt)]))
            if len(ids) > INPUT or not 1 <= limit <= OUTPUT:
                raise ValueError("Outside profile token limits")
            for piece in generate(ids, limit, recipients, tools):
                print(piece or "", end="", flush=True)
            print()
            return
        finally:
            if worker is not None:
                worker.close()
    if vscode:
        from .vscode import register

        print(register(alias, p, store.adapter.tools))
    log(f"Badger ready: http://127.0.0.1:{p['port']}/v1   model={alias}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if worker is not None:
            worker.close()
        server.server_close()
        status_file(alias).unlink(missing_ok=True)
