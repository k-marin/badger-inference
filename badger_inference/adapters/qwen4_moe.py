"""Text inference for the full Qwen4-35B-A3B oQ4e MTP checkpoint."""

from pathlib import Path
from types import SimpleNamespace

from .flash_next import PLE

MODEL = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"
ANCHOR = 16384
# Fast retains shorter system/tool prefixes.
FAST_POINTS = {512: "early", 4096: "system_prefix", 8192: "tools_prefix", 20480: "shared"}
MATCH = 14
COPY = 7
DEFAULT_DFLASH2 = Path("~/.cache/badger-inference/qwen4-35b-dflash2")


def dflash2_weights(directory):
    """Pin the causal draft, including its tap layout, before allocating the target."""
    import hashlib

    root = directory.expanduser().resolve()
    for name, digest in (
        ("config.json", "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f"),
        ("model.safetensors", "9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1"),
    ):
        path = root / name
        if not path.is_file():
            raise ValueError(f"Missing Qwen4 DFlash2 file {path}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Expected incoai/Qwen4-35B-A3B-DFlash2 revision c57d1bbc ({name})")
    return root


def validate(store):
    text = store.cfg["text_config"]
    expected = dict(hidden_size=2048, num_hidden_layers=40, num_experts=256,
                    num_experts_per_tok=8, moe_intermediate_size=512,
                    heads_per_ngram=8, ngram_size=3, ple_layer_ids=[2],
                    ngram_vocab_size_base=10000000, split_ngram_parts=128,
                    vocab_size=248320, mtp_num_hidden_layers=1)
    if (any(text.get(k) != v for k, v in expected.items())
            or store.cfg["quantization"]["bits"] != 4
            or store.cfg.get("eos_token_id") != [248046, 248044]
            or "mtp.fc_embedding.weight" not in store.index
            or list(store.layouts) != [f"model.layers.{i}.mlp.switch_mlp." for i in range(40)]
            or any(layout[:3] != (256, 2048, 512) for layout in store.layouts.values())):
        raise ValueError(f"Expected {MODEL}")
    for i in range(128):
        key = PLE + str(i)
        if store.quant(key) != dict(group_size=32, bits=4):
            raise ValueError(f"Invalid PLE quantization at {key}")
        for suffix, dtype, width in (("weight", "U32", 16), ("scales", "BF16", 4),
                                     ("biases", "BF16", 4)):
            entry = store.index.get(key + "." + suffix)
            if not entry or entry[3:] != (dtype, (1250028, width)):
                raise ValueError(f"Invalid PLE tensor {key}.{suffix}")


def choose_plan(store, profile, requested, gb, usable):
    from ..planning import G, GB, Plan

    if requested not in ("auto", "resident") or profile.get("ple_ram_shards"):
        raise ValueError("Qwen4-35B requires resident experts and mapped PLE")
    kv = 4 * 2 * 256 * 10 * (profile["input"] + profile["output"])
    # Budget for temporary arrays, recurrent state and speculative verification.
    need = store.total - store.ple_bytes + kv + 12 * G
    lanes = getattr(store, "concurrency", 1)
    if lanes > 1:
        if getattr(store, "mtp_depth", 0) or getattr(store, "qwen4_dflash", None):
            raise ValueError("Continuous batching requires target-only Qwen4")
        # Per-sequence KV, recurrent windows, index blocks and padding.
        need += (lanes - 1) * (kv + G)
    if lanes == 1 and gb >= 48 and profile["input"] > ANCHOR:
        need += 2 * G
    if gb >= 64 and getattr(store, "native_fast", False):
        need += 4 * G
    if lanes == 1 and gb >= 64:
        need += 2 * G  # Two keyed 16K prompt snapshots, plus short anchors.
    if getattr(store, "qwen4_dflash", None):
        # BF16 draft, sliding context, projections and cached prompt tails.
        need += 2 * G
    if usable < need:
        raise MemoryError(f"Qwen4-35B needs {need / GB:.2f} GB, usable {usable / GB:.2f} GB")
    return Plan("flash-mlx", gb, need, need, usable,
                "MLX Q4 target and mapped PLE")


def load_draft(store, language, depth):
    """Attach the checkpoint's own MTP head without loading a second backbone."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_vlm.speculative.drafters.qwen4_exp_mtp.config import Qwen4ExpMTPConfig
    from mlx_vlm.speculative.drafters.qwen4_exp_mtp.qwen4_exp_mtp import Qwen4ExpMTPDraftModel

    from ..engine import array

    cfg = Qwen4ExpMTPConfig(text_config=store.cfg["text_config"], block_size=depth + 1)
    draft = Qwen4ExpMTPDraftModel(cfg)
    draft.validate_target_compatibility(language)

    def quant(path, layer):
        key = "mtp." + path
        return store.quant(key) if key + ".scales" in store.index else False

    nn.quantize(draft, class_predicate=quant)
    weights = draft.sanitize({k: array(store.tensor(k)) for k in store.index if k.startswith("mtp.")})
    draft.load_weights(list(weights.items()), strict=True)
    draft.eval()
    mx.eval(draft.parameters())
    return draft, sum(v.nbytes for v in weights.values())


def _snapshot(state, copy):
    # ArraysCache owns a mutable list, QSAKVCache also carries positions,
    # compressed index blocks and an integer compression ratio.
    if isinstance(state, (list, tuple)):
        return type(state)(_snapshot(v, copy) for v in state)
    return state if state is None or isinstance(state, int) else copy(state)


def _restore(target, ids, cache, stats=None, context=None):
    # A compacted turn may still share a shorter exact system/tool prefix.
    slots = ("prompt", "anchor", *FAST_POINTS.values())
    points = [(key, saved) for key in slots if (saved := getattr(target, key, None)) is not None]
    for key, (prefix, states, *tail) in sorted(points, key=lambda item: -len(item[1][0])):
        if len(ids) <= len(prefix) or ids[:len(prefix)] != prefix:
            continue
        if context is not None:
            if not tail:
                continue
            context.tail = tail[0]
        setattr(target, key, None)
        for layer, state in zip(cache, states, strict=True):
            layer.state = state
        if stats is not None:
            stats["cache_source"] = key
        return len(prefix)
    return 0


def prefix_slots(target, key):
    """Keep independent single-lane sessions. A key never bypasses token equality."""
    if key is None:
        return target
    if not hasattr(target, "keyed"):
        target.keyed = {}
    slots = target.keyed.pop(key, None)
    if slots is None:
        if len(target.keyed) >= getattr(target, "key_limit", 1):
            target.keyed.pop(next(iter(target.keyed)))
        slots = SimpleNamespace()
    target.keyed[key] = slots
    return slots


def tokens(target, ids, limit, depth, batch, heartbeat, stats=None, *, agent=False,
           cache_key=None, prediction=None):
    """Reuse an exact prefill boundary and verify every draft against the target."""
    import mlx.core as mx

    language = target.language
    cache = target.make_cache()
    context = None
    if getattr(target, "dflash", None) is not None:
        from . import qwen4_dflash
        context = qwen4_dflash.Context(language)
    slots = prefix_slots(target, cache_key)
    reused = _restore(slots, ids, cache, stats, context)
    if stats is not None:
        stats["cached"] = reused
        stats["mtp_depth"] = depth
    # Leave a suffix for the final logits. Bound retained KV/index data.
    boundary = min(32768 if cache_key is None else ANCHOR, len(ids) - 1) // batch * batch
    points = {boundary: "prompt"}
    if cache_key is not None:
        points.update({512: "early", 4096: "system_prefix"})
    elif getattr(target, "keep_anchor", False):
        points[ANCHOR] = "anchor"
    if cache_key is None and agent and getattr(target, "agent_resume", False):
        points.update(FAST_POINTS)

    def checkpoint(end):
        if end in points and end % batch == 0:
            states = [_snapshot(c.state, mx.array) for c in cache]
            saved = (ids[:end], states)
            if context is not None:
                saved += (context.tail,)
            setattr(slots, points[end], saved)

    if reused:
        checkpoint(reused)
    for start in range(reused, len(ids), batch):
        heartbeat()
        chunk = mx.array([ids[start:start + batch]])
        last = start + batch >= len(ids)
        positions = mx.broadcast_to(mx.arange(start, start + chunk.shape[1]), (3, 1, chunk.shape[1]))
        if context is not None:
            logits = context.prefill(chunk, cache, positions, last)
        else:
            result = language(chunk, cache=cache, position_ids=positions, logits_to_keep=1,
                              skip_logits=not last, return_hidden=bool(depth and last))
            logits = result.logits
        mx.eval(logits if last else [], [c.state for c in cache])
        checkpoint(start + chunk.shape[1])

    token = mx.argmax(logits[:, -1], axis=-1)
    hint = None
    if prediction:
        from .qwen4_fast import Prediction
        hint = Prediction(prediction, token.item(), stats)
    if context is not None:
        bonus = token.item()
        yield bonus
        if limit > 1:
            yield from qwen4_dflash.rounds(target, cache, context, bonus, len(ids), limit - 1,
                                          stats, hint=hint, prompt=ids)
        return
    if not depth:
        # Queue one forward step while the host decodes and streams the previous token.
        for i in range(limit):
            if i + 1 < limit:
                logits = target(token[:, None], cache)
                following = mx.argmax(logits[:, -1], axis=-1)
                mx.async_eval(following)
            yield token.item()
            if i + 1 < limit:
                token = following
        return

    bonus = token.item()
    yield bonus
    if limit > 1:
        hidden = result.hidden_states[-1][:, -1:]
        if getattr(target, "native_fast", False) or hint is not None:
            from .qwen4_fast import rounds
            yield from rounds(target, cache, hidden, bonus, len(ids), limit - 1, depth,
                              stats, prompt=ids, hint=hint)
        else:
            yield from _rounds(target, cache, hidden, bonus, len(ids), limit - 1, depth, stats)


class _Continuations:
    """Request-local, bounded lookup of repeated generated token sequences."""

    def __init__(self, match=MATCH):
        self.match = match
        self.history = []
        self.ends = {}
        self.cooldown = 0

    def append(self, tokens):
        for token in tokens:
            h = self.history
            if len(h) >= self.match:
                self.ends[tuple(h[-self.match:])] = len(h)
            h.append(token)

    def propose(self, width):
        if self.cooldown:
            self.cooldown -= 1
            return []
        h = self.history
        end = self.ends.get(tuple(h[-self.match:]))
        if end is None or len(h) - end < width:
            return []
        return h[end:end + width]


def _rounds(target, cache, hidden, bonus, offset, remaining, depth, stats):
    """Greedy Qwen4 only. The target checks every copied or MTP candidate."""
    import mlx.core as mx
    from mlx_vlm.speculative.mtp import _mtp_verify_target, _speculative_walk, generation_stream

    lm, draft = target.language, target.draft
    draft.reset(lm)
    draft.set_shared_kv({}, offset)
    index = _Continuations()
    index.append([bonus])
    cycles = copied = hits = 0

    def greedy(logits):
        return mx.argmax(logits, axis=-1)

    while remaining:
        proposal = index.propose(COPY) if remaining > COPY else []
        width = len(proposal) or min(depth, remaining)
        with mx.stream(generation_stream):
            if proposal:
                guesses = mx.array([proposal], dtype=mx.int32)
            else:
                guesses = draft.draft_block(bonus, hidden, None, width + 1, greedy, greedy=True)
            inputs = mx.concatenate([mx.array([[bonus]], dtype=mx.int32), guesses], axis=1)
            result = _mtp_verify_target(lm, inputs, cache, greedy)
            try:
                mx.async_eval(result.target_tokens, result.hidden)
                accepted, emitted = _speculative_walk(guesses, result.target_tokens, remaining)
                if len(emitted) < remaining:
                    draft.accept_verified_tokens(result.hidden, guesses, accepted, emitted,
                                                 greedy, greedy=True)
                result.commit(lm, cache, accepted, width + 1)
            except BaseException:
                result.abort()
                raise
            hidden = result.hidden[:, accepted:accepted + 1]
        cycles += 1
        if proposal:
            copied += 1
            hits += accepted
            if accepted < depth:
                index.cooldown = 2
        if stats is not None:
            stats.update(cycles=cycles, copy_cycles=copied, copy_accepted=hits)
        index.append(emitted)
        bonus = emitted[-1]
        remaining -= len(emitted)
        yield from emitted
