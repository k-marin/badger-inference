"""Single-sequence causal DFlash2 for the Qwen4-35B oQ4e checkpoint."""

import os
from functools import lru_cache
from types import SimpleNamespace

import mlx.core as mx
from mlx_vlm.models.qwen4_exp.language import (
    _create_qwen3_5_ssm_mask,
    _create_qwen4_exp_attention_mask,
)
from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel

from .qwen4_fast import prompt_index, verified_prefix
from .qwen4_moe import COPY, MATCH, _Continuations
from .qwen4_metal import COMMON, TAIL
from .qwen4_verify import BlockVerifier, target_tokens


TAPS = (19, 23, 27, 31, 35)
WINDOW = 2047


def load(directory):
    """Use the pinned causal attention primitives with Badger's verification loop."""
    import json

    # The generic draft config parser accepts only noncausal blocks. The pinned
    # Qwen4 checkpoint uses causal sliding attention in all five layers.
    fields = json.loads((directory / "config.json").read_text())
    fields.update(fields.pop("dflash_config"))
    if (tuple(fields["target_layer_ids"]) != TAPS or fields["is_causal"] is not True
            or fields["block_size"] != 8 or fields["sliding_window"] != WINDOW + 1):
        raise ValueError("Unsupported Qwen4 causal draft layout")
    cfg = SimpleNamespace(**fields, no_rope_layers=[], input_embedding_scale=1.0)
    draft = DFlash2DraftModel(cfg)
    weights = draft.sanitize(mx.load(str(directory / "model.safetensors")))
    draft.load_weights(list(weights.items()), strict=True)
    draft.eval()
    mx.eval(draft.parameters())
    return draft, sum(x.nbytes for x in weights.values())


class Context:
    """Prompt tail and absolute position for a fresh per-request draft KV cache."""

    def __init__(self, lm):
        self.lm = lm
        self.verifier = BlockVerifier(lm.model, TAPS)
        self.tail = None

    def prefill(self, inputs, cache, positions, last):
        model = self.lm.model
        if inputs.shape[1] == 1:
            # Keep the target's singleton reductions at a one-token boundary.
            v = self.verifier
            v.captured.clear()
            h = v._model(model, inputs, cache, None, positions)
            features = v.context(1)
            logits = self.lm.speculative_logits_from_hidden(h) if last else None
        else:
            h = mx.tile(model.embed_tokens(inputs), (1, 1, model.args.hc_count))
            fa = _create_qwen4_exp_attention_mask(h, cache[model.fa_idx])
            ss = _create_qwen3_5_ssm_mask(h, cache[model.ssm_idx])
            captured = []
            for i, (layer, entry) in enumerate(zip(model.layers, cache, strict=True)):
                if i - 1 in TAPS:
                    captured.append(layer.attn_hyper_connection(h)[0])
                h = layer(h, inputs, mask=ss if layer.is_linear else fa,
                          cache=entry, position_ids=positions)
            features = mx.concatenate(captured, axis=-1)
            logits = self.lm.lm_head(model.hyper_connection_mixer(h)[:, -1:]) if last else None
        if self.tail is not None:
            features = mx.concatenate([self.tail, features], axis=1)
        self.tail = mx.contiguous(features[:, -WINDOW:])
        mx.async_eval(self.tail)
        return logits


def branch_scores(draft, hidden, bonus):
    """Score each of the 16 possible successors of every draft predecessor."""
    head = draft.lm_head
    short = (not COMMON <= bonus < TAIL and getattr(head, "bits", None) == 6
             and head.weight.shape == (248320, 384) and head.mode == "affine")

    def project(rows):
        return mx.quantized_matmul(
            hidden, head.weight[rows], head.scales[rows], head.biases[rows],
            bits=head.bits, group_size=head.group_size, transpose=True)

    if short:
        logits = mx.concatenate([project(slice(COMMON)), project(slice(TAIL, None))], axis=-1)
    else:
        logits = head(hidden)
    selector = draft.candidate_selector
    k = selector.top_k
    ids = mx.argpartition(logits, -k, axis=-1)[0, :, -k:]
    unary = mx.take_along_axis(logits[0], ids, axis=-1)
    if short:
        ids = mx.where(ids < COMMON, ids, ids + TAIL - COMMON)
    ids = ids.astype(mx.int32)
    prior = mx.concatenate([mx.full((1, k), bonus, dtype=mx.int32), ids[:-1]], axis=0)
    projected = selector.hidden_projection(hidden)[0]
    edges = selector.predecessor_codebook(prior) * projected[:, None]
    transitions = edges @ selector.successor_codebook(ids).transpose(0, 2, 1)
    return ids, mx.softmax(transitions.astype(mx.float32) + unary[:, None, :], axis=-1)


def trace_path(ids, best, peak):
    # Score all transitions together. Only the short walk depends on the
    # preceding decision. Return one path with its conditional probabilities.
    step = mx.zeros((1,), dtype=mx.uint32)
    path, confidence = [], []
    for i in range(ids.shape[0]):
        confidence.append(peak[i, step])
        step = best[i, step]
        path.append(ids[i, step])
    return mx.concatenate(path)[None], mx.concatenate(confidence)


def alternate(ids, best, peak, emitted):
    """After a mismatch, follow the branch rooted at the target correction."""
    cut = len(emitted) - 1
    if cut + 4 > ids.shape[0]:
        return []
    candidates = ids[cut:].tolist()
    if emitted[-1] not in candidates[0]:
        return []
    rank = candidates[0].index(emitted[-1])
    suffix = []
    for choices, links, scores in zip(candidates[1:], best[cut + 1:].tolist(),
                                      peak[cut + 1:].tolist(), strict=True):
        if scores[rank] < 0.925:
            break
        rank = links[rank]
        suffix.append(choices[rank])
    # Short or uncertain suffixes are better left to a fresh neural draft.
    return suffix if len(suffix) >= 3 else []


def verification_width(confidence):
    """Maximize expected committed tokens per estimated verification cost."""
    # Short coding probes showed overconfidence in the middle of the range.
    # A cycle's fixed cost was about five times its marginal cost per row.
    best, mass, expected = 0.0, 1.0, 1.0
    width = 1
    for rows, probability in enumerate(confidence, 2):
        mass *= probability ** 1.5
        expected += mass
        rate = expected / (4.8 + rows)
        if rows % 2 == 0 and rate > best:
            best, width = rate, rows
    return width


@lru_cache(maxsize=1)
def _projection_stream():
    # The serving thread owns both the target and the draft for its lifetime.
    return mx.new_thread_local_stream(mx.gpu)


class Projection:
    """Queue the next draft context when layer 36 starts. Never write speculative KV."""

    def __init__(self, draft):
        self.draft = draft
        self.ready = None

    def prepare(self, taps):
        with mx.stream(_projection_stream()):
            context = self.draft.hidden_norm(self.draft.fc(mx.concatenate(taps, axis=-1)))
            projected = self.draft._project_context_kv(context)
            mx.async_eval(context, projected)
            self.ready = context, projected

    def hidden(self, block, features, cache):
        if self.ready is None:
            return self.draft._hidden(block, features, cache)
        context, projected = self.ready
        self.ready = None
        # The transaction has now committed. Discard every rejected row.
        count = features.shape[1]
        x = self.draft._embed_input_tokens(block)
        for i, (layer, entry) in enumerate(zip(self.draft.layers, cache, strict=True)):
            kv = tuple(v[:, :count] for v in projected[i]) if projected else None
            x = layer(x, context[:, :count], self.draft.rope, entry, kv)
        return self.draft.norm(x)


def rounds(target, cache, context, bonus, offset, remaining, stats, *, hint=None, prompt=()):
    lm, draft = target.language, target.dflash
    verifier = context.verifier
    projection = Projection(draft)
    ahead = os.getenv("BADGER_QWEN4_DRAFT_AHEAD") == "1"
    draft_cache = draft.make_cache()
    features = context.tail
    for entry in draft_cache:
        entry.offset = offset - features.shape[1]
    sources = prompt_index(prompt, MATCH, COPY)
    history = _Continuations()
    history.append([bonus])
    cycles = rows = copied = hits = branches = branch_hits = 0
    alternative = []
    while remaining:
        width = min(8, remaining)
        predicted = hint.propose(remaining) if hint else []
        proposal = predicted
        if not proposal and width == 8:
            end = sources.get(tuple(history.history[-MATCH:]))
            proposal = prompt[end:end + COPY] if end is not None else history.propose(COPY)
        branch = bool(alternative and not proposal and remaining > 1)
        proposal = proposal or alternative[:remaining - 1]
        alternative = []
        if proposal:
            projection.ready = None
            guesses = mx.array([proposal], dtype=mx.int32)
            width = len(proposal) + 1
        elif width == 1:
            guesses = mx.zeros((1, 0), dtype=mx.int32)
        else:
            # Copied rows bypass the neural draft. Catch up its sliding KV
            # exactly once when the next neural proposal is needed.
            if features.shape[1] > WINDOW:
                draft_cache = draft.make_cache()
                for entry in draft_cache:
                    entry.offset = offset - WINDOW
                features = features[:, -WINDOW:]
            block = mx.array([[bonus] + [draft.config.mask_token_id] * (width - 1)], dtype=mx.int32)
            hidden = projection.hidden(block, features, draft_cache)[:, 1:]
            ids, probabilities = branch_scores(draft, hidden, bonus)
            best = mx.argmax(probabilities, axis=-1)
            peak = mx.max(probabilities, axis=-1)
            guesses, confidence = trace_path(ids, best, peak)
            if target.adaptive_rows:
                mx.eval(guesses, confidence, ids, best, peak)
                width = verification_width(confidence.tolist())
                guesses = guesses[:, :width - 1]
        inputs = mx.concatenate([mx.array([[bonus]], dtype=mx.int32), guesses], axis=1)
        verifier.prepare_next = projection.prepare if ahead and not proposal and remaining > width else None
        states, transaction = verifier.verify(lm, inputs, cache)
        try:
            winners = target_tokens(lm, states)
            mx.eval(winners, guesses)
            emitted = verified_prefix(guesses.tolist()[0], winners.tolist()[0], remaining)
            committed = verifier.context(len(emitted))
            transaction.commit([len(emitted)])
        except BaseException:
            transaction.abort()
            raise
        if proposal:
            features = mx.concatenate([features, committed], axis=1)[:, -WINDOW - 1:]
            mx.async_eval(features)
            if branch:
                branches += 1
                branch_hits += len(emitted) - 1
            else:
                copied += 1
                hits += len(emitted) - 1
            if len(emitted) <= 3:
                history.cooldown = 2
        else:
            features = committed
            if target.adaptive_rows and len(emitted) < width:
                alternative = alternate(ids, best, peak, emitted)
        if hint:
            hint.advance(emitted, predicted)
        history.append(emitted)
        offset += len(emitted)
        cycles += 1
        rows += width
        if stats is not None:
            stats.update(cycles=cycles, verify_rows=rows, drafter="dflash2",
                         branch_cycles=branches, branch_accepted=branch_hits,
                         copy_cycles=copied, copy_accepted=hits)
        bonus = emitted[-1]
        remaining -= len(emitted)
        yield from emitted
