"""Single-request Qwen4 decoding using only the checkpoint's embedded MTP head."""


def verified_prefix(proposed, winners, remaining):
    """Keep matching candidates and the first target correction or bonus."""
    if len(winners) != len(proposed) + 1 or remaining <= 0:
        raise ValueError("Invalid verification window")
    count = 0
    for guess, winner in zip(proposed, winners):
        if guess != winner or count + 1 >= remaining:
            break
        count += 1
    return winners[:count + 1]


def predict_token(head, x, shortlist=False):
    import mlx.core as mx

    if (mx.metal.is_available() and head.weight.shape == (248320, 384)
            and head.bits == 6 and head.group_size == 64 and head.mode == "affine"
            and x.shape == (1, 1, 2048)):
        from .qwen4_metal import COMMON, TAIL, scores
        if shortlist:
            logits = scores(head, x, ranges=(COMMON, TAIL))
            idx = mx.argmax(logits, axis=-1).astype(mx.int32)
            return mx.where(idx < COMMON, idx, idx + (TAIL - COMMON))
        logits = scores(head, x)
    else:
        logits = head(x)
    return mx.argmax(logits, axis=-1).astype(mx.int32)


class Draft:
    """Request-local draft cache. Defer projection until a prediction is needed."""

    def __init__(self, target, offset):
        self.lm = target.language
        self.head = target.draft
        self.cache = self.head.make_cache()
        self.position = offset
        self.pending = 0
        self.seed = None
        self.full_rounds = 0

    def advance(self, tokens, hidden):
        import mlx.core as mx
        from mlx_vlm.models.qwen4_exp.language import _create_qwen3_5_attention_mask

        x = self.head.fuse_inputs(self.lm.model.embed_tokens(tokens), hidden)
        positions = mx.arange(self.position, self.position + tokens.shape[1])[None]
        mask = _create_qwen3_5_attention_mask(x, self.cache[0])
        for layer, cache in zip(self.head.layers, self.cache, strict=True):
            x = layer(x, tokens, mask=mask, cache=cache, position_ids=positions)
        self.position += tokens.shape[1]
        return x[:, -1:]

    def predict(self, bonus, hidden, width):
        import mlx.core as mx

        x = self.seed
        if x is None:
            # The initial anchor belongs to the committed sequence.
            x = self.advance(mx.array([[bonus]], dtype=mx.int32), hidden)
        # A rare target token often starts a span outside the common range.
        # Keep full-vocabulary drafting for several rounds after seeing one.
        from .qwen4_metal import COMMON, TAIL
        if COMMON <= bonus < TAIL:
            self.full_rounds = 4
        shortlist = not self.full_rounds
        if self.full_rounds:
            self.full_rounds -= 1
        guesses = []
        for i in range(width):
            if i:
                x = self.advance(guesses[-1], x)
                self.pending += 1
            guesses.append(predict_token(self.lm.lm_head, self.head.hyper_connection_mixer(x), shortlist))
        return mx.concatenate(guesses, axis=1)

    def reconcile(self, emitted, hidden):
        import mlx.core as mx

        # Retain only predictions that survived verification. Replay the rest
        # (including any copied run) in one pass using target hidden states.
        keep = min(self.pending, len(emitted) - 1)
        trim = self.pending - keep
        if trim:
            for entry in self.cache:
                entry.trim(trim)
            self.position -= trim
        self.pending = 0
        tail = mx.array([emitted[keep:]], dtype=mx.int32)
        self.seed = self.advance(tail, hidden[:, keep:len(emitted)])
        mx.async_eval(self.seed)


def prompt_index(prompt, match, width):
    """Bound lookups to recent text and exclude chat delimiters from guesses."""
    # For repeated boilerplate retain the most recent complete continuation.
    result = {}
    start = max(0, len(prompt) - 16384)
    stop = len(prompt) - width + 1
    for end in range(start + match, stop):
        if max(prompt[end:end + width]) < 248044:
            result[tuple(prompt[end - match:end])] = end
    return result


class Prediction:
    """Align a file hint to target output, resynchronizing after edited spans."""

    def __init__(self, tokens, bonus, stats):
        self.tokens = tokens
        self.stats = stats
        self.recent = [bonus]
        self.cursor = int(tokens[0] == bonus)
        self.aligned = bool(self.cursor)
        self.ends = {tuple(tokens[i - 6:i]): i for i in range(6, len(tokens))}
        self.accepted = self.rejected = 0

    def propose(self, remaining):
        if not self.aligned or remaining <= 1:
            return []
        return self.tokens[self.cursor:self.cursor + min(7, remaining - 1)]

    def advance(self, emitted, proposed):
        if proposed:
            accepted = min(len(proposed), len(emitted) - 1)
            self.accepted += accepted
            self.rejected += len(proposed) - accepted
            if self.stats is not None:
                self.stats.update(prediction_accepted=self.accepted, prediction_rejected=self.rejected)
        for token in emitted:
            self.recent = (self.recent + [token])[-6:]
            if self.aligned and self.cursor < len(self.tokens) and self.tokens[self.cursor] == token:
                self.cursor += 1
            else:
                end = self.ends.get(tuple(self.recent))
                self.aligned = end is not None
                if self.aligned:
                    self.cursor = end


def rounds(target, cache, hidden, bonus, offset, remaining, depth, stats, *, prompt=(), hint=None):
    import mlx.core as mx

    from .qwen4_moe import COPY, MATCH, _Continuations
    from .qwen4_verify import BlockVerifier, target_tokens

    verifier = BlockVerifier()
    draft = Draft(target, offset)
    index = _Continuations()
    short = _Continuations(match=8)
    index.append([bonus])
    short.append([bonus])
    sources = prompt_index(prompt, MATCH, COPY)
    cycles = copies = hits = prompt_copies = prompt_hits = 0
    cooldown = 0
    confident = False
    while remaining:
        # Stay within the eight-row fast path. Relax the match only after
        # an entire copied run has been confirmed by the target.
        lookup = short if confident else index
        predicted = hint.propose(remaining) if hint else []
        proposal = predicted or (lookup.propose(COPY) if remaining > COPY else [])
        from_prompt = False
        if cooldown:
            cooldown -= 1
        elif not proposal and remaining > COPY and len(index.history) >= MATCH:
            end = sources.get(tuple(index.history[-MATCH:]))
            if end is not None:
                proposal = prompt[end:end + COPY]
                from_prompt = True
        if proposal:
            if not cycles:
                # The very first proposal may be a file hint. Seed the MTP KV
                # with the initial target anchor before replaying its tail.
                draft.advance(mx.array([[bonus]], dtype=mx.int32), hidden)
            guesses = mx.array([proposal], dtype=mx.int32)
        else:
            guesses = draft.predict(bonus, hidden, min(depth, remaining))
        inputs = mx.concatenate([mx.array([[bonus]], dtype=mx.int32), guesses], axis=1)
        states, transaction = verifier.verify(target.language, inputs, cache)
        try:
            winners = target_tokens(target.language, states)
            mx.eval(winners, guesses)
            emitted = verified_prefix(guesses.tolist()[0], winners.tolist()[0], remaining)
            transaction.commit([len(emitted)])
        except BaseException:
            transaction.abort()
            raise
        if len(emitted) < remaining:
            draft.reconcile(emitted, states)
        if hint:
            hint.advance(emitted, predicted)
        if proposal:
            copies += 1
            accepted = len(emitted) - 1
            hits += accepted
            confident = accepted == len(proposal)
            if from_prompt:
                prompt_copies += 1
                prompt_hits += accepted
            if accepted < depth:
                cooldown = index.cooldown = 2
        cycles += 1
        if stats is not None:
            stats.update(cycles=cycles, copy_cycles=copies, copy_accepted=hits,
                         prompt_copies=prompt_copies, prompt_accepted=prompt_hits)
        short.append(emitted)
        index.append(emitted)
        bonus = emitted[-1]
        remaining -= len(emitted)
        yield from emitted
