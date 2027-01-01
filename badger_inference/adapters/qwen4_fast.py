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


def predict_token(head, x):
    import mlx.core as mx

    if (mx.metal.is_available() and head.weight.shape == (248320, 384)
            and head.bits == 6 and head.group_size == 64 and head.mode == "affine"
            and x.shape == (1, 1, 2048)):
        from .qwen4_metal import scores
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
        guesses = []
        for i in range(width):
            if i:
                x = self.advance(guesses[-1], x)
                self.pending += 1
            guesses.append(predict_token(self.lm.lm_head, self.head.hyper_connection_mixer(x)))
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


def rounds(target, cache, hidden, bonus, offset, remaining, depth, stats):
    import mlx.core as mx

    from .qwen4_moe import COPY, _Continuations

    from .qwen4_verify import BlockVerifier

    verifier = BlockVerifier()
    draft = Draft(target, offset)
    index = _Continuations()
    short = _Continuations(match=8)
    index.append([bonus])
    short.append([bonus])
    cycles = copies = hits = 0
    confident = False
    while remaining:
        # Stay within the eight-row fast path. Relax the match only after
        # an entire copied run has been confirmed by the target.
        lookup = short if confident else index
        proposal = lookup.propose(COPY) if remaining > COPY else []
        if proposal:
            guesses = mx.array([proposal], dtype=mx.int32)
        else:
            guesses = draft.predict(bonus, hidden, min(depth, remaining))
        inputs = mx.concatenate([mx.array([[bonus]], dtype=mx.int32), guesses], axis=1)
        states, transaction = verifier.verify(target.language, inputs, cache)
        try:
            winners = target.language.speculative_argmax_from_hidden(states)
            if winners is None:
                logits = target.language.speculative_logits_from_hidden(states)
                winners = mx.argmax(logits, axis=-1)
            mx.eval(winners, guesses)
            emitted = verified_prefix(guesses.tolist()[0], winners.tolist()[0], remaining)
            transaction.commit([len(emitted)])
        except BaseException:
            transaction.abort()
            raise
        if len(emitted) < remaining:
            draft.reconcile(emitted, states)
        if proposal:
            copies += 1
            accepted = len(emitted) - 1
            hits += accepted
            confident = accepted == len(proposal)
            if accepted < depth:
                index.cooldown = 2
        cycles += 1
        if stats is not None:
            stats.update(cycles=cycles, copy_cycles=copies, copy_accepted=hits)
        short.append(emitted)
        index.append(emitted)
        bonus = emitted[-1]
        remaining -= len(emitted)
        yield from emitted
