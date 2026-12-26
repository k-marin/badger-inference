"""Per-request DSpark draft state. Only verified target rows enter its ring."""


import os


MAX_DEPTH = 5
MIN_REACH = 0.55


def clip(tokens, probabilities, room, stops, threshold=MIN_REACH):
    """Use cumulative draft probability to avoid verifying unlikely suffixes."""
    draft = []
    reach = 1.0
    for token, p in zip(tokens, probabilities, strict=True):
        if len(draft) >= room or token in stops or not 0 <= p <= 1:
            break
        reach *= p
        if reach < threshold:
            break
        draft.append(token)
    return draft


class Draft:
    def __init__(self, mx, model, hidden, offset, depth):
        if not 1 <= depth <= min(MAX_DEPTH, model._config.dspark_block_size):
            raise ValueError("Unsupported DSpark depth")
        self.mx = mx
        self.model = model
        self.depth = depth
        self.adaptive = os.getenv("BADGER_DEEPSEEK_ADAPTIVE") == "1"
        self.reach = MIN_REACH
        self.attempts = self.matches = 0
        self.cache = model.make_mtp_cache()
        self.offset = offset
        self.pending = hidden
        self.blocks = self.proposed = self.accepted = 0

    def append(self):
        """Consume the target features since the previous verification."""
        h = self.pending
        n = h.shape[1]
        if not 0 < n <= self.offset:
            raise ValueError("Invalid DSpark context length")
        self.model.dspark_append_context(h, self.cache, start_offset=self.offset - n)
        if any(c.offset != self.offset for c in self.cache):
            raise RuntimeError("DSpark context does not match the target offset")
        self.pending = None

    def propose(self, root, room, stops):
        from omlx.patches.deepseek_v41.dspark import proposal_forward

        mx = self.mx
        self.blocks += 1
        previous = mx.array([root])
        scores, _ = proposal_forward(self.model, previous[None, :], self.cache, self.depth)
        tokens, probabilities = [], []
        for pos in range(min(self.depth, room)):
            bias, _ = self.model.dspark_markov(previous)
            step = scores[:, pos] + bias
            previous = mx.argmax(step, axis=-1)
            tokens.append(previous)
            probabilities.append(mx.max(mx.softmax(step, axis=-1)))
        # Enqueue the whole Markov chain before reading any candidate on the host.
        ids = mx.concatenate(tokens)
        probs = mx.stack(probabilities)
        mx.eval(ids, probs)
        if self.adaptive and self.proposed - self.attempts >= 32:
            rate = (self.accepted-self.matches) / (self.proposed-self.attempts)
            self.reach = min(.8, max(.25, self.reach + (
                -.1 if rate >= .92 else .1 if rate < .8 else 0)))
            self.attempts, self.matches = self.proposed, self.accepted
        return clip(ids.tolist(), probs.tolist(), room, stops, self.reach)

    def commit(self, hidden, offset, count):
        if offset != self.offset + count or hidden.shape[1] < count:
            raise RuntimeError("DSpark committed feature count mismatch")
        self.pending = hidden[:, :count]
        self.offset = offset
