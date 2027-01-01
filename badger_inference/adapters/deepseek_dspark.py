"""Per-request DSpark draft state. Only verified target rows enter its ring."""


import math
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


class VerificationSchedule:
    """Choose a linear DSpark prefix by expected verified tokens per second."""

    def __init__(self):
        self.visits = [0] * (MAX_DEPTH + 1)
        self.means = [0.0] * (MAX_DEPTH + 1)
        self.unit = None
        self.labels = {}
        self.pending = []

    @staticmethod
    def relative(width):
        # On the M5 Max with SSD experts, five rows took about 2.8x
        # the time of one row. Learn the cost of each shape independently.
        return 1 + 0.45 * width

    def cost(self, width):
        prior = self.relative(width) * (self.unit or 1.0)
        weight = min(24, max(0, self.visits[width] - 1))
        return (6 * prior + weight * self.means[width]) / (6 + weight)

    def select(self, tokens, probabilities, room, stops):
        # The target also predicts the token after the last matching row.
        candidates = clip(tokens, probabilities, max(0, room - 1), stops, threshold=0)
        self.pending = []
        reach = expected = 1.0
        best, width = 1 / self.cost(0), 0
        for i, token in enumerate(candidates):
            p = probabilities[i]
            key = (i, min(9, int(10 * p)))
            self.pending.append((token, key))
            hits, seen = self.labels.get(key, (0, 0))
            reach *= (12 * p + hits) / (12 + seen)
            expected += reach
            rate = expected / self.cost(i + 1)
            if rate > best:
                best, width = rate, i + 1
        return candidates[:width]

    def observe(self, width, accepted, next_token, seconds):
        # Only reached positions are labelled. The bonus prediction tells
        # us whether the first omitted token would have been correct too.
        for i, (token, key) in enumerate(self.pending[:accepted + 1]):
            hits, seen = self.labels.get(key, (0, 0))
            self.labels[key] = hits + int(i < accepted or token == next_token), seen + 1
        self.pending = []
        if not math.isfinite(seconds) or seconds <= 0:
            return
        self.visits[width] += 1
        if self.visits[width] == 1:  # Metal may compile a new specialization.
            return
        scale = self.relative(width)
        if self.unit is None:
            self.unit = seconds / scale
        prior = self.unit * scale
        sample = min(1.6 * prior, max(0.5 * prior, seconds))
        self.unit += (sample / scale - self.unit) / 12
        n = min(16, self.visits[width] - 1)
        self.means[width] += (sample - self.means[width]) / n


class Draft:
    def __init__(self, mx, model, hidden, offset, depth, *, measured=False):
        if not 1 <= depth <= min(MAX_DEPTH, model._config.dspark_block_size):
            raise ValueError("Unsupported DSpark depth")
        self.mx = mx
        self.model = model
        self.depth = depth
        self.schedule = VerificationSchedule() if measured else None
        self.adaptive = os.getenv("BADGER_DEEPSEEK_ADAPTIVE") == "1"
        self.reach = MIN_REACH
        self.attempts = self.matches = 0
        self.cache = model.make_mtp_cache()
        self.offset = offset
        self.pending = hidden
        self.context = None
        self.blocks = self.proposed = self.accepted = 0

    def append(self):
        """Consume the target features since the previous verification."""
        h = self.pending
        n = h.shape[1]
        if not 0 < n <= self.offset:
            raise ValueError("Invalid DSpark context length")
        # Prompt lookup can skip drafting for several rounds. Only the most
        # recent attention window is needed when the draft next runs.
        context = h if self.context is None else self.mx.concatenate([self.context, h], axis=1)
        window = self.model._config.sliding_window
        self.context = context[:, -window:]
        start = self.offset - self.context.shape[1]
        if any(c.offset != start for c in self.cache):
            if self.context.shape[1] != window:
                raise RuntimeError("Non-contiguous DSpark context")
            self.cache = self.model.make_mtp_cache()
            for c in self.cache:
                c.offset = start
        self.pending = None

    def propose(self, root, room, stops):
        mx = self.mx
        self.blocks += 1
        probabilities = []

        def greedy(logits):
            probabilities.append(mx.max(mx.softmax(logits, axis=-1)))
            return mx.argmax(logits, axis=-1)

        ids = self.model.drafter.draft_block(
            root, self.context, self.cache, self.depth + 1, sampler=greedy,
        ).flatten()
        self.context = None
        if any(c.offset != self.offset for c in self.cache):
            raise RuntimeError("DSpark context offset mismatch")
        probs = mx.stack(probabilities)
        mx.eval(ids, probs)
        if self.schedule is not None:
            return self.schedule.select(ids.tolist(), probs.tolist(), room, stops)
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
