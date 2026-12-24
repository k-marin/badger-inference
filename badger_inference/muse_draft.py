"""A request-local variable-order n-gram draft model with target verification."""


class Draft:
    def __init__(self, prompt, depth, stops):
        self.history = []
        self.index = {}
        self.depth = depth
        self.stops = stops
        self.proposed = self.accepted = self.rounds = 0
        self.skip = 0
        for token in prompt:
            self.append(token)

    def append(self, token):
        self.history.append(token)
        if len(self.history) >= 3:
            self.index.setdefault(tuple(self.history[-3:]), []).append(len(self.history))

    def propose(self, remaining):
        # Require at least three matching IDs. Prefer the longest recent match.
        if self.skip:
            self.skip -= 1
            return []
        h = self.history
        best, end = 2, 0
        for j in reversed(self.index.get(tuple(h[-3:]), [])[-33:-1]):
            width = 3
            while width < min(32, j) and h[j-width-1] == h[-width-1]:
                width += 1
            if width > best:
                best, end = width, j
        if not end:
            return []
        result = []
        for token in h[end:end+min(self.depth, remaining)]:
            if token in self.stops:
                break
            result.append(token)
        return result

    def accept(self, candidates, winners):
        if len(winners) != len(candidates) + 1:
            raise ValueError("Missing target logits")
        count = 0
        for token, winner in zip(candidates, winners):
            if token != winner:
                break
            count += 1
        self.rounds += 1
        self.proposed += len(candidates)
        self.accepted += count
        if not count:
            self.skip = 3
        return count


def rollback(kv, before, width, keep):
    if not 1 <= keep <= width:
        raise ValueError("Invalid verified prefix")
    for cache in kv:
        if cache.offset != before + width:
            raise ValueError("Unexpected Muse cache offset")
        if width > keep and cache.trim(width - keep) != width - keep:
            raise ValueError("Incomplete Muse rollback")
        if cache.offset != before + keep:
            raise ValueError("Invalid Muse cache offset")


def tokens(model, prefix, scores, stops, limit, depth, report):
    import mlx.core as mx

    draft = Draft(prefix.ids, depth, stops)
    current = mx.argmax(scores).item()
    try:
        while limit:
            yield current
            limit -= 1
            if current in stops or not limit:
                return
            draft.append(current)
            guesses = draft.propose(limit - 1)
            if not guesses:
                current = mx.argmax(prefix.feed([current])).item()
                continue
            block = [current, *guesses]
            try:
                logits = model(mx.array([block]), cache=prefix.kv, verify=True)
                winners = mx.argmax(logits[0], axis=-1).tolist()
                kept = draft.accept(guesses, winners)
                rollback(prefix.kv, len(prefix.ids), len(block), kept + 1)
                prefix.ids.extend(block[:kept + 1])
            except BaseException:
                try:
                    mx.synchronize()
                finally:
                    prefix.reset()
                raise
            for token in guesses[:kept]:
                draft.append(token)
                yield token
                limit -= 1
            current = winners[kept]
    finally:
        if report:
            report(f"Muse draft | rounds {draft.rounds} | accepted "
                   f"{draft.accepted}/{draft.proposed}")
