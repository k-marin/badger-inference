"""Request-local Muse proposals with target verification and branch rollback."""

import os


class Draft:
    def __init__(self, prompt, depth, stops):
        self.history = []
        self.index = {}
        self.depth = depth
        self.stops = stops
        self.proposed = self.accepted = self.rounds = 0
        self.skip = 0
        self.width = depth
        self.adaptive = os.getenv("BADGER_MUSE_ADAPT_DRAFT", "1") == "1"
        self.branching = os.getenv("BADGER_MUSE_TREE") == "1"
        self.forks = self.alt_hits = 0
        for token in prompt:
            self.append(token)

    def append(self, token):
        self.history.append(token)
        if len(self.history) >= 3:
            self.index.setdefault(tuple(self.history[-3:]), []).append(len(self.history))

    def propose(self, remaining):
        return self.paths(remaining)[0]

    def paths(self, remaining):
        """Bound total verification rows, even when two continuations share a prefix."""
        # Require at least three matching IDs. Prefer the longest recent match.
        if self.skip:
            self.skip -= 1
            return [], []
        h = self.history
        if len(h) < 3 or remaining <= 0:
            return [], []
        width = min(self.width, remaining)
        matches = []
        for j in reversed(self.index.get(tuple(h[-3:]), [])[-33:-1]):
            n = 3
            while n < min(32, j) and h[j-n-1] == h[-n-1]:
                n += 1
            matches.append((n, j))
        if not matches:
            return [], []
        matches.sort(reverse=True)

        def follow(j):
            out = []
            for token in h[j:j+width]:
                if token in self.stops:
                    break
                out.append(token)
            return out

        best, end = matches[0]
        primary = follow(end)
        if self.adaptive and best == 3 and len(matches) == 1:
            primary = primary[:2]
        if self.branching and primary and width >= 2:
            for score, j in matches[1:]:
                if score < best - 1:
                    break
                other = follow(j)
                if other and other[0] != primary[0]:
                    # Two children of the confirmed anchor. Give the best path
                    # at least half the rows. No extra target evaluations.
                    n = min(len(other), width // 2)
                    self.forks += 1
                    return primary[:width-n], other[:n]
        return primary, []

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
        if self.adaptive:
            if count == len(candidates):
                self.width = min(self.depth, self.width + 1)
            elif count < len(candidates) / 2:
                self.width = min(self.depth, max(2, count + 1))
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


def commit(kv, before, width, start, accepted):
    """Move only the verified sibling suffix behind the common anchor."""
    if start > 1 and accepted:
        if start + accepted > width:
            raise ValueError("Branch exceeds verification block")
        for cache in kv:
            for tensor in (cache.keys, cache.values):
                src = before + start
                tensor[..., before+1:before+1+accepted, :] = tensor[..., src:src+accepted, :]
    rollback(kv, before, width, accepted + 1)


def frame_proposals(schema, encode):
    """Only suggest structural tokens, never infer an argument value or a path."""
    import html

    fields = schema.get("required", [])
    if not fields or len(fields) > 32 or not all(isinstance(k, str) and len(k) <= 128 for k in fields):
        return []
    headers = [f'<atem:parameter name="{html.escape(k)}">' for k in fields]
    close = "</atem:parameter>\n"
    return [encode(headers[0]), *[encode(close + h) for h in headers[1:]],
            encode(close + "</atem:invoke>")]


def frame_tail(frames, generated, budget, stops):
    if not generated or not frames:
        return []
    # The first parameter immediately follows the recipient. Later fields
    # need a closing tag in the generated suffix, in schema order.
    first = frames[0]
    if len(generated) < len(first) and first[:len(generated)] == generated:
        proposal = first[len(generated):]
    else:
        proposal = []
        for frame in frames[1:]:
            for width in range(min(len(generated), len(frame) - 1), 2, -1):
                if generated[-width:] == frame[:width]:
                    proposal = frame[width:]
                    break
            if proposal:
                break
    out = []
    for token in proposal[:budget]:
        if token in stops:
            break
        out.append(token)
    return out


def tokens(model, prefix, scores, stops, limit, depth, report, *, neural=None, frames=None):
    import mlx.core as mx

    draft = Draft(prefix.ids, depth, stops)
    initial = len(prefix.ids)
    tail_size = max(map(len, frames), default=0) if frames else 0
    assistant = None
    if neural:
        from .muse_neural import Assistant
        assistant = Assistant(*neural)
    current = mx.argmax(scores).item()
    try:
        while limit:
            yield current
            limit -= 1
            if current in stops or not limit:
                return
            draft.append(current)
            suffix = draft.history[max(initial, len(draft.history) - tail_size):] if frames else ()
            guesses = frame_tail(frames, suffix, min(depth, limit - 1), stops)
            if guesses:
                alt = []
            else:
                guesses, alt = draft.paths(limit - 1)
            use_neural = assistant is not None and not guesses
            if use_neural:
                guesses = assistant.propose(draft.history, min(depth, limit - 1), stops)
            if not guesses:
                current = mx.argmax(prefix.feed([current])).item()
                continue
            block = [current, *guesses, *alt]
            try:
                fork = len(guesses) + 1
                extra = {"fork": fork} if alt else {}
                logits = model(mx.array([block]), cache=prefix.kv, verify=True, **extra)
                winners = mx.argmax(logits[0], axis=-1).tolist()
                start = 1
                if alt and alt[0] == winners[0]:
                    draft.alt_hits += 1
                    start, guesses = fork, alt
                winners = [winners[0], *winners[start:start+len(guesses)]]
                kept = draft.accept(guesses, winners)
                if use_neural:
                    assistant.hits += kept
                    if not kept:
                        assistant.cooldown = 3
                        draft.skip = 0
                commit(prefix.kv, len(prefix.ids), len(block), start, kept)
                prefix.ids.extend([current, *guesses[:kept]])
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
        if report and assistant:
            report(f"Muse Glimmer accepted {assistant.hits}/{assistant.proposed}")
        if report:
            report(f"Muse draft | rounds {draft.rounds} | accepted "
                   f"{draft.accepted}/{draft.proposed} | alternate {draft.alt_hits}/{draft.forks}")
