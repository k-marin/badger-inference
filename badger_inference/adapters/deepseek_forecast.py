"""Next-layer gate forecasts for DSpark verification. No weights or KV are changed."""


class NextRouter:
    def __init__(self, layers, mode):
        if mode not in ("shadow", "auto"):
            raise ValueError("Expected shadow or auto next-layer routing")
        self.auto = mode == "auto"
        self.targets = {id(a.ffn.experts.slots): b.ffn for a, b in zip(layers, layers[1:])}
        self.stats = {}
        self.reset()
        self.clear()

    def clear(self):
        self.pending = {}
        self.sent = {}

    def reset(self):
        self.attempts = self.candidates = self.matches = 0
        self.reads = self.useful = self.skipped = 0

    def report(self):
        result = (f"Next router | gates {self.attempts} | skipped {self.skipped} "
                  f"| cold candidates {self.candidates} | matched {self.matches} "
                  f"| reads {self.reads} | ready {self.useful}")
        self.reset()
        return result

    def predict(self, mx, dm, source, x, config, actual):
        target = self.targets.get(id(source))
        if target is None:
            return
        bank = target.experts.slots
        key = id(bank)
        # Skip weak layers for a bounded number of blocks. Never feed the
        # prediction to the projection, router scorer, or eviction policy.
        state = self.stats.setdefault(key, [0, 0, 0])
        if self.auto and state[2]:
            state[2] -= 1
            self.skipped += 1
            return
        predicted, _ = dm.route(target, x, config)
        # The upstream slot manager needs actual IDs on CPU anyway. Materialize
        # the two small index arrays in the same evaluation.
        mx.eval(actual, predicted)
        self.attempts += 1
        ranks = {}
        for token in predicted.tolist():
            for rank, row in enumerate(token):
                if row not in bank.slot_of:
                    ranks[row] = ranks.get(row, 0) + len(token) - rank
        if ranks:
            self.pending[key] = max(ranks, key=ranks.get)

    def offer(self, key):
        if self.auto and key in self.pending:
            seen, hits, _ = self.stats[key]
            if seen >= 12 and hits * 5 >= seen * 4:
                return [self.pending[key]]
        return []

    def observe(self, bank, needed, ready):
        key = id(bank)
        if key in self.sent:
            self.useful += self.sent.pop(key) in ready
        row = self.pending.pop(key, None)
        if row is None:
            return
        hit = int(row in needed and row not in bank.slot_of)
        self.candidates += 1
        self.matches += hit
        state = self.stats[key]
        state[0] += 1
        state[1] += hit
        if state[0] >= 12 and state[1] * 5 < state[0] * 3:
            state[:] = [0, 0, 64]
        elif state[0] >= 32:
            state[0] //= 2
            state[1] //= 2
