"""Bounded copies of exact, whole V4.1 states for a single-flight server."""

from collections import OrderedDict


class Boundaries:
    """Keep recent system anchors and prompt ends. Never trim a CED cache."""

    def __init__(self, limit=512 * 2**20, *, early=0):
        self.early = early
        self.limit = limit
        self.size = 0
        self.entries = OrderedDict()
        self.priming = {}

    def _drop(self, key):
        self.size -= self.entries.pop(key)[1]
        self.priming.pop(key, None)

    def _victim(self, keys):
        # Prefer to keep the shared checkpoint over changing system tails.
        for key in keys:
            if not self.entries[key][2] or len(key) != self.early:
                return key
        return next(iter(keys))

    def add(self, tokens, snapshot, *, system=False):
        if snapshot is None:
            return
        size = sum(v.nbytes for layer in snapshot for v in layer.state[0] if v is not None)
        if size > self.limit:
            return
        key = tuple(tokens)
        if key in self.entries:
            self._drop(key)
        # Long tool loops shouldn't evict every system anchor, nor should
        # workspace switches leave no space for prompt ends.
        group = [k for k, (_, _, anchor) in self.entries.items() if anchor == system]
        if len(group) >= (2 if system else 3):
            self._drop(self._victim(group))
        while self.size + size > self.limit:
            self._drop(self._victim(self.entries))
        self.entries[key] = snapshot, size, system
        self.size += size

    def prime(self, ids, scores, taps):
        """Keep only target prompt logits and DSpark features, never output."""
        key = tuple(ids)
        entry = self.entries.get(key)
        if not entry or key in self.priming:
            return
        extra = scores.nbytes + taps.nbytes
        if self.size + extra > self.limit:
            return
        self.priming[key] = scores, taps
        self.size += extra
        self.entries[key] = entry[0], entry[1] + extra, entry[2]

    def exact(self, ids):
        key = tuple(ids)
        if key in self.priming:
            self.entries.move_to_end(key)
            return self.entries[key][0], self.priming[key]
        return None

    def match(self, tokens, live):
        # Require at least one unevaluated token to obtain next-token logits.
        ids = tuple(tokens)
        for key in sorted(self.entries, key=len, reverse=True):
            if live < len(key) < len(ids) and ids[:len(key)] == key:
                self.entries.move_to_end(key)
                snapshot, _, system = self.entries[key]
                return key, snapshot, system
        return None


def reopen(saved, make_cache):
    """Open views of an already copied single-row snapshot, never live state.

    Every restore owns separate layer objects and array handles. A fresh
    growth registry makes the first append allocate its own backing storage.
    Save still materializes the seven fields so a snapshot cannot retain
    the live tower's spare buffers or slices into large prefill allocations.
    """
    restored = make_cache()
    for source, target in zip(saved, restored, strict=True):
        if (source.has_pending() or getattr(source, "_ds41_buffers", None)
                or getattr(target, "_ds41_buffers", None)):
            return None
        arrays, pad, lengths = source.state
        if pad is not None or lengths is not None or len(arrays) != 7:
            return None
        views = []
        for value in arrays:
            if value is None:
                views.append(None)
                continue
            if not value.ndim or value.shape[0] != 1:
                return None
            view = value[:1]
            if view is value:
                return None
            views.append(view)
        target.state = views, None, None
    return restored
