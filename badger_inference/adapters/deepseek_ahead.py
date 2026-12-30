"""Bounded expert lookahead. Route history never replaces the real router."""

import os
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

from .deepseek_slots import Lease, StagingSlots


class NextLayer:
    """Use a repeated verification route to predict one missing row, off-bank."""

    def __init__(self, banks):
        self.next_bank = {id(a): b for a, b in zip(banks, banks[1:])}
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="deepseek-read")
        self.transitions = OrderedDict()
        self.previous = self.pending = self.data = None
        self.scheduled = self.used = 0
        for bank in banks:
            bank._badger_ahead = self

    def finish(self):
        """Errors and cancelled requests must leave no pending reads."""
        self.previous = None
        if self.pending is not None:
            _, _, work = self.pending
            self.pending = None
            if not work.cancel():
                work.exception()

    def observe(self, bank, flat, needed, reader):
        """Called serially, after IDs are materialized and before the bank mutates."""
        from .deepseek_overlap import spans
        from ..muse_io import read_rows
        import numpy as np

        if self.previous is not None:
            target, signature = self.previous
            self.previous = None
            if target is bank:
                self.transitions[signature] = tuple(needed)
                self.transitions.move_to_end(signature)
                if len(self.transitions) > 8192:
                    self.transitions.popitem(last=False)
        ready = None
        if self.pending is not None:
            target, row, work = self.pending
            self.pending = None
            try:
                if target is bank and row in needed and row not in bank.slot_of:
                    work.result()
                    ready = row, self.data
                elif not work.cancel():
                    work.exception()
            except OSError:
                # Never install a partial read. Demand I/O retries all six slabs.
                pass
        target = self.next_bank.get(id(bank))
        if target is None:
            return ready
        # Exact six-way signature from the anchor, plus verification width.
        signature = (id(bank), len(flat), *flat[:6])
        self.previous = target, signature
        candidates = self.transitions.get(signature, ())
        if ready is not None or not candidates or target._ahead:
            return ready
        row = next((i for i in candidates if i not in target.slot_of), None)
        if row is None or not target._views_current():
            return
        parts = spans(target)
        if parts is None:
            return
        specs, views = parts
        if self.data is None or any(
                a.shape != v[:1].shape or a.dtype != v.dtype
                for a, v in zip(self.data, views, strict=True)):
            self.data = [np.empty_like(v[:1]) for v in views]
        future = self.pool.submit(read_rows, reader, specs, self.data, [(row, 0)])
        self.pending = target, row, future
        self.scheduled += 1


class SuffixRoutes:
    """Bounded, process-local paths indexed by a rolling token suffix."""

    def __init__(self, banks, limit=4096):
        self.layers = {id(b): i for i, b in enumerate(banks)}
        self.paths = OrderedDict()
        self.limit = limit
        self.active = []
        self.sent = self.hits = 0
        self.threshold = 5

    def begin(self, context, root, draft):
        # Discard token values. A hash collision can only cause a wasted read.
        tokens = (*context[-7:], root, *draft)
        self.active = []
        for end in range(len(tokens)-len(draft), len(tokens)+1):
            key = hash(tokens[max(0, end-8):end])
            old = self.paths.get(key)
            path = [None] * len(self.layers)
            self.paths[key] = path
            self.paths.move_to_end(key)
            if len(self.paths) > self.limit:
                self.paths.popitem(last=False)
            self.active.append((old, path))

    def observe(self, bank, flat):
        self.matches = []
        if len(flat) != 6 * len(self.active):
            return
        layer = self.layers[id(bank)]
        for i, (old, path) in enumerate(self.active):
            rows = tuple(flat[6*i:6*i+6])
            path[layer] = rows
            if old and old[layer]:
                common = sum(v in old[layer] for v in rows)
                if common >= self.threshold:
                    self.matches.append((common, old))

    def predict(self, target):
        layer = self.layers[id(target)]
        # Prefer a six-way match. Read at most two rows from partial paths.
        rows = []
        for _, old in sorted(self.matches, key=lambda x: -x[0]):
            for row in old[layer] or ():
                if row not in target.slot_of and row not in rows:
                    rows.append(row)
                    if len(rows) == 2:
                        return rows
        return rows

    def feedback(self, total, useful):
        self.sent += total
        self.hits += useful
        if self.sent >= 128:
            if self.hits * 10 < 8 * self.sent:
                self.threshold = 6
            elif self.hits * 10 >= 9 * self.sent:
                self.threshold = 5
            self.sent = self.hits = 0


class DraftRoutes(NextLayer):
    """Predict a layer from earlier DSpark blocks or a next-layer gate.

    Only route IDs are learned. The target always computes and checks its own
    route. Predictions use private CPU buffers or fenced, unmapped MLX slots.
    Never read from an in-flight buffer or write to a live mapping.
    """
    def __init__(self, banks):
        super().__init__(banks)
        depth = os.getenv("BADGER_DEEPSEEK_PREFETCH_LAYERS", "1")
        if depth not in ("1", "2", "3", "4"):
            raise ValueError("BADGER_DEEPSEEK_PREFETCH_LAYERS must be 1..4")
        self.depth = int(depth)
        self.suffix = SuffixRoutes(banks) if os.getenv("BADGER_DEEPSEEK_SUFFIX") == "1" else None
        self.router = None
        self.direct = StagingSlots() if os.getenv("BADGER_DEEPSEEK_ZERO_COPY") == "1" else None
        self.partial = set()
        self.partial_sent = self.partial_hits = self.rejected = 0
        self.future_banks = {id(b): tuple(banks[i+1:i+1+self.depth])
                             for i,b in enumerate(banks)}
        self.pipeline = {}
        self.scratch = [None] * (self.depth + 1)
        self.returned = None
        self.wait_seconds = 0.0
        self.late = self.failed = 0
        self.block = None
        self.history = OrderedDict()
        self.following = OrderedDict()
        self.protected = 0
        self.policy = os.getenv("BADGER_DEEPSEEK_DRAFT_ROWS", "6")
        if self.policy not in ("auto", "0", "1", "2", "3", "4", "5", "6"):
            raise ValueError("BADGER_DEEPSEEK_DRAFT_ROWS must be auto or 0..6")
        self.width = 2 if self.policy == "auto" else int(self.policy)
        self.window_start = (0, 0)
        self.backoff = os.getenv("BADGER_DEEPSEEK_BACKOFF") == "1"
        self.skip = 0

    def row_limit(self):
        # Exclude rows still in flight from the accuracy window.
        if self.policy == "auto":
            sent, hits = self.window_start
            resolved = self.scheduled - sum(len(job[0]) for job in self.pipeline.values())
            total = resolved - sent
            if total >= 128:
                useful = self.used - hits
                if useful * 10 >= total * 9:
                    self.width = min(6, self.width + 1)
                elif useful * 4 < total * 3:
                    self.width = max(1, self.width - 1)
                if self.backoff and useful * 2 < total:
                    # Pause speculation on unfamiliar routes, then sample again.
                    self.skip = 512
                self.window_start = resolved, self.used
            if self.skip:
                self.skip -= 1
                return 0
        return self.width

    def begin(self, context, root, draft):
        if self.router:
            self.router.clear()
        if self.pipeline:
            self.drain()
        key = hash((tuple(context[-16:]), root, tuple(draft)))
        if self.block is not None:
            self.following[self.block] = key
            self.following.move_to_end(self.block)
            if len(self.following) > 1024:
                self.following.popitem(last=False)
        self.block = key
        if self.suffix:
            self.suffix.begin(context, root, draft)

    def protect(self, bank, protected):
        # On repeated paths, retain rows the following draft block used.
        # Leave at least one viable destination per outstanding demand.
        key = self.following.get(self.block)
        if key is None:
            return
        available = len(bank.slot_of) + len(bank.free) - len(protected)
        if available <= 0:
            return
        for row in self.history.get((id(bank), key), ()):
            if row in bank.slot_of and row not in protected:
                protected.add(row)
                available -= 1
                self.protected += 1
                if not available:
                    break

    def drain(self):
        # No worker may still own a buffer we are about to recycle.
        for _, _, work in self.pipeline.values():
            work.cancel()
        for _, buf, work in self.pipeline.values():
            if not work.cancelled():
                work.exception()
            if isinstance(buf, Lease):
                buf.release()
            else:
                self.scratch.append(buf)
        self.pipeline.clear()
        self.partial.clear()

    def finish(self):
        super().finish()
        self.drain()
        if self.direct:
            self.direct.clear()
        if self.router:
            self.router.clear()
        self.block = None

    def observe(self, bank, flat, needed, reader):
        from .deepseek_overlap import spans
        from ..muse_io import read_rows
        import numpy as np

        # fill() has consumed the previous result by the next observe().
        # Keep this call's returned views separate from all scheduled writes.
        if self.returned is not None:
            self.scratch.append(self.returned)
            self.returned = None
        ready = {}
        job = self.pipeline.pop(id(bank), None)
        if job:
            rows, buf, work = job
            try:
                if any(i in needed and i not in bank.slot_of for i in rows):
                    if not work.done():
                        self.late += 1
                        start = time.perf_counter()
                        try:
                            work.result()
                        finally:
                            self.wait_seconds += time.perf_counter() - start
                    else:
                        work.result()
                    if isinstance(buf, Lease):
                        if bank._views_current():
                            ready = {rows[0]: buf}
                    else:
                        ready = {row: [a[j:j+1] for a in buf]
                                 for j, row in enumerate(rows)
                                 if row in needed and row not in bank.slot_of}
                elif not work.cancel():
                    work.exception()
            except OSError:
                self.failed += 1
            finally:
                if isinstance(buf, Lease):
                    # No CPU writer may outlive the reservation, even on cancellation.
                    if not work.done():
                        work.exception()
                    buf.release()
                else:
                    self.returned = buf
        if self.router:
            self.router.observe(bank, needed, ready)
        if self.block is None:
            return ready
        if self.suffix:
            if id(bank) in self.partial:
                self.partial.remove(id(bank))
                self.partial_hits += len(ready)
                self.suffix.feedback(len(rows), len(ready))
            self.suffix.observe(bank, flat)
        key = (id(bank), self.block)
        previous = self.history.get(key) if self.suffix else None
        self.history[key] = tuple(needed)
        self.history.move_to_end(key)
        if len(self.history) > 32768:
            self.history.popitem(last=False)
        # The same draft can route differently in another file. Suppress
        # stale paths when fewer than four of five prior experts still agree.
        if previous and 5 * len(set(previous).intersection(needed)) < 4 * len(previous):
            self.rejected += 1
            return ready
        for target in self.future_banks.get(id(bank), ()):
            ident = id(target)
            if ident in self.pipeline or not self.scratch:
                continue
            prediction = self.history.get((ident, self.block))
            partial = False
            if not prediction and self.suffix and not target._ahead:
                prediction = self.suffix.predict(target)
                partial = True
            forecast = False
            if not prediction and self.router:
                prediction = self.router.offer(ident)
                forecast = True
                partial = False
            if not prediction or target._ahead:
                continue
            rows = [i for i in prediction if i not in target.slot_of][:self.row_limit()]
            if not rows or not target._views_current():
                continue
            parts = spans(target)
            if parts is None:
                continue
            specs, views = parts
            buf = self.direct.lease(target, views) if self.direct and len(rows) == 1 else None
            if buf is not None:
                try:
                    work = self.pool.submit(read_rows, reader, specs, views, [(rows[0], buf.slot)])
                except BaseException:
                    buf.release()
                    raise
                self.direct.submitted += 1
            else:
                buf = self.scratch[-1]
                if buf is None or len(buf) != len(views) or any(
                        a.shape != v[:6].shape or a.dtype != v.dtype
                        for a,v in zip(buf, views)):
                    buf = [np.empty_like(v[:6]) for v in views]
                jobs = [(row, i) for i, row in enumerate(rows)]
                work = self.pool.submit(read_rows, reader, specs, buf, jobs)
                self.scratch.pop()
            self.pipeline[ident] = rows, buf, work
            if forecast:
                self.router.sent[ident] = rows[0]
                self.router.reads += 1
            if partial:
                self.partial.add(ident)
                self.partial_sent += len(rows)
            self.scheduled += len(rows)
        return ready
