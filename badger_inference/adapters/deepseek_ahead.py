"""Opt-in one-layer lookahead. Route history never replaces the real router."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor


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
