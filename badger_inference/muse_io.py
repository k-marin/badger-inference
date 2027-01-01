"""Optional parallel positional reads for checked, shared MLX row buffers."""
import ctypes as c
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np


class Range(c.Structure):
    _fields_ = [
        ("dst", c.c_void_p), ("off", c.c_int64), ("n", c.c_size_t),
        ("fd", c.c_int), ("error", c.c_int),
    ]


class CopySpan(c.Structure):
    _fields_ = [("dst", c.c_void_p), ("src", c.c_void_p), ("n", c.c_size_t)]


def copy_expert(copy, views, slot, buffers):
    """The caller owns disjoint live slots and independent scratch allocations."""
    if len(views) != 6 or len(buffers) != 6:
        raise ValueError("Expected six expert slabs")
    parts = (CopySpan * 6)()
    for i, (view, data) in enumerate(zip(views, buffers)):
        if (not 0 <= slot < len(view) or not view.flags.writeable
                or not view.flags.c_contiguous or not data.flags.c_contiguous
                or data.shape != (1, *view.shape[1:]) or data.dtype != view.dtype
                or data.dtype.hasobject or data.nbytes != view.strides[0]
                or np.shares_memory(view, data)):
            raise ValueError("Invalid staged expert buffer")
        parts[i] = CopySpan(view.ctypes.data + slot * data.nbytes, data.ctypes.data, data.nbytes)
    error = copy(parts, len(parts))
    if error:
        raise OSError(error, "Native expert transfer failed")


def load_reader():
    path = Path(__file__).resolve().parents[1] / "native/.build-muse/rows.dylib"
    if sys.platform != "darwin" or not path.is_file():
        return None
    try:
        lib = c.CDLL(str(path))
        fn = lib.read_ranges
    except (OSError, AttributeError):
        return None
    fn.argtypes = [c.POINTER(Range), c.c_size_t]
    fn.restype = c.c_int
    if os.getenv("BADGER_DEEPSEEK_ASYNC") == "1" or os.getenv("BADGER_MUSE_ASYNC") == "1":
        try:
            start, join = lib.start_rows_checked, lib.join_rows
        except AttributeError:  # Older build, retain synchronous operation.
            return fn
        start.argtypes = [*fn.argtypes, c.POINTER(c.c_void_p)]
        start.restype = None
        join.argtypes = [c.c_void_p]
        join.restype = c.c_int
        fn.batch = start, join
    if os.getenv("BADGER_DEEPSEEK_PARALLEL_COPY") == "1" and hasattr(lib, "copy_expert"):
        copy = lib.copy_expert
        copy.argtypes = [c.POINTER(CopySpan), c.c_size_t]
        copy.restype = c.c_int
        fn.copy_expert = copy
    return fn


def ranges(specs, views, jobs):
    # The caller owns the writable views until the read or join returns.
    # One job per (expert, slot). Destinations never overlap.
    if len(specs) != len(views) or not 1 <= len(jobs) <= 24:
        raise ValueError("Invalid row request")
    if len({dst for _, dst in jobs}) != len(jobs):
        raise ValueError("Duplicate destination")
    spans = []
    for (fd, start, total, _, shape), view in zip(specs, views):
        if not shape or shape[0] <= 0 or total <= 0 or total % shape[0] or start < 0:
            raise ValueError("Invalid expert row span")
        size = total // shape[0]
        if (not view.flags.c_contiguous or not view.flags.writeable
                or view.nbytes != view.shape[0] * size or view.strides[0] != size):
            raise ValueError("Invalid row buffer")
        base = view.ctypes.data
        for src, dst in jobs:
            if not 0 <= src < shape[0] or not 0 <= dst < view.shape[0]:
                raise IndexError((src, dst))
            spans.append(Range(base + size * dst, start + size * src, size, fd))
    return (Range * len(spans))(*spans)


@contextmanager
def during_read(reader, specs, views, jobs):
    # Keep the descriptor array AND views alive until the native group drains.
    spans = ranges(specs, views, jobs)
    start, join = reader.batch
    # Native code sets the handle before control returns to Python. A
    # pending KeyboardInterrupt at that boundary must still drain the group.
    handle = c.c_void_p()
    try:
        start(spans, len(spans), c.byref(handle))
        if not handle:
            raise MemoryError("Unable to schedule expert reads")
        yield
    finally:
        if handle:
            error = join(handle)
            if error:
                raise OSError(error, "Native async expert read failed")


def read_rows(reader, specs, views, jobs):
    spans = ranges(specs, views, jobs)
    error = reader(spans, len(spans))
    if error:
        raise OSError(error, "Native expert read failed")


class Lookahead:
    """Privately stage predictions for at most two successive layers."""

    def __init__(self, pool, reader, width=1):
        self.pool, self.reader = pool, reader
        if not 1 <= width <= 4:
            raise ValueError("Muse prefetch width must be 1..4")
        self.width = width
        self.batches = {}
        self.spare = []
        self.early = hasattr(reader, "batch") and os.getenv("BADGER_MUSE_EARLY") == "1"
        self.backoff = 0
        self.extra_hits = self.extra_reads = 0
        self.pending = self.data = None
        self.scheduled = self.used = 0

    def reservations(self, target):
        if id(target) in self.batches:
            return self.batches[id(target)][1]
        return (self.reserved(target),)

    def consume(self, target, missing, mapping, views):
        """Publish only requested rows. Retry all reserved misses if the batch failed."""
        if id(target) in self.batches:
            page, ids, flight, staged = self.batches.pop(id(target))
            try:
                flight.__exit__(None, None, None)
            except OSError:
                return []
            finally:
                self.spare.append(staged)
            if page is not target:
                return []
            loaded = []
            for pos, i in enumerate(ids):
                if i in missing:
                    for view, data in zip(views, staged):
                        np.copyto(view[mapping[i]], data[pos])
                    loaded.append(i)
                    self.used += 1
                    self.extra_hits += int(pos > 0)
            return loaded
        row = self.finish(target, missing)
        if not row:
            return []
        i, buffers = row
        for view, data in zip(views, buffers):
            np.copyto(view[mapping[i]], data[0])
        return [i]

    def reserved(self, target):
        if self.pending is not None and self.pending[0] is target:
            return self.pending[1]
        return None

    def finish(self, target=None, missing=()):
        if target is None:
            for page, *_ in list(self.batches.values()):
                self.consume(page, (), {}, ())
        if self.pending is None:
            return None
        page, expert, future = self.pending
        self.pending = None
        try:
            future.result()
        except OSError:
            # A failed prediction must fall back to a normal checked read.
            return None
        if page is target and expert in missing:
            self.used += 1
            return expert, self.data
        return None

    def predict(self, target):
        # Only prefetch a single row, and only while the prior answer
        # continues to match. Never guess an index beyond its trace.
        cursor = len(target.recent)
        if self.pending or not target.capacity or cursor >= len(target.prior):
            return
        for i in target.prior[cursor]:
            if i not in target.cache:
                self._start(target, i)
                break

    def submit(self, target, scores):
        if self.pending or id(target) in self.batches or len(self.batches) >= 2 or not target.capacity:
            return
        # For verification, prioritize rows shared by multiple proposed tokens.
        scores = scores.reshape(-1, target.count if hasattr(target, "count") else scores.size)
        order = np.argsort(scores, axis=1)[:, -9:][:, ::-1]
        ranked = {}
        for row, top in zip(scores, order):
            for i in top[:8]:
                gap = row[i] - row[top[8]]
                if gap < 0.12:
                    break
                if i not in target.cache:
                    ranked[int(i)] = ranked.get(int(i), 0) + float(gap)
        if not ranked:
            return
        ids = sorted(ranked, key=ranked.get, reverse=True)[:self.width]
        if not hasattr(self.reader, "batch"):
            self._start(target, ids[0])
            return
        if self.extra_reads >= 64:
            if self.extra_hits * 4 < self.extra_reads * 3:
                self.backoff = 256
            self.extra_hits = self.extra_reads = 0
        if self.backoff:
            self.backoff -= 1
            ids = ids[:1]
        staged = self.spare.pop() if self.spare else [
            np.empty((self.width, *v.shape[1:]), v.dtype) for v in target.bank.views
        ]
        flight = during_read(self.reader, target.specs, staged,
                             [(i, pos) for pos, i in enumerate(ids)])
        flight.__enter__()
        self.batches[id(target)] = target, ids, flight, staged
        self.scheduled += len(ids)
        self.extra_reads += len(ids) - 1

    def _start(self, target, i):
        views = target.bank.views
        if self.data is None or any(
            buf.shape != v[:1].shape or buf.dtype != v.dtype
            for buf, v in zip(self.data, views)
        ):
            self.data = [np.empty_like(v[:1]) for v in views]
        future = self.pool.submit(read_rows, self.reader, target.specs, self.data, [(i, 0)])
        self.pending = target, i, future
        self.scheduled += 1
