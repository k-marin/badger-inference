"""Optional parallel positional reads for checked, shared MLX row buffers."""
import ctypes as c
from pathlib import Path
import sys

import numpy as np


class Range(c.Structure):
    _fields_ = [
        ("dst", c.c_void_p), ("off", c.c_int64), ("n", c.c_size_t),
        ("fd", c.c_int), ("error", c.c_int),
    ]


def load_reader():
    path = Path(__file__).resolve().parents[1] / "native/.build-muse/rows.dylib"
    if sys.platform != "darwin" or not path.is_file():
        return None
    try:
        fn = c.CDLL(str(path)).read_ranges
    except (OSError, AttributeError):
        return None
    fn.argtypes = [c.POINTER(Range), c.c_size_t]
    fn.restype = c.c_int
    return fn


def read_rows(reader, specs, views, jobs):
    # The caller owns the writable views until the synchronous call returns.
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
    error = reader((Range * len(spans))(*spans), len(spans))
    if error:
        raise OSError(error, "Native expert read failed")


class Lookahead:
    """One predicted expert in isolated CPU storage. Never write ahead to live slots."""

    def __init__(self, pool, reader):
        self.pool, self.reader = pool, reader
        self.pending = self.data = None
        self.scheduled = self.used = 0

    def reserved(self, target):
        if self.pending is not None and self.pending[0] is target:
            return self.pending[1]
        return None

    def finish(self, target=None, missing=()):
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
        if self.pending or target.capacity == 0:
            return
        order = scores.argsort()[::-1]
        for i in order[:8]:
            if scores[i] - scores[order[8]] < 0.12:
                break
            i = int(i)
            if i in target.cache:
                continue
            self._start(target, i)
            break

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
