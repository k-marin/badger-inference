"""Single-sequence Flash Next expert paging with isolated predictive reads."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import BoundedSemaphore, Lock
from time import perf_counter

import numpy as np

from .flash_next import PLE


class MappedEmbedding:
    """Gather only the selected Q8 n-gram rows from the checked checkpoint."""

    def __init__(self, store):
        from ..checkpoint import DTYPES

        files = {f.fileno(): f for f in store.files.values()}
        self.shards = []
        for i in range(128):
            arrays = []
            for suffix in ("weight", "scales", "biases"):
                fd, off, _, dt, shape = store.index[f"{PLE}{i}.{suffix}"]
                arrays.append(np.memmap(files[fd], DTYPES[dt], "r", off, shape))
            self.shards.append(arrays)
        self.rows = len(self.shards[0][0])

    def __call__(self, indices):
        import mlx.core as mx
        from ..engine import array

        ids = np.asarray(indices).reshape(-1)
        shard, row = np.divmod(ids, self.rows)
        if np.any(shard < 0) or np.any(shard >= len(self.shards)):
            raise IndexError("Invalid Flash Next n-gram index")
        out = [np.empty((len(ids), a.shape[1]), a.dtype) for a in self.shards[0]]
        for i in np.unique(shard):
            positions = np.flatnonzero(shard == i)
            for dest, src in zip(out, self.shards[i]):
                dest[positions] = src[row[positions]]
        return mx.dequantize(*map(array, out), group_size=32, bits=8).reshape(*indices.shape, 160)


def cold_expert(scores, resident):
    """Prefetch only the top prediction, preferring the confirmed seed row."""
    for token in scores:
        row = int(np.argmax(token))
        if row not in resident and np.isfinite(token[row]):
            return row
    return None


@dataclass
class Ticket:
    lock: Lock = field(default_factory=Lock)
    expired: bool = False
    row: int | None = None
    work: object = None
    ready: bool = False


class Pipeline:
    """CPU scheduling owns the cache. ANE and I/O threads see only snapshots."""

    def __init__(self, reader):
        self.reader = reader
        self.ane = ThreadPoolExecutor(1, "badger-ane")
        self.io = ThreadPoolExecutor(2, "badger-ssd")
        self.gates = BoundedSemaphore(2)
        self.reads = BoundedSemaphore(2)
        self.pending = {}
        self.stats = Counter()
        self.failed = False
        self.history = {}

    def enabled(self, target):
        state = self.history.setdefault(target, [0, 0, 0])
        if state[2]:
            state[2] -= 1
            self.stats["skipped"] += 1
            return False
        return not self.failed

    def feedback(self, target, useful):
        # Pause layers with too few useful reads, including already warm banks.
        state = self.history.setdefault(target, [0, 0, 0])
        state[0] += 1
        state[1] += useful
        if state[0] >= 6:
            if state[1] < 4:
                state[2] = 24
            state[:2] = [0, 0]

    def stage(self, specs, row):
        from ..checkpoint import DTYPES
        from ..muse_io import read_rows

        buffers = [np.empty((1, *shape[1:]), DTYPES[dt]) for _, _, _, dt, shape in specs]
        read_rows(self.reader, specs, buffers, [(row, 0)])
        return buffers

    def _forecast(self, ticket, predict, features, resident, specs):
        try:
            row = cold_expert(predict(features), resident)
            if row is None:
                return
            with ticket.lock:
                if ticket.expired or not self.reads.acquire(blocking=False):
                    return
                try:
                    ticket.work = self.io.submit(self.stage, specs, row)
                except BaseException:
                    self.reads.release()
                    raise
                ticket.work.add_done_callback(lambda _: self.reads.release())
                ticket.row = row
        except Exception:
            self.failed = True
        finally:
            self.gates.release()

    def offer(self, target, predict, features):
        if self.failed or target in self.pending:
            return
        if not self.gates.acquire(blocking=False):
            self.stats["busy"] += 1
            return
        ticket = Ticket()
        try:
            self.ane.submit(self._forecast, ticket, predict, features,
                            frozenset(target.cache), target.specs)
        except BaseException:
            self.gates.release()
            raise
        self.pending[target] = ticket
        self.stats["forecasts"] += 1

    def reserved(self, target):
        # Freeze the choice before demand submission. A late forecast cannot
        # launch a duplicate read after this point.
        ticket = self.pending.get(target)
        if not ticket:
            return None
        with ticket.lock:
            ticket.expired = True
            if ticket.row is not None:
                self.stats["scheduled"] += 1
                ticket.ready = ticket.work.done()
                if ticket.ready:
                    self.stats["complete"] += 1
            return ticket.row

    def finish(self, target, missing):
        ticket = self.pending.pop(target, None)
        if ticket is None:
            return None
        self.feedback(target, ticket.row is not None and ticket.row in missing)
        if ticket.row is None:
            return None
        if ticket.row not in missing:
            ticket.work.cancel()
            return None
        # Other demand reads were submitted first by Slots.prepare().
        start = perf_counter()
        try:
            buffers = ticket.work.result()
        except Exception:
            self.stats["failed_reads"] += 1
            return None
        finally:
            self.stats["join_ms"] += (perf_counter() - start) * 1000
        self.stats["used"] += 1
        self.stats["ready_used"] += int(ticket.ready)
        return ticket.row, buffers

    def close(self):
        for ticket in self.pending.values():
            with ticket.lock:
                ticket.expired = True
        self.ane.shutdown(wait=True)
        self.io.shutdown(wait=True)
        self.pending.clear()


def compile_gate(layer):
    import mlx.core as mx
    from ..ane import compile_network

    weight = np.array(layer.mlp.gate.weight.astype(mx.float32))
    if weight.shape != (512, 2560):
        raise ValueError("Flash Next forecasting requires an unquantized 512 by 2560 gate")
    fn = compile_network(2560, 256, lambda mb, x: mb.conv(x=x, weight=weight[:, :, None, None]))

    def predict(rows):
        # Single-row projections are scheduled on CPU on M5 Max.
        padded = np.zeros((256, 2560), dtype=np.float32)
        padded[:len(rows)] = rows
        return fn(padded)[:len(rows)]

    return predict


class PagedSwitch:
    def __init__(self, pager, index):
        from ..engine import pool, switch
        from ..slots import Slots

        self.pager = pager
        self.index = index
        store = pager.store
        prefix = store.prefixes[index]
        self.slots = Slots(store, prefix, lambda: switch(store, prefix), pool)

    def __call__(self, x, indices):
        import mlx.core as mx

        pager = self.pager
        slots = self.slots
        # Reading the real indices synchronizes the preceding causal layers.
        # The next forward is launched only after evaluating this one's logits.
        dest = self.index + pager.gap
        if pager.decoding and pager.gap and dest < len(pager.pages):
            target = pager.pages[dest].slots
            if pager.pipeline.enabled(target):
                features = x.reshape(-1, 2560).astype(mx.float32)
                mx.eval(indices, features)
                pager.pipeline.offer(target, pager.gates[dest], np.array(features))
        ids = np.asarray(indices).reshape(-1)
        unique = list(dict.fromkeys(ids.tolist()))
        missing = sum(i not in slots.cache for i in unique)
        if pager.decoding:
            pager.stats["misses"] += missing
        start = perf_counter()
        op, positions = slots.prepare(unique, unique, pager.store.ssd_slots, False)
        if pager.decoding:
            pager.stats["prepare_ms"] += 1000 * (perf_counter() - start)
        pager.store.reads += missing
        pager.store.hits += len(unique) - missing
        local = np.zeros(512, dtype=np.uint32)
        local[unique] = positions
        out = op(x, mx.array(local[ids]).reshape(indices.shape))
        mx.async_eval(out)
        return out


class Pager:
    def __init__(self, store, model):
        import fcntl
        from ..muse_io import load_reader

        self.store = store
        self.layers = model.model.layers
        store.reader = load_reader()
        if not store.reader:
            raise RuntimeError("Build the native reader with ./native/muse/build")
        for file in store.files.values():
            fcntl.fcntl(file.fileno(), fcntl.F_NOCACHE, 1)
        self.gates = {}
        self.pages = [PagedSwitch(self, i) for i in range(len(self.layers))]
        for layer, page in zip(self.layers, self.pages):
            layer.mlp.switch_mlp = page
        self.decoding = False
        self.pipeline = None
        self.gap = 0

    def configure(self, gap):
        if gap and gap not in range(4, 9):
            raise ValueError("Expected a forecast distance of 4 through 8")
        for i in range(gap, len(self.layers)) if gap else ():
            if i not in self.gates:
                self.gates[i] = compile_gate(self.layers[i])
        self.gap = gap

    def begin(self):
        self.store.budget.phase = "generating"
        self.store.budget.tick()
        self.stats = Counter()
        self.pipeline = Pipeline(self.store.reader) if self.gap else None
        for page in self.pages:
            page.slots.ahead = self.pipeline
        self.decoding = True

    def finish(self):
        self.decoding = False
        if self.pipeline:
            self.pipeline.close()
            self.stats.update(self.pipeline.stats)
            if self.pipeline.failed:
                self.stats["forecast_failed"] = 1
            self.pipeline = None
        for page in self.pages:
            page.slots.ahead = None
        self.stats["demand"] = self.stats["misses"] - self.stats["used"]
        self.stats["extra"] = self.stats["scheduled"] - self.stats["used"]
        return dict(self.stats)
