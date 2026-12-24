"""Reusable expert slots for single-flight MLX hybrid inference."""

import ctypes
from collections import OrderedDict
from concurrent.futures import wait

import numpy as np

from .checkpoint import DTYPES, KEYS

# macOS Python has no preadv. Use the platform's 64-bit positional read on
# a checked, writable buffer. The caller holds the views until all reads join.
pread = ctypes.CDLL(None, use_errno=True).pread
pread.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64)
pread.restype = ctypes.c_ssize_t


def fill(view, fd, start, size):
    if not view.flags.c_contiguous or not view.flags.writeable or view.nbytes != size:
        raise ValueError("Invalid MLX slot buffer")
    done = 0
    while done < size:
        n = pread(fd, view.ctypes.data + done, size - done, start + done)
        if n < 0:
            raise OSError(ctypes.get_errno(), "Expert read failed")
        if not n:
            raise OSError("Incomplete expert row")
        done += n


class Bank:
    def __init__(self, specs, n, op, source=None, positions=(), prefix=None):
        import mlx.core as mx

        self.n = n
        self.op = op
        self.arrays = []
        weights = []
        tail = n - (prefix.n if prefix else 0)
        if tail <= 0 or len(positions) > tail:
            raise ValueError("Invalid expert bank extension")
        if positions:
            selected = mx.array(list(positions) + [0] * (tail - len(positions)), mx.uint32)
        for j, (key, (_, _, _, dt, shape)) in enumerate(zip(KEYS, specs)):
            if positions:
                a = mx.take(source.arrays[j], selected, axis=0)
            else:
                a = mx.zeros((tail, *shape[1:]), getattr(mx, DTYPES[dt]))
            if prefix:
                a = mx.concatenate([prefix.arrays[j], a], axis=0)
            self.arrays.append(a)
            weights.append((key, a.view(mx.bfloat16) if dt == "BF16" else a))
        mx.eval(self.arrays)
        self.views = [np.asarray(a) for a in self.arrays]
        for view, a in zip(self.views, self.arrays):
            if (not view.flags.writeable or not view.flags.c_contiguous
                    or not np.shares_memory(view, np.asarray(memoryview(a)))):
                raise RuntimeError("MLX storage not shared and writable. Set BADGER_METAL_ROWS=0.")
        # Validated shapes use the live slot count in place of the
        # one-row placeholder allocated by the paged SwitchGLU.
        self.op.load_weights(weights, strict=False)

    def copy(self, source, pairs):
        if not pairs:
            return
        for a, b in zip(self.views, source.views):
            for d, s in pairs:
                np.copyto(a[d], b[s])


class StagedRows:
    """First-tile rows for a single layer. A pending read owns its bank."""

    def __init__(self, owner, ids, bank, task):
        self.owner = owner
        self.ids = ids
        self.bank = bank
        self.task = task

    def join(self):
        self.task.result()

    def take(self, owner, ids):
        self.join()
        if (self.owner is not owner or self.bank is None
                or ids[:len(self.ids)] != self.ids):
            raise ValueError("Unexpected expert prefix")
        bank, self.bank = self.bank, None
        return bank


class Slots:
    def __init__(self, store, prefix, factory, pool):
        self.specs = [store.index[prefix + key] for key in KEYS]
        self.count = store.layouts[prefix][0]
        self.factory = factory
        self.pool = pool
        self.cache = OrderedDict()
        self.bank = None
        self.recent = []
        self.prior = []
        self.archive = []
        self.multiple = getattr(store, "frequent", False)
        self.gather = getattr(store, "gather", False)
        self.compact_op = None
        self.reader = getattr(store, "reader", None)
        self.read_batch = getattr(store, "read_batch", 16)
        self.ahead = getattr(store, "ahead", None)

    @property
    def capacity(self):
        return self.bank.n if self.bank else 0

    def resize(self, n):
        if n == self.capacity:
            return
        if not n:
            self.compact_op = None
            self.cache.clear()
            self.bank = None
            return
        keep = list(self.cache)[-n:]
        self.bank = Bank(self.specs, n, self.factory(), self.bank, [self.cache[i] for i in keep])
        self.cache.clear()
        self.cache.update((i, j) for j, i in enumerate(keep))

    def read(self, bank, i, slot, keys):
        if not 0 <= i < self.count:
            raise IndexError(i)
        for j in keys:
            fd, start, total, _, _ = self.specs[j]
            size = total // self.count
            fill(bank.views[j][slot], fd, start + i * size, size)

    def predict(self, unique=None):
        """Prioritize likely near-term reuse in the eviction order.

        Keep at most four traces of 48 routing steps with frequency caching.
        Otherwise use the previous answer only, capped at 20 steps. On a
        divergence let the normal replacement policy take over.
        This never changes the router or supplies an output token.
        """
        if unique is None:
            if self.multiple and self.recent:
                self.archive = [self.recent, *self.archive[:3]]
            self.prior, self.recent = self.recent, []
            cursor = 0
        else:
            cursor = len(self.recent)
            if cursor == 0 and self.archive:
                active = set(unique)
                self.prior = max(self.archive, key=lambda t: len(active.intersection(t[0])))
            if cursor >= (48 if self.multiple else 20):
                return
            self.recent.append(tuple(unique))
            if cursor >= len(self.prior):
                return
            if 2 * len(set(unique).intersection(self.prior[cursor])) < len(unique):
                self.prior = []
                return
            cursor += 1
        order = self.prior[cursor:] + self.prior[:cursor]
        for group in reversed(order[:20]):
            for expert in group:
                if expert in self.cache:
                    self.cache.move_to_end(expert)
        return bool(self.prior)

    def read_many(self, bank, jobs):
        from .muse_io import read_rows

        for start in range(0, len(jobs), self.read_batch):
            read_rows(self.reader, self.specs, bank.views, jobs[start:start + self.read_batch])

    def stage(self, ids):
        # Expose no bank to the reader until all GPU copies into it complete.
        if not self.reader:
            raise ValueError("Staging requires native reads")
        if not ids or min(ids) < 0 or max(ids) >= self.count or len(ids) != len(set(ids)):
            raise ValueError("Invalid expert batch")
        positions = [self.cache.get(i, 0) for i in ids] if self.cache else []
        bank = Bank(self.specs, len(ids), self.factory(), self.bank, positions)
        jobs = [(i, j) for j, i in enumerate(ids) if i not in self.cache]
        task = self.pool.submit(self.read_many, bank, jobs)
        return StagedRows(self, ids, bank, task)

    def prepare(self, unique, ranked, cap, compact, preserve=False, priority=None, staged=None):
        # Routing the next layer depends on the previous layer's output.
        # The final logits and grouped prefill results are evaluated before
        # revisiting a bank. Earlier reads only write to isolated buffers.
        transient = preserve or staged is not None or len(unique) > cap
        if not unique or min(unique) < 0 or max(unique) >= self.count:
            raise ValueError("Invalid routed expert")
        prefix = staged.take(self, unique) if staged else None
        if transient:
            mapping = dict(zip(unique, range(len(unique))))
            if prefix:
                tail = unique[prefix.n:]
                positions = [self.cache.get(i, 0) for i in tail] if self.cache else []
                bank = prefix
                if tail:
                    bank = Bank(self.specs, len(unique), self.factory(), self.bank, positions, prefix)
            elif self.reader and self.cache:
                # Copy hits on the GPU, replacing missing positions before inference.
                slots = [self.cache.get(i, 0) for i in unique]
                bank = Bank(self.specs, len(unique), self.factory(), self.bank, slots)
            else:
                bank = Bank(self.specs, len(unique), self.factory())
                bank.copy(self.bank, [(mapping[i], self.cache[i]) for i in unique if i in self.cache])
        else:
            full = len(self.cache) >= self.capacity
            if self.capacity < len(unique) or (full and cap >= self.capacity + 8):
                self.resize(cap)
            bank = self.bank
            mapping = dict(self.cache)
        pending = unique[prefix.n:] if prefix and transient else unique
        missing = [i for i in pending if i not in self.cache]
        if not transient:
            if priority is not None and len(missing) + len(self.cache) > bank.n:
                order = sorted(self.cache, key=priority.__getitem__)
                for i in order:
                    self.cache.move_to_end(i)
            for i in unique:
                if i in self.cache:
                    self.cache.move_to_end(i)
            for i in missing:
                pos = len(self.cache)
                if pos == bank.n:
                    _, pos = self.cache.popitem(last=False)
                self.cache[i] = mapping[i] = pos

        tasks = []
        try:
            if self.reader:
                # Issue all other demand reads before joining a predicted
                # read. Its private buffer can never race a live slot.
                reserved = self.ahead.reserved(self) if self.ahead else None
                jobs = [(i, mapping[i]) for i in missing if i != reserved]
                if jobs:
                    self.read_many(bank, jobs)
                if self.ahead:
                    loaded = self.ahead.finish(self, missing)
                    if loaded:
                        i, data = loaded
                        for view, row in zip(bank.views, data):
                            np.copyto(view[mapping[i]], row[0])
                    elif reserved in missing:
                        self.read_many(bank, [(reserved, mapping[reserved])])
                missing = []
            # Fill the queue even on a single miss. For a large prefill
            # keep one task per expert to bound submission overhead.
            groups = (range(9),)
            if len(missing) == 1:
                groups = ((0,), (3,), (6,), (1, 2), (4, 5), (7, 8))
            elif len(missing) <= 4:
                groups = (range(3), range(3, 6), range(6, 9))
            for i in missing:
                for keys in groups:
                    tasks.append(self.pool.submit(self.read, bank, i, mapping[i], keys))
            for task in tasks:
                task.result()
        except BaseException:
            wait(tasks)
            self.resize(0)
            raise
        if preserve:
            return bank.op, [mapping[i] for i in unique]
        if transient:
            if cap:
                keep = ranked[-cap:]
                positions = [mapping.get(i, 0) for i in keep]
                warm = Bank(self.specs, cap, self.factory(), bank, positions)
                warm.copy(self.bank, [(j, self.cache[i]) for j, i in enumerate(keep)
                                      if i not in mapping])
                self.bank = warm
                self.cache.clear()
                self.cache.update((i, j) for j, i in enumerate(keep))
            else:
                self.resize(0)
        else:
            for i in ranked:
                self.cache.move_to_end(i)
        positions = [mapping[i] for i in unique]
        # The sorted batched gather can change reduction order depending
        # on the expert count. Preserve the reference shape and ordering.
        if self.gather and not transient and bank.n > 2 * len(unique):
            # For small rows and wide banks bound the working set of
            # gather_qmm to the selected rows. Keep the gather lazy.
            import mlx.core as mx
            if self.compact_op is None:
                self.compact_op = self.factory()
            selected = mx.array(positions, mx.uint32)
            weights = []
            for key, a, spec in zip(KEYS, bank.arrays, self.specs):
                x = mx.take(a, selected, axis=0)
                weights.append((key, x.view(mx.bfloat16) if spec[3] == "BF16" else x))
            self.compact_op.load_weights(weights, strict=False)
            return self.compact_op, list(range(len(unique)))
        if compact and not transient and positions != list(range(bank.n)):
            op = Bank(self.specs, len(unique), self.factory(), bank, positions).op
            return op, list(range(len(unique)))
        return bank.op, positions
