"""Single-flight V4.1 slot banks. Only the real router selects experts.

Each layer has disjoint shared MLX storage. The previous layer may read
predictions into spare slots. No entry becomes a hit until its I/O completes.
"""
from collections import OrderedDict
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from ..muse_io import read_rows
from ..slots import fill


class MetalBank:
    def __init__(self, store, prefix, capacity, reader, pool, lookahead):
        count, _, _, self.expert_bytes = store.layouts[prefix]
        self.plan = SimpleNamespace(count=count)
        self.capacity = capacity
        self.reader, self.pool = reader, pool
        self.limit = min(lookahead, max(0, capacity - store.cfg["text_config"]["num_experts_per_tok"]))
        self.width = capacity - self.limit
        self.slot_of = OrderedDict()
        self.free = list(range(capacity))
        self.pending = None
        self.hits = self.misses = self.scheduled = self.useful = 0
        self.next_layer = None
        self.specs = [store.index[f"{prefix}.{part}.{leaf}"] for part in ("w1", "w2", "w3")
                      for leaf in ("weight", "scales")]
        arrays = [mx.zeros((capacity, *shape[1:]), mx.uint32 if dtype == "U32" else mx.uint8)
                  for _, _, _, dtype, shape in self.specs]
        mx.eval(arrays)
        self.views = [np.asarray(a) for a in arrays]
        if any(not v.flags.writeable or not np.shares_memory(v, np.asarray(memoryview(a)))
               for a, v in zip(arrays, self.views)):
            raise RuntimeError("MLX expert buffers must share writable CPU storage")
        self.projections = dict(zip(("w1", "w2", "w3"), zip(arrays[::2], arrays[1::2])))

    def read(self, jobs):
        if self.reader is not None:
            for first in range(0, len(jobs), 24):
                read_rows(self.reader, self.specs, self.views, jobs[first:first+24])
        else:
            for expert, slot in jobs:
                for view, (fd, offset, total, _, shape) in zip(self.views, self.specs):
                    size = total // shape[0]
                    fill(view[slot], fd, offset + expert * size, size)

    def predict(self, x):
        if self.next_layer is None or x.shape[-2] > 6:
            return
        gate, bank = self.next_layer
        if not bank.limit or bank.pending is not None:
            return
        ids, _ = gate(x[:, -1:])
        return bank, ids

    def schedule(self, guesses):
        jobs = []
        for i in guesses:
            if len(jobs) >= self.limit or not self.free:
                break
            if i not in self.slot_of and 0 <= i < self.plan.count:
                jobs.append((i, self.free.pop()))
        if jobs:
            self.pending = (self.pool.submit(self.read, jobs), jobs)
            self.scheduled += len(jobs)

    def drain(self, needed=()):
        if self.pending is None:
            return {}
        future, jobs = self.pending
        self.pending = None
        try:
            future.result()
        except Exception:
            self.free.extend(slot for _, slot in jobs)
            raise
        ready = {}
        for expert, slot in jobs:
            if expert in needed:
                ready[expert] = slot
                self.useful += 1
            else:
                self.free.append(slot)
        return ready

    def reserve(self, unique):
        if len(unique) > self.width or any(not 0 <= e < self.plan.count for e in unique):
            raise ValueError("Invalid V4.1 route")
        ready = self.drain(unique)
        missing = [e for e in unique if e not in self.slot_of]
        self.hits += len(unique) - len(missing)
        self.misses += len(missing)
        # Protect every hit, even those appearing after a miss in router order.
        for e in unique:
            if e in self.slot_of:
                self.slot_of.move_to_end(e)
        while len(self.slot_of) + len(missing) > self.width:
            self.free.append(self.slot_of.popitem(last=False)[1])
        jobs = [(e, self.free.pop()) for e in missing if e not in ready]
        if jobs:
            try:
                self.read(jobs)
            except BaseException:
                self.free.extend(s for _, s in jobs)
                self.free.extend(ready.values())
                raise
        self.slot_of.update(ready)
        self.slot_of.update(jobs)
        return self.slot_of
