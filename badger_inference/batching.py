"""Single MLX owner, independent HTTP consumers and per-sequence state."""

from dataclasses import dataclass, field
from queue import Empty, Full, Queue
from threading import Event, local


@dataclass
class Request:
    ids: list
    limit: int
    output: Queue = field(default_factory=lambda: Queue(256))
    cancelled: Event = field(default_factory=Event)


class Scheduler:
    def __init__(self, factory, capacity, log):
        self.factory = factory
        self.engine = factory()
        self.capacity = capacity
        self.log = log
        self.waiting = Queue(2 * capacity)
        self.active = {}
        self.current = local()
        self.ready = Event()

    def tokens(self, ids, limit):
        job = Request(ids, limit)
        try:
            self.waiting.put_nowait(job)
            self.ready.set()
        except Full:
            raise MemoryError("Inference queue full. Retry later.") from None
        self.current.inputs = len(ids)
        self.current.count = 0
        try:
            while True:
                try:
                    item = job.output.get(timeout=0.5)
                except Empty:
                    if job.cancelled.is_set():
                        raise MemoryError("Batch stopped or client too slow")
                    continue
                if item is None:
                    return
                self.current.count += 1
                yield item
                if self.current.count == limit:
                    return
        finally:
            job.cancelled.set()

    def usage(self):
        n = self.current.inputs
        k = self.current.count
        return dict(prompt_tokens=n, completion_tokens=k, total_tokens=n + k)

    def step(self):
        try:
            self._advance()
        except (MemoryError, RuntimeError, ValueError) as exc:
            # A failed forward pass can leave every lane's cache half updated.
            self.log("Resetting failed MLX batch:", str(exc))
            for job in self.active.values():
                job.cancelled.set()
            self.active.clear()
            self.engine.close()
            self.engine = self.factory()

    def _advance(self):
        # Only the serving thread touches MLX, including cache removal.
        cancelled = [uid for uid, job in self.active.items() if job.cancelled.is_set()]
        if cancelled:
            self.engine.remove(cancelled)
            for uid in cancelled:
                del self.active[uid]
        while len(self.active) < self.capacity:
            try:
                job = self.waiting.get_nowait()
            except Empty:
                break
            if job.cancelled.is_set():
                continue
            try:
                (uid,) = self.engine.insert([job.ids], max_tokens=[job.limit])
            except Exception:
                job.cancelled.set()
                raise
            self.active[uid] = job
            self.log(f"Batch admitted {uid} active {len(self.active)}")
        if not self.active:
            return
        _, responses = self.engine.next()
        for response in responses:
            job = self.active[response.uid]
            # The last length-limited token is real. EOS is never billable.
            try:
                job.output.put_nowait(None if response.finish_reason == "stop" else response.token)
            except Full:
                job.cancelled.set()
            if response.finish_reason is not None:
                del self.active[response.uid]

    def close(self):
        for job in self.active.values():
            job.cancelled.set()
        while not self.waiting.empty():
            self.waiting.get_nowait().cancelled.set()
        self.engine.close()
