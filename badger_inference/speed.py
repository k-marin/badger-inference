"""Content-free timing samples for the local VS Code status bar."""

import os
import time
from contextlib import suppress

from .budget import PROC, status_file
from .config import save


class SpeedMeter:
    """One instance per serial server. Clock intervals match the decode profiler."""

    def __init__(self, alias):
        self.path = status_file(alias).with_name(alias + ".speed.json")
        self.history = []
        self.current = None
        self.started = PROC.create_time()
        self.totals = dict(requests=0, failures=0, output_tokens=0, decode_tokens=0,
                           decode_seconds=0.0, decode_tokens_per_second=0.0)
        self.publish()

    def publish(self):
        # A missing/read-only status directory must never interrupt inference.
        with suppress(OSError):
            save(self.path, dict(pid=os.getpid(), started=self.started, current=self.current,
                                 recent=self.history, updated=time.time(), totals=self.totals))

    def begin(self, start, inputs):
        self.start = start
        self.first = None
        self.current = dict(at=time.time(), inputs=inputs, tokens=0, ttft=None, decode=0.0)
        self.publish()

    def token(self, count, now):
        if self.first is None:
            self.first = now
            self.current["ttft"] = now - self.start
        self.current["tokens"] = count
        self.current["decode"] = now - self.first
        if count == 1 or now >= self.next_update:
            self.next_update = now + 0.5
            self.publish()

    def finish(self, now, failed=False):
        self.current.update(elapsed=now - self.start, failed=failed)
        totals = self.totals
        totals["requests"] += 1
        if failed:
            totals["failures"] += 1
        else:
            totals["output_tokens"] += self.current["tokens"]
            if self.current["decode"] > 0:
                totals["decode_tokens"] += max(0, self.current["tokens"] - 1)
                totals["decode_seconds"] += self.current["decode"]
                totals["decode_tokens_per_second"] = totals["decode_tokens"] / totals["decode_seconds"]
        self.history = [self.current, *self.history[:5]]
        self.current = None
        self.publish()

    def usage_since(self, before, inputs):
        """Only report this request's last generation on the serial server.

        finish() replaces the list even when the number of entries is unchanged.
        Adapter-generated replies with no model call must not inherit old counts.
        """
        sample = self.history[0] if self.history is not before and self.history else {}
        prompt = sample.get("inputs", inputs)
        output = sample.get("tokens", 0)
        usage = dict(prompt_tokens=prompt, completion_tokens=output, total_tokens=prompt + output)
        if "cached" in sample:
            usage["prompt_tokens_details"] = dict(cached_tokens=sample["cached"])
        if "prediction_accepted" in sample:
            usage["completion_tokens_details"] = dict(
                accepted_prediction_tokens=sample["prediction_accepted"],
                rejected_prediction_tokens=sample["prediction_rejected"])
        return usage

    def close(self):
        with suppress(OSError):
            self.path.unlink()

