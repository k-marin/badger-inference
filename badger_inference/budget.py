"""Adjust retained expert rows to fit a live decimal-GB process target."""

import ctypes
import json
import os
import time

import psutil

from .config import HOME, profiles, save

G = 2**30
GB = 10**9


def status_file(alias):
    return HOME / (alias + ".status.json")


PROC = psutil.Process()
lib = ctypes.CDLL(None)


def pressure():
    v = ctypes.c_int()
    n = ctypes.c_size_t(ctypes.sizeof(v))
    if lib.sysctlbyname(
        b"kern.memorystatus_vm_pressure_level",
        ctypes.byref(v),
        ctypes.byref(n),
        None,
        0,
    ):
        return 1
    return v.value


def report(alias):
    print("Saved RAM target:", profiles()[alias]["ram_gb"], "GB")
    path = status_file(alias)
    if path.exists():
        info = json.loads(path.read_text())
        try:
            proc = psutil.Process(info["pid"])
            if proc.create_time() == info["started"]:
                print(
                    "Server:",
                    info["phase"],
                    "PID",
                    proc.pid,
                    "resident GB",
                    round(
                        psutil.Process(info.get("worker_pid") or proc.pid).memory_info().rss
                        / GB,
                        1,
                    ),
                )
                print("Mode", info.get("mode", "hybrid"))
                if info.get("worker_pid"):
                    print("Engine Swift", "Flash Next" if info.get("mode") == "flash-next" else "fused",
                          "| worker PID", info["worker_pid"])
                if info.get("mode") in ("resident", "flash-next"):
                    print(
                        "Loaded weights GB",
                        round(info["weights"] / GB, 2),
                        "| startup target GB",
                        info["target"],
                    )
                    return
                print(
                    "Layer",
                    info["layer"],
                    "of",
                    info["layers"],
                    "| target GB",
                    info["target"],
                    "| cached GB",
                    round(info["cached"] / GB, 2),
                    "| experts/layer",
                    info["cap"],
                    "|",
                    info["state"],
                )
                return
        except psutil.NoSuchProcess:
            pass
    print("Stopped")


class ResidentBudget:
    mode = "resident"

    def __init__(self, alias, gb, weights, live):
        self.alias, self.gb, self.weights, self.live = alias, gb, weights, live
        self.pages = []
        self.phase = "idle"
        self.previous = None

    def tick(self, active=None, force=False):
        if self.live and self.previous != self.phase:
            save(
                status_file(self.alias),
                dict(
                    mode=self.mode,
                    worker_pid=getattr(self, "worker_pid", None),
                    started=PROC.create_time(),
                    pid=os.getpid(),
                    target=self.gb,
                    weights=self.weights,
                    phase=self.phase,
                ),
            )
            self.previous = self.phase


class Budget:
    mode = "hybrid"

    def __init__(self, alias, gb, row_size, experts, base, live=True):
        self.alias = alias
        self.row_size = row_size
        self.experts = experts
        self.base = base
        self.live = live
        self.started = PROC.create_time()
        self.initial = profiles()[alias]["ram_gb"]
        self.pages = []
        self.last = 0
        self.stamp = None
        self.swap = psutil.swap_memory().used
        self.hold = 0
        self.last_release = -100
        self.phase = "idle"
        self.layer = 0
        self.maxcap = experts
        self.gb = gb
        self.state = "ready"
        self.active = 0

    def tick(self, active=None, force=False):
        now = time.monotonic()
        if not force and now - self.last < 0.75:
            return
        self.last = now
        if active is not None:
            self.active = active
        try:
            saved = profiles()[self.alias]["ram_gb"]
            if self.initial != saved:
                self.gb = self.initial = saved
        except (OSError, ValueError, KeyError, TypeError):
            pass
        available = psutil.virtual_memory().available
        level = pressure()
        swap = psutil.swap_memory().used
        count = max(len(self.pages), 1)
        full = sum(p.row_size for p in self.pages) or self.row_size
        used = sum(len(p.cache) * p.row_size for p in self.pages)
        # Count the base weights and growing attention cache even if compressed.
        base = max(self.active, self.base, PROC.memory_info().rss - used)
        ceiling = max(0, int((self.gb * GB - base - 1.25 * G) // full))
        # A temporary staging allocation should not evict rows 62 times.
        # React immediately to critical pressure. Throttle repeated warnings.
        urgent = level >= 4 or available < 10 * G
        warning = level > 1 or available < 13 * G or swap - self.swap > 256 * 2**20
        if urgent or (warning and now - self.last_release > 8):
            release = max(1, int((13 if urgent else 4.5) * G / full))
            self.maxcap = max(0, min(self.maxcap, used // full) - release)
            self.last_release = now
            self.hold = now + 8
        elif (
            not warning
            and now >= self.hold
            and available > 17 * G
            and self.maxcap < self.experts
        ):
            self.maxcap = min(self.experts, self.maxcap + max(1, int(4 * G / full)))
            self.hold = now + 2
        self.swap = swap
        # Free + inactive memory can drop while reading several GB of files.
        # Stop growth at low headroom, without discarding the whole hot set.
        headroom = max(0, int((used + max(0, available - 13 * G)) // full))
        cap = min(self.maxcap, ceiling, headroom, self.experts)
        self.state = "pressure limited" if cap < ceiling else "on demand"
        for page in self.pages:
            page.cap = cap
            while len(page.cache) > cap:
                page.cache.popitem(last=False)
        if self.pages and self.live:
            info = dict(
                mode=self.mode,
                started=self.started,
                layers=count,
                pid=os.getpid(),
                target=self.gb,
                cap=cap,
                cached=sum(len(p.cache) * p.row_size for p in self.pages),
                state=self.state,
                phase=self.phase,
                layer=self.layer if self.phase.startswith("prompt") else 0,
            )
            if info != getattr(self, "previous", None):
                save(status_file(self.alias), info)
                self.previous = info
