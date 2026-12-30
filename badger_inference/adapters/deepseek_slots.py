"""Single-flight SSD reads directly into fenced, unmapped MLX expert rows."""


class Lease:
    def __init__(self, bank, slot, views):
        self.bank = bank
        self.slot = slot
        self.views = views  # retain all six owners through worker completion

    def release(self):
        self.bank.free.append(self.slot)


class StagingSlots:
    """One spare within each participating bank. Never evict on the reader thread."""

    def __init__(self):
        self.spares = {}
        self.requested = set()
        self.submitted = self.installed = self.evictions = self.saved = 0

    def report(self):
        result = (f"Direct slots | submitted {self.submitted} | installed {self.installed} "
                  f"| spare evictions {self.evictions} | copy bytes avoided {self.saved}")
        self.submitted = self.installed = self.evictions = self.saved = 0
        return result

    def clear(self):
        # Spares stay on the ordinary free list between uses. Never carry
        # eligibility through prompt staging, new requests or resizing.
        self.spares.clear()
        self.requested.clear()

    def lease(self, bank, views):
        key = id(bank)
        self.requested.add(key)
        spare = self.spares.pop(key, None)
        if spare is None:
            return None
        slot, owners = spare
        if (not bank.free or bank.free[-1] != slot or slot in bank.slot_of.values()
                or len(views) != 6 or not all(a is b for a, b in zip(owners, views))):
            return None
        lease = Lease(bank, slot, views)
        bank.free.pop()
        return lease

    def after_fence(self, bank, protected, views, pressure, victims):
        # The caller has reserved ALL real misses and drained earlier GPU
        # users. The current projection cannot index an unrequested victim.
        key = id(bank)
        self.spares.pop(key, None)
        # Leave a hole only for an active prediction stream. Once a layer
        # stops forecasting, the next real miss reclaims its whole bank.
        reserve = key in self.requested
        self.requested.discard(key)
        if not bank.free:
            if not reserve:
                return
            victim = next(victims, None) if victims is not None else bank._victim(protected)
            if victim is None:
                return
            bank.free.append(bank.slot_of.pop(victim))
            if pressure is not None:
                pressure.evict(victim)
            self.evictions += 1
        self.spares[key] = bank.free[-1], tuple(views)
