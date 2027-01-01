"""Cache policy for the 40-layer offloaded V4.1 Flash model."""

from collections import Counter
from contextlib import contextmanager
import os
import time


# Estimated marginal benefit of one extra resident row on two coding traces.
# These are slot counts at 107 slots/layer, not expert IDs or a route predictor.
_CODE_SLOTS = (
    157, 122, 118, 117, 119, 96, 85, 86, 94, 98,
    81, 84, 90, 103, 63, 153, 68, 91, 82, 110,
    69, 84, 71, 100, 93, 82, 83, 108, 95, 116,
    109, 123, 116, 117, 129, 123, 144, 170, 162, 169,
)
MAX_FIT_ROWS = 8


def capacities(average):
    """Scale to the admitted budget, preserving the exact number of equal-cost rows."""
    sizes = [round(average * n / 107) for n in _CODE_SLOTS]
    sizes[0] += average * len(sizes) - sum(sizes)
    return sizes


def fit_average(average, row_bytes, active, budget):
    """Use up to eight more rows per layer within the measured post-load budget."""
    step = row_bytes * 40
    if active <= 0 or step <= 0 or budget <= active:
        return average
    return average + min(MAX_FIT_ROWS, max(0, 128 - average), (budget - active) // step)


@contextmanager
def protect_decode(store):
    """Preserve per-layer popularity during the next prompt, never its token data."""
    saved = []
    try:
        for bank in getattr(getattr(store, "vendor", None), "_moe_offload_slots", ()):
            if (getattr(bank, "_badger_verified", 0) < 32 or not bank._uses
                    or len(bank.slot_of) < getattr(bank, "_badger_base", bank.capacity) - 1):
                continue
            saved.append((bank, vars(bank).get("_score")))
            bank._badger_prefilling = True
            bank._score = lambda ids: None
        yield
    finally:
        for bank, previous in saved:
            bank._badger_prefilling = False
            if previous is None:
                del bank._score
            else:
                bank._score = previous


def prompt_groups(bank, ids, retain=True):
    """Run hits first. Leave room for hot hits while streaming the missing rows."""
    counts = Counter(ids)
    if not counts:
        return []
    if getattr(bank, "_badger_prefilling", False):
        # Limit the number of protected misses in a group so a long Agent
        # header cannot evict the complete decode working set in one pass.
        hits = [i for i in counts if i in bank.slot_of]
        misses = [i for i in counts if i not in bank.slot_of]
        width = min(bank.capacity, 12)
        return ([hits] if hits else []) + [
            misses[i:i+width] for i in range(0, len(misses), width)]
    # The upstream scorer normally counts a distinct expert only once per group.
    # Seed it with a bounded relative frequency, then let normal decay take over.
    mean = len(ids) / len(counts)
    bank._uses = {i: (min(8, count / mean), bank._clock) for i, count in counts.items()}
    hits = [i for i in counts if i in bank.slot_of]
    misses = [i for i in counts if i not in bank.slot_of]
    width = bank.capacity
    groups = [hits] if hits else []
    if retain and hits and len(counts) > width:
        # Each missing group is protected during installation. A full-width group
        # necessarily evicts every hit. Keep at least half a bank for parallel I/O.
        hot = sorted(counts, key=counts.get, reverse=True)[:width]
        keep = sum(i in bank.slot_of for i in hot)
        width -= min(keep, width // 2)
    if len(misses) > width:
        last = set(sorted(misses, key=counts.get)[-width:])
        # Keep file order inside each group so prefill still uses read-ahead.
        misses = [i for i in misses if i not in last] + sorted(last)
    first = len(misses) % width
    if first:
        groups.append(misses[:first])
    groups.extend(misses[i:i+width] for i in range(first, len(misses), width))
    return groups


def tune(mx, model, budget=0):
    """Change only empty equal-cost banks at startup, shrinking before growing."""
    layers = model.layers
    banks = [layer.ffn.experts.slots for layer in layers]
    if (len(banks) != 40 or len({b.expert_bytes for b in banks}) != 1
            or len({b.capacity for b in banks}) != 1
            or any(b.plan.count != 384 or b.slot_of or b._ahead for b in banks)):
        return
    average = banks[0].capacity
    # A resident draft head costs about eleven rows per bank at 110 GB.
    lower = 90 if getattr(getattr(model, "_config", None), "preserve_mtp", False) else 96
    balance = os.getenv("BADGER_DEEPSEEK_BALANCE", "0") == "1"
    # The vendor estimate can fall just below the supported range even
    # when the measured allocation leaves room for a balanced layout.
    if balance and lower - MAX_FIT_ROWS <= average <= 128:
        mx.synchronize()
        if budget and os.getenv("BADGER_DEEPSEEK_FIT", "0") == "1":
            average = fit_average(average, banks[0].expert_bytes, mx.get_active_memory(), budget)
    eligible = lower <= average <= 128
    if eligible and balance:
        for bank, size in sorted(zip(banks, capacities(average)), key=lambda pair: pair[1]):
            if size != bank.capacity:
                bank._resize(size)
    if os.getenv("BADGER_DEEPSEEK_HOT", "1") == "1":
        retain = os.getenv("BADGER_DEEPSEEK_RETAIN", "1" if eligible else "0") == "1"
        for layer, bank in zip(layers, banks):
            if eligible and retain and os.getenv("BADGER_DEEPSEEK_KEEP_DECODE", "0") == "1":
                bank._badger_verified = 0
            object.__setattr__(layer.ffn.experts, "_groups",
                               lambda ids, b=bank: prompt_groups(b, ids, retain))


# Equal-cost rows only. Limit teaching to one bounded sample per server.
LEARNING_GROUPS = 256
MAX_LEARNED_ROWS = 184


def learned_layout(current, floor, counts):
    """Move only equal-cost expansion rows at a safe prompt boundary."""
    target = list(current)
    ranks = [sorted(c.values(), reverse=True) for c in counts]

    def marginal(i, pos):
        # Smooth the popularity around the eviction boundary.
        return sum(ranks[i][pos - 8:pos + 8])

    # Transfer at most 240 rows in groups of four, requiring 25% more demand.
    for _ in range(60):
        donors = [i for i, n in enumerate(target) if n - 4 >= floor[i]]
        receivers = [i for i, n in enumerate(target) if n + 4 <= min(MAX_LEARNED_ROWS, current[i] + 24)]
        if not donors or not receivers:
            break
        low = min(donors, key=lambda i: marginal(i, target[i] - 2))
        high = max(receivers, key=lambda i: marginal(i, target[i] + 2))
        if 4 * marginal(high, target[high] + 2) <= 5 * marginal(low, target[low] - 2):
            break
        target[low] -= 4
        target[high] += 4
    return tuple(target)


class MissWindow:
    """Track demand for the last 16 displaced rows without keeping weights."""

    def __init__(self):
        self.ghost = {}
        self.groups = self.returns = self.misses = 0

    def observe(self, missing):
        self.groups += 1
        self.misses += len(missing)
        for row in missing:
            self.returns += self.ghost.pop(row, 0)
        if self.groups >= 512:
            self.groups //= 2
            self.returns //= 2
            self.misses //= 2

    def evict(self, row):
        self.ghost.pop(row, None)
        self.ghost[row] = 1
        if len(self.ghost) > 16:
            self.ghost.pop(next(iter(self.ghost)))


def pressure_layout(current, floor, windows):
    """Transfer at most four eight-row bundles, requiring a clear reuse gap."""
    result = list(current)
    if min(w.groups for w in windows) < 192:
        return tuple(result)
    demand = [w.returns / w.groups for w in windows]
    order = sorted(range(len(current)), key=demand.__getitem__)
    donors = [i for i in order if current[i] >= floor[i] + 8]
    receivers = [i for i in reversed(order)
                 if current[i] + 8 <= min(MAX_LEARNED_ROWS, floor[i] + 32)]
    for low, high in list(zip(donors, receivers))[:4]:
        if demand[high] <= 1.5 * demand[low] + 0.01:
            break
        result[low] -= 8
        result[high] += 8
    return tuple(result)


def configure_elastic(store, banks, available):
    """Cold capacity is the ceiling for wide prompts. Never resize a busy bank."""
    if (os.getenv("BADGER_DEEPSEEK_ELASTIC", "0") != "1"
            or len(banks) != 40 or not all(hasattr(b, "_badger_verified") for b in banks)
            or len({b.expert_bytes for b in banks}) != 1):
        return
    initial = tuple(b.capacity for b in banks)
    average = sum(initial) // len(initial)
    goal = os.getenv("BADGER_DEEPSEEK_EXPERT_GB")
    if goal is not None:
        if not goal.isdecimal() or not 1 <= int(goal) <= 100:
            raise ValueError("BADGER_DEEPSEEK_EXPERT_GB must be 1..100")
        # Decode growth only. Never increase the wide-prefill admission budget.
        ceiling = min(128, int(goal) * 10**9 // (len(banks) * banks[0].expert_bytes))
        store.expert_average = ceiling
    if not 90 <= average <= (128 if goal else 116) or tuple(capacities(average)) != initial:
        return
    requested = os.getenv("BADGER_DEEPSEEK_WARM_ROWS")
    if requested is not None:
        if not requested.isdecimal() or not 1 <= int(requested) <= 12:
            raise ValueError("BADGER_DEEPSEEK_WARM_ROWS must be 1..12")
        store.warm_rows = int(requested)
    store.decode_slots = initial, int(available)
    age = os.getenv("BADGER_DEEPSEEK_ROUTE_AGE", "1")
    if age not in ("1", "2", "4", "5", "8"):
        raise ValueError("BADGER_DEEPSEEK_ROUTE_AGE must be 1, 2, 4, 5 or 8")
    for bank in banks:
        bank._badger_base = bank.capacity
        bank._badger_age_extra = int(age) - 1
        if os.getenv("BADGER_DEEPSEEK_PRESSURE") == "1":
            bank._pressure = MissWindow()
        elif os.getenv("BADGER_DEEPSEEK_LEARN_SLOTS") == "1":
            bank._route_counts = Counter()
            bank._route_groups = 0


def keep_expansion(mx, store, length):
    """A verified warm suffix fits alongside the larger banks and scratch."""
    policy = getattr(store, "decode_slots", None)
    if (policy is None or not 1 <= length <= 3328
            or os.getenv("BADGER_DEEPSEEK_STAGE", "0") != "1"):
        return False
    initial, limit = policy
    banks = store.vendor._moe_offload_slots
    # A long OpenCode suffix needs the staging bank plus 6 GB scratch.
    reserve = 6_500_000_000
    if length > 2304:
        first = banks[0]
        if (not getattr(store, "warm_rows", None) or not hasattr(first, "plan")
                or not 2 <= first.plan.capacity <= 128):
            return False
        reserve = 6_000_000_000 + first.plan.capacity * first.expert_bytes
    if (sum(b.capacity for b in banks) <= sum(initial)
            or mx.get_active_memory() + reserve > limit):
        return False
    # A short follow-up can arrive before the first 32 verification groups.
    # Reuse capacity even for partially filled banks. protect_decode still
    # decides independently whether each bank has useful scores to preserve.
    if length <= 128:
        return all(not b._ahead for b in banks)
    return all(b._badger_verified >= 32 and b._uses and not b._ahead
               and len(b.slot_of) >= n - 1 for b, n in zip(banks, initial))


def copy_layers(mx, states):
    """Queue independent device copies for an unpadded, single-request cache."""
    zero = mx.array([0], dtype=mx.int32)

    def copy(v):
        if v is None:
            return None
        if v.ndim and v.shape[0] == 1 and v.size:
            return mx.take(v, zero, axis=0)
        return mx.array(v)

    return [[copy(v) for v in arrays] for arrays, _, _ in states]


def adjust(mx, store, log, *, decode):
    """Borrow prompt memory during decode. Return it before large or unprotected prompts."""
    policy = getattr(store, "decode_slots", None)
    if policy is None:
        return
    initial, limit = policy
    banks = store.vendor._moe_offload_slots
    current = tuple(b.capacity for b in banks)
    row = banks[0].expert_bytes
    learning = False
    if not decode:
        target = initial
    elif current != initial and hasattr(banks[0], "_pressure"):
        windows = [b._pressure for b in banks]
        if (min(w.groups for w in windows) < 192
                or any(b._ahead or b.capacity < base for b, base in zip(banks, initial))
                or mx.get_active_memory() + 2 * max(MAX_LEARNED_ROWS, max(current)) * row + 500_000_000 > limit):
            return
        target = pressure_layout(current, initial, windows)
        log(f"V4.1 pressure | {sum(w.returns for w in windows)} recent returns "
            f"from {sum(w.misses for w in windows)} misses")
        for bank in banks:
            bank._pressure = MissWindow()
        learning = True
    elif current != initial:
        # Learn once from complete verification groups. Reuse the result
        # across chats without preserving any prompt or ordered trace.
        if (getattr(store, "learned_slots", None) is not None
                or not all(getattr(b, "_route_groups", 0) >= LEARNING_GROUPS for b in banks)
                or any(b._ahead or b.capacity < base for b, base in zip(banks, initial))
                or mx.get_active_memory() + 2 * MAX_LEARNED_ROWS * row + 500_000_000 > limit):
            return
        target = learned_layout(current, initial, [b._route_counts for b in banks])
        learning = True
    else:
        # The short path including prompt staging peaked 4.1 GB above
        # baseline. Keep 6 GB free for context and resize temporaries.
        requested = getattr(store, "warm_rows", None)
        # A capped warm cache must also pass keep_expansion on the next
        # suffix. Leave an extra 250 MB for snapshots and cache growth.
        reserve = 6_750_000_000 if requested is not None else 6_000_000_000
        headroom = limit - mx.get_active_memory() - reserve
        growth = requested or 12
        if hasattr(store, "expert_average"):
            growth = store.expert_average - sum(initial) // len(banks)
        extra = min(growth, headroom // (row * len(banks)))
        if extra < 1:
            return
        target = tuple(capacities(sum(initial) // len(banks) + extra))
        learned = getattr(store, "learned_slots", None)
        if learned and sum(learned) == sum(target):
            target = learned
    if current == target:
        if learning:
            store.learned_slots = target
        return
    if any(bank._ahead for bank in banks):
        raise RuntimeError("DeepSeek resize with outstanding reads")
    resize_started = time.perf_counter()
    mx.synchronize()
    # Largest first on growth, smallest first on shrink. This keeps the
    # largest temporary copies away from the peak resident footprint.
    # A mixed reallocation must free capacity before growing any layer.
    changes = sorted(zip(banks, target),
                     key=lambda p: (p[1] >= p[0].capacity, -p[1] if decode else p[1]))
    for bank, size in changes:
        if bank.capacity != size:
            # A full slice of a compact prefix can alias the larger allocation
            # when no new slot was used (e.g. a cancelled decode). Materialize
            # those rows so the wide prompt really gets its memory back.
            compact = (size < bank.capacity and len(bank.slot_of) == size
                       and max(bank.slot_of.values()) < size)
            bank._resize(size)
            if compact:
                index = mx.arange(size, dtype=mx.int32)
                copies = [(getattr(bank.expert, proj), field,
                           mx.take(getattr(bank.expert, proj)[field], index, axis=0))
                          for proj, fields in bank._views.items() for field in fields]
                mx.eval(*(array for _, _, array in copies))
                for linear, field, array in copies:
                    setattr(linear, field, array)
                bank._views = bank._slot_views()
    mx.clear_cache()
    if learning:
        store.learned_slots = target
        moved = sum(max(0, b - a) for a, b in zip(current, target))
        log(f"V4.1 learned layout | moved {moved} slots")
    log(f"V4.1 resized to {sum(target)} slots | active MLX {mx.get_active_memory()/1e9:.2f} GB "
        f"| peak {mx.get_peak_memory()/1e9:.2f} GB | resize {time.perf_counter()-resize_started:.3f}s")


class IdleResidency:
    """Briefly keep Metal active between adjacent editor calls on the serving thread."""

    def __init__(self, seconds):
        if not seconds.isdecimal() or not 0 <= int(seconds) <= 120:
            raise ValueError("BADGER_DEEPSEEK_WARM_SECONDS must be 0..120")
        self.seconds = int(seconds)
        self.until = self.last = 0.0

    def arm(self, now):
        self.last = now
        self.until = now + self.seconds

    def poll(self, mx, now, log):
        # Do not wake a machine that slept, or rewire weights after a long
        # pause. Only an actual generation can extend the deadline.
        if now >= self.until or now - self.last > 1.75:
            self.until = 0.0
            return
        if now - self.last < 0.8:
            return
        self.last = now
        try:
            # No sampling, KV updates, model inputs or expert reads. Dispatch
            # on the serial server loop so it cannot race a request.
            mx.eval(mx.arange(32, stream=mx.gpu))
        except RuntimeError as exc:
            self.until = self.seconds = 0
            log(f"V4.1 disabled idle residency after Metal error {exc}")
