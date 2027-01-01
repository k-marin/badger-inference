"""Verified V4.1 speculation from prompt matches or the optional DSpark head."""

from collections import defaultdict, deque
from time import perf_counter


WIDTH = 5
MAX_DRAFT = 15


def index_prompt(source):
    # Bound search work on boilerplate such as repeated HTML tags.
    index = defaultdict(lambda: deque(maxlen=8))
    for end in range(WIDTH, len(source)):
        index[tuple(source[end-WIDTH:end])].append(end)
    return index


def propose(source, index, history, limit, stops):
    matches = index.get(tuple(history[-WIDTH:]))
    if not matches:
        return []

    def score(end):
        size = WIDTH
        while (size < min(32, end, len(history))
               and source[end-size-1] == history[-size-1]):
            size += 1
        return size

    start = max(matches, key=score)
    draft = []
    for token in source[start:start+limit]:
        if token in stops:
            break
        draft.append(token)
    return draft


def verify(mx, model, prefix, anchor, draft, neural=None):
    """Commit only the anchor and the longest matching prefix, even on rejection."""
    try:
        rows = mx.array([[anchor, *draft]])
        if neural is None:
            logits = model(rows, cache=prefix.kv, target_verify=True)
        else:
            logits, taps = model(rows, cache=prefix.kv, target_verify=bool(draft),
                                 return_dspark_hidden=True)
        predicted = mx.argmax(logits[0], axis=-1).tolist()
        if len(predicted) != len(draft) + 1:
            raise RuntimeError("Incomplete DeepSeek verification")
        count = next((i for i, token in enumerate(draft) if token != predicted[i]), len(draft))
        if draft and not model.mtp_partial_rollback(prefix.kv, count, len(draft)):
            raise RuntimeError("DeepSeek verification rollback failed")
        prefix.ids.extend([anchor, *draft[:count]])
        if neural is not None:
            neural.commit(taps, len(prefix.ids), count + 1)
        return count, predicted[count]
    except BaseException:
        prefix.reset()
        raise


def tokens(mx, model, prefix, scores, source, limit, depth, stops, log, *, neural=None):
    """The source is a slice of this request, never an answer cache."""
    if not 0 <= depth <= MAX_DRAFT or (not depth and neural is None):
        raise ValueError("DeepSeek lookup depth must be 1..15")
    index = index_prompt(source) if depth else {}
    history = []
    root = mx.argmax(scores).item()
    proposed = accepted = retry_at = 0
    schedule = getattr(neural, "schedule", None)
    try:
        while len(history) < limit and root not in stops:
            history.append(root)
            yield root
            room = limit - len(history)
            if not room:
                break
            draft = (propose(source, index, history, min(depth, room), stops)
                     if len(history) >= retry_at else [])
            if not draft and neural is None:
                root = mx.argmax(prefix.feed([root])).item()
                continue
            prefix.heartbeat()
            lookup = bool(draft)
            if schedule is not None and not lookup:
                started = perf_counter()
            if neural is not None:
                neural.append()
                if not lookup:
                    draft = neural.propose(root, room, stops)
            if getattr(neural, "predict", None):
                neural.predict(prefix.ids, root, draft)
            count, root = verify(mx, model, prefix, root, draft, neural)
            if lookup:
                proposed += len(draft)
                accepted += count
                if count < len(draft) // 2:
                    retry_at = len(history) + count + 16
            else:
                if schedule is not None:
                    schedule.observe(len(draft), count, root, perf_counter() - started)
                neural.proposed += len(draft)
                neural.accepted += count
            for token in draft[:count]:
                history.append(token)
                yield token
    finally:
        if proposed:
            log(f"V4.1 lookup | {accepted}/{proposed} draft tokens accepted")
        if neural is not None:
            log(f"V4.1 DSpark | {neural.accepted}/{neural.proposed} draft tokens accepted "
                f"in {neural.blocks} blocks")
        if schedule is not None and schedule.unit is not None:
            log("V4.1 DSpark rows/blocks/estimated ms | " + " ".join(
                f"{i+1}/{n}/{1000*schedule.cost(i):.1f}" for i, n in enumerate(schedule.visits)
                if n))
