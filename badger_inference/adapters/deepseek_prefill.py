"""Badger prefill policy for the oMLX DeepSeek V4.1 text tower."""

import os
import threading
import time
from contextlib import contextmanager


def width(usable, configured):
    """Keep the configured reference width for small budgets and explicit small batches."""
    cap = configured
    if configured == 512 and usable >= 64 * 10**9:
        cap = 8192 if usable >= 100 * 10**9 else 4096
        if usable >= 105 * 10**9:
            cap = 22528
    value = int(os.getenv("BADGER_DEEPSEEK_BATCH", str(cap)))
    maximum = 22528 if usable >= 105 * 10**9 else 8192
    if not 1 <= value <= maximum:
        raise ValueError(f"BADGER_DEEPSEEK_BATCH must be 1..{maximum}")
    return value


def spans(length, limit):
    """Balance long prompts so a tiny last chunk cannot force an extra decoder pass."""
    count = (length + limit - 1) // limit
    if count <= 1 or limit <= 512:
        step = limit
    else:
        step = min(limit, ((length + count * 128 - 1) // (count * 128)) * 128)
    return [(i, min(length, i + step)) for i in range(0, length, step)]


@contextmanager
def keepalive(pulse):
    # During wide prefill there is no content streaming and the main thread
    # can be blocked inside a layer for many seconds. Join before sending text.
    if not pulse:
        yield
        return
    stop = threading.Event()
    errors = []

    def beat():
        while not stop.wait(5):
            try:
                pulse()
            except OSError as exc:
                errors.append(exc)
                return

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    try:
        yield errors
    finally:
        stop.set()
        thread.join()
    if errors:
        raise errors[0]


def run(model, kv, ids, store, log, *, capture=False):
    import mlx.core as mx
    from omlx.patches.deepseek_v41.head import project_logits

    from .deepseek_cache import adjust, keep_expansion, protect_decode
    from .deepseek_prompt import temporary_slots

    started = time.monotonic()
    old = store.reads
    chunks = spans(len(ids), store.prefill_width)
    ced = model._config.ced_prefill
    mx.reset_peak_memory()
    if not keep_expansion(mx, store, len(ids)):
        adjust(mx, store, log, decode=False)
    with (keepalive(getattr(store, "pulse", None)) as errors,
          protect_decode(store), temporary_slots(mx, model, store, len(ids))):
        for i, (a, b) in enumerate(chunks):
            if errors:
                raise errors[0]
            start = time.monotonic()
            store.budget.phase = f"prompt {a + 1}-{b} of {len(ids)}"
            store.budget.tick(force=True)
            c = chunks[i + 1][1] if i + 1 < len(chunks) else b
            current = ids[a:b]
            if len(chunks) > 1:
                model.prefetch_engram([ids[b:c]], [current], cache=kv)
            # No intermediate vocabulary matrices. Compute just the logits
            # consumed by greedy decode, using the installed model's own head.
            options = dict(cache=kv, skip_logits=True, _ced_prefill=ced, next_prefill_tokens=c-b)
            if capture and c == b:
                # Same bounded CED capture as the installed DSpark priming path.
                # Do not demand full hidden states from skipped decoder layers.
                h, taps = model._forward(mx.array([current]), return_dspark_hidden=True,
                                         _dspark_prime=True, **options)
                if taps is None or not taps.shape[1]:
                    raise RuntimeError("Missing DSpark context")
                taps = mx.contiguous(taps[:, -model._config.window_size:])
            else:
                h = model(mx.array([current]), **options)
            if c == b:
                scores = project_logits(h[:, -1:, :], model.head.weight)[0, 0]
                if capture:
                    mx.eval(scores, taps)
                else:
                    mx.eval(scores)
            else:
                # Some cache-only CED passes return a placeholder tensor.
                # Materialize the entire state before the following batch.
                mx.eval(*[v for layer in kv for v in layer.cache if v is not None])
            log(f"V4.1 prefill {a + 1}-{b}/{len(ids)} in {time.monotonic()-start:.2f}s")
    if capture:
        adjust(mx, store, log, decode=True)
    store.budget.tick(force=True)
    dt = time.monotonic() - started
    log(f"V4.1 prompt {len(ids)} tokens in {dt:.2f}s | {len(ids)/dt:.1f} t/s | "
        f"{store.reads-old} reads | peak MLX {mx.get_peak_memory()/1e9:.2f} GB")
    return (scores, taps) if capture else scores
