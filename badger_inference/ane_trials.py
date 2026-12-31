"""Opt-in Flash Next experiments. No inference server or user chat data needed."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from .ane import compile_network


def train_draft(tokenizer, min_probability=0):
    """Train a four-token-context neural language model on local Python code."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    root = Path(__file__).parent
    files = sorted(p for p in root.rglob("*.py") if not p.name.startswith("ane"))
    seq = tokenizer.encode("\n".join(p.read_text() for p in files), add_special_tokens=False)
    vocab = [t for t, _ in Counter(seq).most_common(2048)]
    index = {t: i for i, t in enumerate(vocab)}
    encoded = np.array([index.get(t, len(index)) for t in seq], dtype=np.int32)
    windows = np.lib.stride_tricks.sliding_window_view(encoded, 5)
    windows = windows[windows[:, -1] < len(index)]
    mx.random.seed(13)
    net = nn.Sequential(nn.Embedding(len(index) + 1, 64), lambda x: x.reshape(-1, 256),
                        nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, len(index)))
    optimizer = optim.AdamW(learning_rate=0.003)

    def loss(model, batch):
        return nn.losses.cross_entropy(model(batch[:, :-1]), batch[:, -1]).mean()

    grad = nn.value_and_grad(net, loss)
    rng = np.random.default_rng(13)
    for _ in range(5):
        rng.shuffle(windows)
        for i in range(0, len(windows), 512):
            _, gradients = grad(net, mx.array(windows[i:i + 512]))
            optimizer.update(net, gradients)
            mx.eval(net.parameters(), optimizer.state)
    embedding = np.array(net.layers[0].weight)
    layers = [(np.array(net.layers[i].weight), np.array(net.layers[i].bias)) for i in (2, 4)]

    def forward(mb, x):
        for i, (weight, bias) in enumerate(layers):
            x = mb.conv(x=x, weight=weight[:, :, None, None], bias=bias)
            if i == 0:
                x = mb.relu(x=x)
        return x

    predict = compile_network(256, 256, forward)
    candidates = np.arange(256)

    def draft(history):
        # The 256 rows represent alternative last tokens. If the GPU corrects
        # the proposal to one of them, its next proposal is already available.
        prefix = [index.get(t, len(index)) for t in history[-3:]]
        contexts = np.empty((256, 4), np.int32)
        contexts[:, :3] = prefix
        contexts[:, 3] = candidates
        scores = predict(embedding[contexts].reshape(256, -1))
        best = scores.argmax(axis=1)
        if min_probability:
            # Only propose when the small model has a clear preference.
            weights = np.exp(scores - scores.max(axis=1, keepdims=True))
            selected = np.flatnonzero(weights.sum(axis=1) * min_probability <= 1)
        else:
            selected = candidates
        return {vocab[i]: vocab[int(best[i])] for i in selected}

    def exact(history):
        context = [index.get(t, len(index)) for t in history[-4:]]
        x = embedding[context].reshape(1, -1)
        return vocab[int(predict(np.repeat(x, 256, axis=0))[0].argmax())]

    return exact, draft


def verify(proposed, greedy):
    """Commit the seed and consecutive matches. Emit one target correction or bonus."""
    if len(greedy) != len(proposed) + 1:
        raise ValueError("Expected one target prediction per input")
    for i, (a, b) in enumerate(zip(proposed, greedy)):
        if a != b:
            return greedy[:i + 1]
    return greedy


def decode(target, prompt, limit, stops, draft=None, routes=None, ahead_only=False):
    stats = {}
    tokens = generate(target, prompt, limit, stops, stats, draft, routes, ahead_only)
    return list(tokens), stats


def generate(target, prompt, limit, stops, stats, draft=None, routes=None, ahead_only=True,
             chunk=512, pulse=None):
    """Single-sequence greedy target, optionally verifying background draft tokens."""
    import mlx.core as mx

    cache = target.make_cache()
    for offset in range(0, len(prompt), chunk):
        if pulse:
            pulse()
        logits = target(mx.array([prompt[offset:offset + chunk]]), cache=cache)
        mx.eval(logits)
    seed = mx.argmax(logits[0, -1]).item()
    output = [seed]
    accepted = proposed = rounds = reused = 0
    ahead = {}
    pager = getattr(target, "pager", None)
    if pager:
        pager.begin()
    if routes:
        routes.attach()
    start = perf_counter()
    try:
        yield seed
        with ThreadPoolExecutor(max_workers=1) as pool:
            while len(output) < limit and output[-1] not in stops:
                rounds += 1
                history = (prompt[-4:] + output[-4:])[-4:]
                room = len(output) + 1 < limit
                guess = []
                if draft and room:
                    if history[-1] in ahead:
                        guess = [ahead[history[-1]]]
                        reused += 1
                    elif not ahead_only:
                        guess = [draft[0](history)]
                future = pool.submit(draft[1], history) if draft and room else None
                if guess:
                    inputs = mx.array([[output[-1], *guess]])
                    _, _, transaction, scores = target.language.speculative_verify_logits(
                        inputs, cache, lambda logits: mx.argmax(logits, axis=-1))
                    with transaction:
                        emitted = verify(guess, scores.reshape(-1).tolist())
                        transaction.commit(len(emitted))
                    proposed += 1
                    accepted += len(emitted) - 1
                else:
                    scores = target(mx.array([[output[-1]]]), cache=cache)
                    emitted = [mx.argmax(scores[0, -1]).item()]
                try:
                    candidates = future.result() if future else {}
                except Exception:
                    if not pager:
                        raise
                    draft = None
                    candidates = {}
                    stats["draft_failed"] = True
                ahead = candidates if len(emitted) == 1 else {}
                for token in emitted:
                    output.append(token)
                    yield token
                    if token in stops:
                        break
    finally:
        if routes:
            routes.restore()
        if pager:
            stats.update(pager.finish())
        stats.update(seconds=round(perf_counter() - start, 4), rounds=rounds,
                     accepted=accepted, proposed=proposed, reused=reused)


class RouteTrial:
    """Observe next-layer routing without replacing a target decision or reading SSD."""
    def __init__(self, target, gap=1, layers=(4, 20, 36)):
        import mlx.core as mx

        self.gap = gap
        self.layers = target.model.layers
        self.predictors = {}
        self.samples = []
        self.saved = {}
        for i in layers:
            weight = np.array(self.layers[i + gap].mlp.gate.weight.astype(mx.float32))
            self.predictors[i] = compile_network(
                weight.shape[1], 256,
                lambda mb, x: mb.conv(x=x, weight=weight[:, :, None, None]),
            )
            self.predictors[i](np.zeros((256, weight.shape[1]), dtype=np.float32))

    @staticmethod
    def forecast(fn, x):
        # Core ML prefers CPU for a single row on this Mac.
        scores = fn(np.repeat(x, 256, axis=0))[0]
        return set(np.argpartition(scores, -10)[-10:]), perf_counter()

    def attach(self):
        import mlx.core as mx
        from mlx_vlm.models.qwen4_exp.language import Qwen4ExpBatchInvariantForward

        self.pool = ThreadPoolExecutor(max_workers=1)
        pending = {}
        verifier = Qwen4ExpBatchInvariantForward()
        trial = self

        class Observe:
            def __init__(self, i, original):
                self.i = i
                self.original = original

            def __call__(self, x, indices):
                i = self.i
                if i - trial.gap in pending:
                    start, future, previous = pending.pop(i - trial.gap)
                    trial.samples.append((i, start, perf_counter(), future, previous, indices))
                # Preserve the singleton target's invariant switch kernel.
                out = verifier._switch_glu(self.original, x, indices)
                if i in trial.predictors:
                    mx.async_eval(x, out)
                    start = perf_counter()
                    row = np.array(x.reshape(1, -1).astype(mx.float32))
                    future = trial.pool.submit(trial.forecast, trial.predictors[i], row)
                    pending[i] = start, future, indices
                return out

        for i in self.predictors:
            for j in (i, i + self.gap):
                block = self.layers[j].mlp
                self.saved[j] = block.switch_mlp
                block.switch_mlp = Observe(j, block.switch_mlp)

    def restore(self):
        for i, original in self.saved.items():
            self.layers[i].mlp.switch_mlp = original
        self.saved.clear()
        self.pool.shutdown()

    def report(self):
        hits = repeats = ready = prior_hits = prior_count = timely_hits = 0
        prior = {}
        elapsed = []
        leads = []
        new_hits = new_count = 0
        for layer, start, deadline, future, old, actual in self.samples:
            predicted, end = future.result()
            truth = set(actual.reshape(-1).tolist())
            hits += len(predicted & truth)
            repeats += len(set(old.reshape(-1).tolist()) & truth)
            if layer in prior:
                prior_hits += len(prior[layer] & truth)
                prior_count += len(truth)
                new = truth - prior[layer]
                new_count += len(new)
                if end <= deadline:
                    new_hits += len(new & predicted)
            prior[layer] = truth
            ready += end <= deadline
            if end <= deadline:
                timely_hits += len(predicted & truth)
            elapsed.append(1000 * (end - start))
            leads.append(1000 * (deadline - end))
        n = len(self.samples)
        if not n:
            raise RuntimeError("The installed model bypassed the routing hooks")
        return dict(gates=n, matches=hits, possible=10*n, previous_matches=repeats,
                    prior_token_hits=prior_hits, prior_count=prior_count,
                    ready=ready, timely_hits=timely_hits, new_hits=new_hits, new_count=new_count,
                    median_lead_ms=round(float(np.median(leads)), 3),
                    median_ms=round(float(np.median(elapsed)), 3))


def shared_trial(target, prompt, log, count=8):
    import mlx.core as mx

    from .ane import install

    blocks = [layer.mlp for layer in target.model.layers[:count]]
    original = [(b.shared_expert, b.switch_mlp) for b in blocks]
    results = {}
    first = None
    try:
        install(target, count, mx, log)
        compiled = [(b.shared_expert, b.switch_mlp) for b in blocks]
        available = sum(a is not b for (a, _), (b, _) in zip(compiled, original))
        if available < count:
            raise RuntimeError(f"Only {available} of {count} requested layers compiled")
        for size in (0, 1, 4, count, count, 4, 1, 0):
            for block, pair in zip(blocks, compiled[:size] + original[size:]):
                block.shared_expert, block.switch_mlp = pair
            for repeat in range(3):
                cache = target.make_cache()
                start = perf_counter()
                for i in range(0, len(prompt), 512):
                    logits = target(mx.array([prompt[i:i + 512]]), cache=cache)
                    mx.eval(logits)
                token = mx.argmax(logits[0, -1]).item()
                elapsed = perf_counter() - start
                if first is None:
                    first = token
                if any(pair[0].predict is None for pair in compiled):
                    raise RuntimeError("Core ML fallback during measurement")
                if repeat:
                    results.setdefault(size, []).append((round(elapsed*1000, 2), token == first))
            log("shared", size, results[size])
    finally:
        for block, pair in zip(blocks, original):
            block.shared_expert, block.switch_mlp = pair
    return results


def run(store, alias, profile, trial):
    import json

    from transformers import AutoTokenizer

    from .adapters.flash_mlx import load
    from .adapters.qwen import prepare
    from .engine import log
    from .planning import choose

    if trial == "ssd":
        if store.family != "qwen4_exp":
            raise ValueError("SSD trials require Flash Next")
        return ssd_trial(store, alias, profile)
    if store.family != "qwen4_exp" or store.cfg["quantization"]["bits"] != 4:
        raise ValueError("ANE trials require a full Flash Next Q4 checkpoint")
    # Reserve room for compiled projections, training and target verification.
    store.ane_layers = 8
    plan = choose(store, profile, "auto", profile["ram_gb"])
    target = load(store, alias, plan, False)
    tokenizer = AutoTokenizer.from_pretrained(str(store.root), local_files_only=True)
    stops = set(store.cfg["eos_token_id"])

    def prompt(text):
        return prepare(tokenizer, dict(messages=[dict(role="user", content=text)]), flash=True)[0]

    def report(name, **stats):
        print(json.dumps(dict(trial=name, **stats)), flush=True)

    if trial in ("all", "draft", "routes"):
        ids = prompt("Write a Python function for binary search with type hints. Return only Python code.")
        ref, _ = decode(target, ids, 64, stops)
        if trial in ("all", "draft"):
            draft = train_draft(tokenizer)
            decode(target, ids, 8, stops, draft)
            for mode in ("greedy", "always", "ahead", "ahead", "always", "greedy"):
                output, stats = decode(target, ids, 64, stops,
                                       draft if mode != "greedy" else None,
                                       ahead_only=mode == "ahead")
                report(mode, match=output == ref, tokens=len(output), **stats)
                if output != ref:
                    raise ValueError("Draft trial diverged from greedy tokens")
        if trial in ("all", "routes"):
            for gap in (1, 2, 3, 4, 8):
                probe = RouteTrial(target, gap)
                output, stats = decode(target, ids, 64, stops, routes=probe)
                report("routes", gap=gap, match=output == ref, **stats, **probe.report())
                if output != ref:
                    raise ValueError("Route trial diverged from greedy tokens")
    if trial in ("all", "shared"):
        ids = prompt("Ignore the padding. " + "pad " * 1030 + "Answer only with the capital of France.")
        for layers, data in shared_trial(target, ids, log).items():
            report("shared", layers=layers, prompt=len(ids), times_ms=[v for v, _ in data],
                   first_token_match=all(ok for _, ok in data))


def ssd_trial(store, alias, profile):
    """Same weights, same initial LRU, same target code for all configurations."""
    import json

    from transformers import AutoTokenizer

    from .adapters.flash_mlx import load
    from .adapters.qwen import prepare
    from .planning import choose

    store.flash_ssd = True
    store.ane_prefetch = 0
    plan = choose(store, profile, "auto", profile["ram_gb"])
    store.ssd_slots = 64
    target = load(store, alias, plan, False)
    tokenizer = AutoTokenizer.from_pretrained(str(store.root), local_files_only=True)
    text = "Write a Python function for binary search with type hints. Return only Python code."
    ids = prepare(tokenizer, dict(messages=[dict(role="user", content=text)]), flash=True)[0]
    stops = set(store.cfg["eos_token_id"])
    draft = train_draft(tokenizer, min_probability=0.5)
    pager = target.pager
    pager.configure(4)
    decode(target, ids, 4, stops, draft, ahead_only=True)
    reference = None
    for gap, drafting in [(0, False), (4, False), (6, False), (8, False),
                          (6, True), (0, False)]:
        for page in pager.pages:
            page.slots.cache.clear()
        pager.configure(gap)
        output, stats = decode(target, ids, 24, stops, draft if drafting else None, ahead_only=True)
        if reference is None:
            reference = output
        print(json.dumps(dict(trial="ssd", gap=gap, draft=drafting, slots=store.ssd_slots,
                              row_bytes=store.layouts[store.prefixes[0]][3],
                              match=output == reference, tokens=len(output), **stats)), flush=True)
        if output != reference:
            raise ValueError("SSD trial diverged from demand-only greedy tokens")
