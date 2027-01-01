"""Optional local Muse Glimmer proposals. Spark alone decides which tokens survive."""

import json
from pathlib import Path


def compatible(spark, glimmer):
    def vocab(root):
        t = json.loads((root / "tokenizer.json").read_text())
        return t["model"]["vocab"], {v["id"]: v["content"] for v in t["added_tokens"]}

    base, a = vocab(spark)
    other, b = vocab(glimmer)
    if base != other:
        raise ValueError("Muse draft base vocabulary mismatch")
    # In particular, the two models label some reserved IDs differently.
    return {i for i in a.keys() | b.keys() if a.get(i) != b.get(i)}


def load(root, spark, log):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.utils import load_model

    path = Path(root).expanduser()
    if json.loads((path / "config.json").read_text())["model_type"] != "muse_glimmer":
        raise ValueError("Expected a local Muse Glimmer checkpoint")
    excluded = compatible(spark, path)
    start = mx.get_active_memory()
    model, _ = load_model(path, lazy=True)
    # Evaluate the packed weights a layer at a time, freeing the BF16 source.
    nn.quantize(model, bits=4, group_size=64)
    for module in [model.model.embed_tokens, *model.layers, model.lm_head]:
        mx.eval(module.parameters())
    mx.eval(model.parameters())
    mx.clear_cache()
    log(f"Muse Glimmer Q4 draft {(mx.get_active_memory()-start)/1e9:.2f} GB")
    return model, excluded


class Assistant:
    """Bound prefill cost and keep speculative KV separate from the target cache."""

    def __init__(self, model, excluded):
        self.model = model
        self.excluded = excluded
        self.cache = None
        self.ids = []
        self.base = 0
        self.cooldown = 0
        self.hits = self.proposed = 0

    def propose(self, history, limit, stops):
        import mlx.core as mx
        from mlx_lm.models.cache import KVCache

        if limit <= 0:
            return []
        if self.cooldown:
            self.cooldown -= 1
            return []
        if not self.cache or len(history) - self.base > 1024:
            self.cache = [KVCache() for _ in self.model.layers]
            self.base = max(0, len(history) - 256)
            self.ids = []
        prompt = history[self.base:]
        if any(t in self.excluded for t in prompt):
            return []
        same = 0
        for a, b in zip(self.ids, prompt[:-1]):
            if a != b:
                break
            same += 1
        for c in self.cache:
            if c.offset > same:
                c.trim(c.offset - same)
            if c.offset != same:
                raise ValueError("Invalid Glimmer cache offset")
        self.ids = self.ids[:same]
        proposed = []
        todo = prompt[same:]
        for _ in range(min(limit, 4)):
            h = self.model.model(mx.array([todo]), cache=self.cache)
            self.ids.extend(todo)
            logits = self.model.lm_head(h[:, -1:, :]).astype(mx.float32)
            cap = self.model.args.final_logit_softcapping
            probs = mx.softmax(mx.tanh(logits * self.model.args.output_multiplier / cap) * cap)
            token = mx.argmax(probs).item()
            if token in stops or token in self.excluded or probs[0, 0, token].item() < .28:
                break
            proposed.append(token)
            todo = [token]
        if not proposed:
            self.cooldown = 2
        self.proposed += len(proposed)
        return proposed
