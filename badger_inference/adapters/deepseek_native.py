"""Standalone DeepSeek V4.1 DSpark stages and transactional target verification."""
import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.speculative.drafters.deepseek_v41_dspark.config import ModelConfig
from mlx_vlm.speculative.drafters.deepseek_v41_dspark.deepseek_v41_dspark import (
    DeepseekV41DsparkDraftModel,
)

from .deepseek_portable import mapped


def draft_key(key):
    stem = mapped(key.replace("language_model.mtp.", "stages.") + ".weight")
    for part, proj in (("w1", "gate"), ("w3", "up"), ("w2", "down")):
        stem = stem.replace(f".ffn.experts.{part}.", f".ffn.switch_mlp.{proj}_proj.")
    return stem.removesuffix(".weight")


def load_draft(store, cfg):
    prefix = "language_model.mtp."
    keys = [k for k in store.index if k.startswith(prefix)]
    stages = {int(k[len(prefix):].split(".")[0]) for k in keys}
    if not stages or stages != set(range(len(stages))):
        raise ValueError("Expected contiguous DSpark stages")
    model = DeepseekV41DsparkDraftModel(ModelConfig(
        text_config=cfg, n_mtp_layers=len(stages), markov_rank=cfg.dspark_markov_rank,
    ))
    quant = {
        draft_key(k): dict(mode=q["mode"], bits=q["bits"], group_size=q.get("group_size", 32))
        for k, q in store.cfg["omlx_deepseek_v41"]["quantized_modules"].items()
        if k.startswith(prefix)
    }
    nn.quantize(model, class_predicate=lambda path, mod: quant.get(path, False))
    raw = {}
    for key in keys:
        value = mx.array(store.tensor(key))
        if store.index[key][3] == "BF16":
            value = value.view(mx.bfloat16)
        name = key.removeprefix("language_model.")
        if ".ffn.experts." in name:
            name = draft_key(key)
        raw[name] = value
    weights = model.sanitize(raw)
    model.load_weights(list(weights.items()), strict=True)
    model.eval()
    mx.eval(model.parameters())
    return model


class Decoder:
    """One single-flight target. Draft caches are request-local."""

    def __init__(self, lm, drafter):
        self.lm = lm
        self._config = lm.config
        self.make_cache = lm.make_cache
        self.drafter = drafter.bind(lm) if drafter is not None else None
        self.transaction = None
        self.replays = 0

    def make_mtp_cache(self):
        return self.drafter.make_cache()

    def __call__(self, ids, cache, *, target_verify=False, return_dspark_hidden=False):
        if target_verify:
            # Speculation mutates window, compressor and Engram state. Keep the
            # original intact and publish the trial only after verification.
            source = cache[0]
            trial = type(source).from_state([mx.array(a) for a in source.state], source.meta_state)
            self.transaction = (source, trial, ids)
            cache = [trial]
        else:
            self.transaction = None
        layers = self._config.dspark_target_layer_ids if return_dspark_hidden else None
        output = self.lm(ids, cache=cache, capture_layer_ids=layers)
        if return_dspark_hidden:
            return output.logits, mx.concatenate(output.hidden_states, axis=-1)
        return output.logits

    def mtp_partial_rollback(self, cache, accepted, proposed):
        source, trial, ids = self.transaction
        self.transaction = None
        if (source is not cache[0] or not 0 <= accepted <= proposed
                or ids.shape[1] != proposed + 1 or trial.offset != source.offset + ids.shape[1]):
            return False
        expected = source.offset + accepted + 1
        if accepted == proposed:
            cache[0] = trial
        else:
            self.replays += 1
            self.lm(ids[:, :accepted + 1], cache=cache)
        return cache[0].offset == expected
