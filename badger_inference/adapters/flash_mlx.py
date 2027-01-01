"""Mapped PLE for Flash Next and Qwen4-35B text inference."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .flash_next import PLE


def manifest(store):
    files = {f.fileno(): name for name, f in store.files.items()}
    shards = []
    start = 0
    for i in range(128):
        entry = dict(row_start=start)
        for suffix in ("weight", "scales", "biases"):
            fd, offset, _, dtype, shape = store.index[f"{PLE}{i}.{suffix}"]
            entry[suffix] = dict(file=files[fd], offset=offset, dtype=dtype, shape=shape)
        entry["row_count"] = entry["weight"]["shape"][0]
        start += entry["row_count"]
        shards.append(entry)
    width = 128 if getattr(store, "family", None) == "qwen4_moe" else 160
    return dict(version=2, source_root=str(store.root), row_width=width, shards=shards,
                quantization=dict(bits=4, group_size=32, mode="affine"))


def build(store):
    import mlx.nn as nn
    if store.family == "qwen4_moe":
        from mlx_vlm.models.qwen4_moe.config import ModelConfig
    else:
        from mlx_vlm.models.qwen4_exp.config import ModelConfig
    from mlx_vlm.models.qwen4_exp.language import LanguageModel

    cfg = ModelConfig.from_dict(store.cfg)
    paged = getattr(store, "flash_ssd", False)
    if paged and store.cfg["quantization"]["bits"] == 8:
        from .flash_ssd import MappedEmbedding

        cfg.text_config.ple_storage = None
        model = LanguageModel(cfg.text_config, cfg)
        model.model.layers[1].ple.ple_embedding.ngram_embedding = MappedEmbedding(store)
    else:
        model = mapped_q4(store, cfg, LanguageModel)
    if paged:
        for layer in model.model.layers:
            layer.mlp.switch_mlp = None

    def quant(path, layer):
        if path + ".scales" in store.index:
            return store.quant(path)
        return False

    nn.quantize(model, class_predicate=quant)
    return model


def mapped_q4(store, cfg, language_model):
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "ple.json"
        path.write_text(json.dumps(manifest(store)))
        cfg.text_config.ple_storage = {"manifest": str(path)}
        return language_model(cfg.text_config, cfg)


def load(store, alias, plan, live):
    import mlx.core as mx
    import psutil

    from ..budget import ResidentBudget
    from ..engine import array, log

    if psutil.virtual_memory().available < plan.resident:
        raise MemoryError("Available RAM dropped since planning. Free memory before retrying.")
    mx.set_cache_limit(512 * 1024**2)
    mx.set_wired_limit(min(plan.resident, mx.device_info()["max_recommended_working_set_size"]))
    # The external PLE reader applies the affine row scales only.
    scale = PLE.removesuffix("shards.") + "weight_scale"
    if scale in store.index and array(store.tensor(scale)).item() != 1:
        raise ValueError("Flash Next MLX requires a unit PLE weight scale")
    model = build(store)
    paged = getattr(store, "flash_ssd", False)
    weights = [
        (k, array(store.tensor(k))) for k in store.index
        if not k.startswith(("mtp.", PLE)) and k != scale
        and not (paged and ".switch_mlp." in k)
    ]
    model.load_weights(weights, strict=True)
    model.eval()
    mx.eval(model.parameters())
    size = sum(w.nbytes for _, w in weights)
    target = Target(model)
    target.keep_anchor = store.family == "qwen4_moe" and plan.gb >= 48
    target.key_limit = 2 if plan.gb >= 64 else 1
    depth = getattr(store, "mtp_depth", 0)
    draft_path = getattr(store, "qwen4_dflash", None)
    if store.family == "qwen4_moe" and (depth or draft_path):
        target.native_fast = getattr(store, "native_fast", False)
        target.agent_resume = target.native_fast and plan.gb >= 64
        if draft_path:
            from . import qwen4_dflash
            target.dflash, extra = qwen4_dflash.load(draft_path)
            target.dflash.embed_tokens = model.model.embed_tokens
            target.dflash.lm_head = model.lm_head
            target.adaptive_rows = getattr(store, "adaptive_rows", True)
        else:
            from .qwen4_moe import load_draft
            target.draft, extra = load_draft(store, model, depth)
        size += extra
    store.budget = ResidentBudget(alias, plan.gb, size, live)
    if paged:
        store.budget.mode = "flash-ssd"
        store.budget.flash_settings = dict(slots=store.ssd_slots, gap=store.ane_prefetch,
                                           draft=getattr(store, "ane_draft", False))
    store.budget.tick()
    draft_label = "Badger DFlash2" if draft_path else f"MTP depth {depth}"
    log(f"{store.family} MLX target {size / 1e9:.2f} GB, PLE mapped, {draft_label}")
    if paged:
        from .flash_ssd import Pager
        target.pager = Pager(store, model)
        target.pager.configure(store.ane_prefetch)
    return target


class Target:
    def __init__(self, language):
        self.language = language
        self.model = language.model

    def make_cache(self):
        return self.language.make_cache()

    def __call__(self, inputs, cache):
        # Text-only positions must follow each sequence as other lanes leave.
        import mlx.core as mx

        offset = cache[self.model.fa_idx].offset
        positions = mx.array(offset).reshape(-1, 1) + mx.arange(inputs.shape[1])
        positions = mx.broadcast_to(positions[None], (3, *inputs.shape))
        return self.language(inputs, cache=cache, position_ids=positions, logits_to_keep=1).logits
