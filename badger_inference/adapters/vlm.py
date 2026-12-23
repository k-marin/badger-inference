"""Text-only bridges to trusted, installed MLX-VLM models."""


def text_index(family, index):
    result = {}
    for name, value in index.items():
        if family == "glm5_next":
            if name.startswith("vision_model."):
                continue
            name = name.removeprefix("language_model.")
            name = name.replace(".self_attn.forget_gate.", ".self_attn.").replace(
                ".self_attn.conv1d.", ".self_attn.qkv_conv.conv."
            )
        if name.startswith("mtp."):
            continue
        if name in result:
            raise ValueError(f"Ambiguous tensor {name}")
        result[name] = value
    return result


FUSIONS = {
    "gate_up_proj": ("gate_proj", "up_proj"),
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "fbg_a_proj": ("f_a_proj", "b_proj", "g_a_proj"),
    "qkv_a_proj": ("q_a_proj", "kv_a_proj_with_mqa"),
}


def sources(store, path):
    if store.family != "glm5_next":
        return [path]
    stem, _, name = path.rpartition(".")
    if path + ".weight" not in store.index and name in FUSIONS:
        return [stem + "." + part for part in FUSIONS[name]]
    return [path]


def quant_name(store, path):
    if store.family == "glm5_next":
        if (
            ".self_attn." in path
            and path.split(".")[-1] in ("f_a_proj", "f_b_proj")
            and "language_model." + path not in store.cfg["quantization"]
        ):
            path = path.replace(".self_attn.", ".self_attn.forget_gate.")
        return "language_model." + path
    return path


def build(module, store):
    if store.family == "glm5_next":
        config = module.TextConfig.from_dict(store.cfg["text_config"])
    else:
        config = module.ModelConfig.from_dict(store.cfg)
    return module.LanguageModel(config)


def fuse(model, weights):
    packed = model.sanitize({"language_model." + k: v for k, v in weights})
    return [(k.removeprefix("language_model."), v) for k, v in packed.items()]
