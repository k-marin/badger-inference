"""Swift-only Jundot Flash Next Q4. Expert banks stay resident, PLE is mapped."""

PLE = "model.layers.1.ple.ple_embedding.ngram_embedding.shards."
# Mirror the request bounds in native/flash-next/main.swift. The checkpoint
# advertises a larger context than this worker accepts.
MAX_CONTEXT = 32768
MAX_OUTPUT = 8192


def profile_limits(cfg, output=None):
    text = cfg.get("text_config", cfg)
    window = min(text.get("max_position_embeddings") or MAX_CONTEXT, MAX_CONTEXT)
    if output is None:
        output = min(4096, window // 4)
    return window - output, output


def text_index(index):
    text = {}
    for key, span in index.items():
        if key.startswith(("language_model.", "mtp.")):
            name = key.removeprefix("language_model.")
            if name in text:
                raise ValueError(f"Duplicate Flash Next tensor {name}")
            text[name] = span
    return text, sum(v[2] for k, v in text.items() if k.startswith(PLE))


def validate(store):
    text = store.cfg["text_config"]
    expected = dict(
        hidden_size=2560,
        num_hidden_layers=48,
        num_experts=512,
        num_experts_per_tok=10,
        moe_intermediate_size=640,
        ngram_size=3,
        heads_per_ngram=8,
        ple_layer_ids=[2],
        mtp_num_hidden_layers=1,
        vocab_size=248320,
        ngram_vocab_size_base=20000000,
    )
    if (
        any(text.get(k) != v for k, v in expected.items())
        or store.cfg["quantization"].get("bits") != 4
        or store.cfg.get("eos_token_id") != [248046, 248044]
        or len(store.layouts) != 48
        or any(layout[:3] != (512, 2560, 640) for layout in store.layouts.values())
        or "mtp.fc_embedding.weight" not in store.index
    ):
        raise ValueError("Expected full Qwen3.8 Flash Next oQ4e with embedded MTP")
    for i in range(128):
        path = PLE + str(i)
        if store.quant(path) != {"group_size": 32, "bits": 4}:
            raise ValueError(f"Unsupported PLE packing at {path}")
        for part, dtype, width in (
            ("weight", "U32", 20),
            ("scales", "BF16", 5),
            ("biases", "BF16", 5),
        ):
            if store.index[path + "." + part][3:] != (dtype, (2500012, width)):
                raise ValueError(f"Invalid PLE {part} at {path}")


def choose_plan(store, profile, requested, gb, usable):
    from ..planning import GB, G, Plan

    if requested != "auto":
        raise ValueError("Use --mode auto for Swift Flash Next with mapped PLE")
    # Full KV plus QSA metadata and staging, with headroom for compiled graphs.
    kv = 4 * 2 * 256 * 12 * (profile["input"] + profile["output"])
    need = store.total - store.ple_bytes + kv + 12 * G
    if usable < need:
        raise MemoryError(
            f"Flash Next needs {need / GB:.2f} GB, usable {usable / GB:.2f} GB"
        )
    return Plan("flash-next", gb, need, need, usable, "resident experts and mapped PLE")
