"""Swift Flash Next Q4 resident or Q8 paged experts with mapped PLE."""

PLE = "model.layers.1.ple.ple_embedding.ngram_embedding.shards."
# Mirror the request bounds in native/flash-next/main.swift. The checkpoint
# advertises a larger context than this worker accepts.
MAX_CONTEXT = 131072
LEGACY_CONTEXT = 32768
WORKER_OUTPUT = 8192
MAX_OUTPUT = 32768
DEFAULT_OUTPUT = 16384


def profile_limits(cfg, output=None):
    text = cfg.get("text_config", cfg)
    window = min(text.get("max_position_embeddings") or LEGACY_CONTEXT, MAX_CONTEXT)
    if output is None:
        output = DEFAULT_OUTPUT if window >= 65536 else min(4096, window // 4)
    return window - output, output


def editor_input(limit, output=WORKER_OUTPUT):
    # The client estimates history and tools before we apply the native
    # template. Reserve formatting space on both 64K and 128K profiles.
    return limit - 8192 if limit + output >= 65536 else limit


def check_worker(ready, window, shards=0, slots=0):
    # A 64K worker remains usable for existing profiles within its limit.
    capacity = 65536 if window <= 65536 and ready.startswith("ready 65536 ") else MAX_CONTEXT
    if window > capacity:
        raise ValueError("Flash Next profile exceeds worker capacity")
    if slots:
        if ready != f"ready {capacity} {WORKER_OUTPUT} q8={slots}":
            raise ValueError("Q8 expert paging not confirmed. Rebuild the Flash Next worker.")
        return
    if shards:
        if ready != f"ready {capacity} {WORKER_OUTPUT} ple={shards}":
            raise ValueError("Flash Next preload not confirmed. Rebuild the Swift worker.")
        return
    # Older workers only say "ready". Sending one a longer request would
    # terminate the subprocess, so reject mismatched builds during startup.
    if ready == "ready" and window <= LEGACY_CONTEXT:
        return
    if ready != f"ready {capacity} {WORKER_OUTPUT}":
        raise ValueError("Rebuild the Flash Next worker with ./native/flash-next/build")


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
    bits = store.cfg.get("quantization", {}).get("bits")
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
        or bits not in (4, 8)
        or store.cfg.get("eos_token_id") != [248046, 248044]
        or len(store.layouts) != 48
        or any(layout[:3] != (512, 2560, 640) for layout in store.layouts.values())
        or "mtp.fc_embedding.weight" not in store.index
    ):
        raise ValueError("Expected full Qwen3.8 Flash Next oQ4e or oQ8e with embedded MTP")
    if bits == 8:
        for i in range(48):
            prefix = f"model.layers.{i}.mlp.switch_mlp."
            for proj in ("gate", "up", "down"):
                key = prefix + proj + "_proj"
                if (store.quant(key) != {"bits": 8, "group_size": 64}
                        or store.index[key + ".scales"][3] != "BF16"):
                    raise ValueError(f"Unsupported Q8 packing at {key}")
    for i in range(128):
        path = PLE + str(i)
        if store.quant(path) != {"group_size": 32, "bits": bits}:
            raise ValueError(f"Unsupported PLE packing at {path}")
        for part, dtype, width in (
            ("weight", "U32", bits * 5),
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
    shards = profile.get("ple_ram_shards", 0)
    if type(shards) is not int or not 0 <= shards <= 128:
        raise ValueError("Expected 0 to 128 resident PLE shards")
    store.ple_ram_shards = shards
    store.ple_ram_bytes = (store.ple_bytes // 128) * shards
    if store.cfg.get("quantization", {}).get("bits") == 8:
        if shards:
            raise ValueError("Q8 reserves RAM for routed experts. Use --ple-shards 0.")
        fixed = store.base - store.ple_bytes
        row = sum(v[3] for v in store.layouts.values())
        reserve = kv + 6 * G
        slots = min(512, (usable - fixed - reserve) // row)
        if slots < 64:
            raise MemoryError("Not enough memory for 64 Flash Next Q8 experts per layer")
        store.q8_slots = slots
        store.q8_offloaded = (512 - slots) * row
        need = fixed + slots * row + reserve
        return Plan("flash-next", gb, need, need, usable, f"{slots}/512 Q8 experts per layer and mapped PLE")
    need = store.total - store.ple_bytes + store.ple_ram_bytes + kv + 12 * G
    if usable < need:
        raise MemoryError(
            f"Flash Next needs {need / GB:.2f} GB, usable {usable / GB:.2f} GB"
        )
    return Plan("flash-next", gb, need, need, usable, "resident experts and mapped PLE")
