"""Swift Flash Next Q4 resident or Q8 paged experts with mapped PLE."""

import os
from pathlib import Path

DEFAULT_DFLASH2 = Path("~/.cache/badger-inference/flash-next-dflash2")
PLE = "model.layers.1.ple.ple_embedding.ngram_embedding.shards."
# Mirror the request bounds in native/flash-next/main.swift. The checkpoint
# advertises a larger context than this worker accepts.
MAX_CONTEXT = 131072
LEGACY_CONTEXT = 32768
WORKER_OUTPUT = 8192
MAX_OUTPUT = 32768
DEFAULT_OUTPUT = 16384
# The worker retains the original projections for prefill and short blocks.
# Each packed group has 64 Q8 weights and an FP16 scale and bias.
TILED_INPUT_BYTES = (36 * 16480 + 12 * 13952) * (2560 // 64) * 68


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


def dflash2_weights(directory):
    import hashlib
    import os

    if os.getenv("BADGER_FLASH_FAST") == "1":
        raise ValueError("DFlash2 requires full target verification")
    path = directory.expanduser().resolve() / "model.safetensors"
    if not path.is_file():
        raise ValueError(f"Missing DFlash2 weights at {path}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != "d6723f2a359eaf33ec0c95f22ae8edda896774020c552296a85e1913b4d3186f":
        raise ValueError("Expected incoai/Qwen3.8-Flash-Next-DFlash2 revision 99c1a314")
    return path


def check_worker(ready, window, shards=0, slots=0, dflash2=False):
    if dflash2:
        if not ready.endswith(" dflash2") or slots:
            raise ValueError("DFlash2 not confirmed. Rebuild with ./native/flash-next/build")
        ready = ready.removesuffix(" dflash2")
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

    lanes = getattr(store, "concurrency", 1)
    ane = getattr(store, "ane_layers", 0)
    mlx = lanes > 1 or ane > 0
    paged = getattr(store, "flash_ssd", False)
    if paged and requested not in ("auto", "hybrid"):
        raise ValueError("Flash Next SSD mode requires auto or hybrid")
    if not paged and requested != "auto" and not (mlx and requested == "resident"):
        raise ValueError("Use --mode auto for Swift Flash Next with mapped PLE")
    # Full KV plus QSA metadata and staging, with headroom for compiled graphs.
    kv = 4 * 2 * 256 * 12 * (profile["input"] + profile["output"])
    shards = profile.get("ple_ram_shards", 0)
    if type(shards) is not int or not 0 <= shards <= 128:
        raise ValueError("Expected 0 to 128 resident PLE shards")
    store.ple_ram_shards = shards
    store.ple_ram_bytes = (store.ple_bytes // 128) * shards
    store.tiled_input_bytes = 0
    if paged:
        if shards or mlx:
            raise ValueError("Flash Next SSD requires one request with mapped PLE and no ANE shared layers")
        mtp = sum(v[2] for k, v in store.index.items() if k.startswith("mtp."))
        fixed = store.base - store.ple_bytes - mtp
        # One transient prefill bank, compiled gates, isolated reads and MLX workspace.
        reserve = fixed + kv + 14 * G
        row = sum(v[3] for v in store.layouts.values())
        store.ssd_slots = min(512, (usable - reserve) // row)
        if store.ssd_slots < 64:
            raise MemoryError(f"Flash Next SSD needs {(reserve + 64*row)/GB:.2f} GB for 64 slots")
        need = reserve + store.ssd_slots * row
        return Plan("flash-ssd", gb, need, need, usable, "MLX expert paging and mapped PLE")
    if mlx:
        if store.cfg["quantization"]["bits"] != 4 or shards:
            raise ValueError("Flash Next MLX requires Q4 and zero preloaded PLE shards")
        mtp = sum(v[2] for k, v in store.index.items() if k.startswith("mtp."))
        need = store.total - store.ple_bytes - mtp + lanes * kv + 12 * G
        need += (lanes - 1) * (G // 2)
        if ane:
            need += 2 * G + ane * 32 * 2**20
        if usable < need:
            raise MemoryError(f"Flash Next MLX needs {need / GB:.2f} GB, usable {usable / GB:.2f} GB. "
                              "Reduce concurrency or context, or increase the RAM target.")
        return Plan("flash-mlx", gb, need, need, usable, "MLX Q4 target and mapped PLE")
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
    settings = getattr(store, "flash_env", os.environ)
    if (settings.get("BADGER_TILED_INPUTS") == "1" and getattr(store, "dflash2", None)
            and "BADGER_FLASH_M5_HEADS" in getattr(store, "flash_kernels", ())):
        store.tiled_input_bytes = TILED_INPUT_BYTES
        need += store.tiled_input_bytes
    if settings.get("BADGER_TILED_HEAD") == "1" and set(getattr(store, "flash_kernels", ())).intersection(
        {"BADGER_FLASH_M5_HEADS", "BADGER_FLASH_M5"}
    ):
        # The original head remains available for prefill. Each 32x64 tile
        # stores 128 uint4 weight vectors and eight uint4 metadata vectors.
        need += (248320 // 32) * (2560 // 64) * 136 * 16
    if usable < need:
        raise MemoryError(
            f"Flash Next needs {need / GB:.2f} GB, usable {usable / GB:.2f} GB"
        )
    return Plan("flash-next", gb, need, need, usable, "resident experts and mapped PLE")
