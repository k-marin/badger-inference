"""Text-only V4.1 baseline. No oMLX imports or checkpoint Python.

Keep immutable expert rows in a per-layer LRU. MLX graphs keep their own
references to evicted inputs. Evaluate each bounded group before moving on.
"""
import os
from collections import OrderedDict
from types import SimpleNamespace


class Bank:
    def __init__(self, store, prefix, capacity):
        self.store, self.prefix = store, prefix
        count, _, _, self.expert_bytes = store.layouts[prefix]
        if not 1 <= capacity <= count:
            raise ValueError("Invalid expert capacity")
        self.plan = SimpleNamespace(count=count)
        self.capacity = capacity
        self.slot_of = OrderedDict()
        self.hits = self.misses = 0

    def row(self, expert):
        if expert in self.slot_of:
            self.hits += 1
            self.slot_of.move_to_end(expert)
        else:
            if not 0 <= expert < self.plan.count:
                raise IndexError(expert)
            row = {part: {field: self.store.tensor(f"{self.prefix}.{part}.{field}", expert)
                          for field in ("weight", "scales")} for part in ("w1", "w2", "w3")}
            if len(self.slot_of) == self.capacity:
                self.slot_of.popitem(last=False)
            self.slot_of[expert] = row
            self.misses += 1
        return self.slot_of[expert]


class Engram:
    def __init__(self, store, prefix):
        self.tables = [store.index[prefix + leaf] for leaf in (".weight", ".scales")]

    def __call__(self, indices):
        import mlx.core as mx
        import numpy as np

        ids = indices.flatten().tolist()

        def read(desc, dtype):
            fd, offset, size, _, (count, width) = desc
            if size != count * width:
                raise ValueError("Invalid Engram geometry")
            parts = []
            for i in ids:
                if not 0 <= i < count:
                    raise IndexError(i)
                data = os.pread(fd, width, offset + i * width)
                if len(data) != width:
                    raise OSError("Short Engram read")
                parts.append(data)
            return mx.array(np.frombuffer(b"".join(parts), dtype).reshape(len(ids), -1))

        rows = mx.dequantize(read(self.tables[0], np.uint32), read(self.tables[1], np.uint8),
                             group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16)
        return rows.reshape(*indices.shape, -1)


class Routed:
    def __init__(self, bank, activation):
        self.bank, self.activation = bank, activation

    def prefill(self, flat, routes, scores):
        """Read each distinct prompt expert at most once per layer and batch."""
        import mlx.core as mx
        import numpy as np

        k = len(routes[0])
        experts = np.asarray(routes, np.int32).reshape(-1)
        # Process resident rows first, then cold rows by last use. Keep the
        # recent tail in the bank for the first autoregressive decode step.
        latest = {e: pos for pos, e in enumerate(experts.tolist())}
        ordered = sorted(latest, key=lambda i: (i not in self.bank.slot_of, latest[i]))
        outputs, order = [], []
        weights = scores.reshape(-1, 1, 1)
        for i in range(0, len(ordered), self.bank.width):
            chunk = ordered[i:i + self.bank.width]
            local = self.bank.reserve(chunk)
            pos = np.flatnonzero(np.isin(experts, chunk))
            slot = np.array([local[e] for e in experts[pos]], dtype=np.uint32)
            perm = np.argsort(slot, kind="stable")
            pos = pos[perm].astype(np.int32)
            order.append(pos)
            ids = mx.array(slot[perm])

            def project(part, values):
                packed, scales = self.bank.projections[part]
                return mx.gather_qmm(values, packed, scales, rhs_indices=ids, transpose=True,
                                     group_size=32, bits=4, mode="mxfp4")

            inputs = flat[mx.array(pos // k), None, :]
            hidden = self.activation(project("w3", inputs), project("w1", inputs), weights[mx.array(pos)])
            output = project("w2", hidden)
            mx.eval(output)
            outputs.append(output)
        restore = mx.array(np.argsort(np.concatenate(order)).astype(np.int32))
        return mx.concatenate(outputs, axis=0)[restore].reshape(*scores.shape, flat.shape[-1])

    def __call__(self, x, indices, scores):
        import mlx.core as mx
        import numpy as np

        k = indices.shape[-1]
        direct = hasattr(self.bank, "reserve")
        forecast = self.bank.predict(x) if direct else None
        if forecast:
            mx.eval(indices, forecast[1])
            forecast[0].schedule(forecast[1].flatten().tolist())
        routes = indices.reshape(-1, k).tolist()
        flat = x.reshape(-1, x.shape[-1])
        if direct and len(routes) > 16:
            return self.prefill(flat, routes, scores)
        weights = scores.reshape(-1, k, 1, 1)
        results = []
        start = 0
        while start < len(routes):
            local = {}
            end = start
            while (end < len(routes) and end - start < 16
                   and len(local.keys() | set(routes[end])) <= (self.bank.width if direct else self.bank.capacity)):
                for expert in routes[end]:
                    local.setdefault(expert, len(local))
                end += 1
            if end == start:
                raise ValueError("Insufficient expert slots for one token")
            if direct:
                local = self.bank.reserve(local)
            else:
                rows = [self.bank.row(i) for i in local]
            ids = mx.array([[local[i] for i in row] for row in routes[start:end]], mx.uint32)

            def project(part, values):
                if direct:
                    packed, scales = self.bank.projections[part]
                else:
                    packed, scales = [mx.array(np.stack([row[part][key] for row in rows]))
                                      for key in ("weight", "scales")]
                return mx.gather_qmm(values, packed, scales, rhs_indices=ids, transpose=True,
                                     group_size=32, bits=4, mode="mxfp4")

            inputs = flat[start:end, None, None, :]
            hidden = self.activation(project("w3", inputs), project("w1", inputs), weights[start:end])
            result = project("w2", hidden)
            mx.eval(result)
            results.append(result)
            start = end
        return mx.concatenate(results, axis=0).reshape(*indices.shape, x.shape[-1])


def mapped(key):
    key = key.removeprefix("language_model.")
    if key == "embed.weight":
        return "embed_tokens.weight"
    for part, name in (("w1", "gate"), ("w2", "down"), ("w3", "up")):
        key = key.replace(f".shared_experts.{part}.", f".shared_experts.{name}_proj.")
    return key


def load(store, alias, plan, live):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_vlm.models.deepseek_v41 import ModelConfig
    from mlx_vlm.models.deepseek_v41.language import LanguageModel
    from mlx_vlm.models.deepseek_v41.processing_deepseek_v41 import DeepseekV41Processor
    from transformers import PreTrainedTokenizerFast
    from .deepseek_v41 import Budget, RESERVE

    from .deepseek_native import Decoder, load_draft
    depth = getattr(store, "mtp_depth", 0)
    cfg = ModelConfig.from_dict(store.cfg)
    spec = store.cfg["omlx_deepseek_v41"]
    size = sum(layout[3] for layout in store.layouts.values())
    capacity = min(cfg.n_routed_experts, ((plan.usable - RESERVE) * 100 // 105 - store.base - (store.mtp_bytes if depth else 0)) // size)
    if capacity < cfg.num_experts_per_tok:
        raise MemoryError("Insufficient budget for one V4.1 route")
    mx.set_cache_limit(512 * 2**20)
    mx.set_wired_limit(min(plan.usable, mx.device_info()["max_recommended_working_set_size"]))
    # Reopened by Store on each model load. Limit filesystem cache pollution
    # to expert shards, leaving the small random Engram lookups cacheable.
    if os.getenv("BADGER_DEEPSEEK_NOCACHE", "1") == "1":
        import fcntl
        for fd in {desc[0] for key, desc in store.index.items() if ".ffn.experts." in key}:
            fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
    # Keep a transient group of packed rows within the scratch reserve even
    # for a large LRU. Never materialize an entire layer of routed experts.
    lm = LanguageModel(cfg)
    lm._engram_source = store.root
    from concurrent.futures import ThreadPoolExecutor
    from ..muse_io import load_reader
    from .deepseek_bank import MetalBank

    lookahead = int(os.environ.get("BADGER_DSPARK_PREFETCH", "0"))
    if not 0 <= lookahead <= cfg.num_experts_per_tok:
        raise ValueError("BADGER_DSPARK_PREFETCH must be between zero and top-k")
    reader = load_reader() if os.getenv("BADGER_NATIVE_ROWS", "1") == "1" else None
    pool = ThreadPoolExecutor(max_workers=1) if lookahead else None
    banks = []
    for layer, prefix in zip(lm.layers, store.prefixes, strict=True):
        bank = MetalBank(store, prefix, capacity, reader, pool, lookahead)
        if banks and lookahead:
            banks[-1].next_layer = (layer.ffn.gate, bank)
        banks.append(bank)
        layer.ffn.switch_mlp = Routed(bank, layer.ffn.switch_mlp.activation)
        if layer.engram is not None:
            layer.engram.embed = Engram(store, prefix.removesuffix(".ffn.experts") + ".engram.embed")

    quant = {
        mapped(path + ".weight").removesuffix(".weight"): dict(
            mode=q["mode"], bits=q["bits"], group_size=q.get("group_size", 32)
        )
        for path, q in spec["quantized_modules"].items()
    }
    nn.quantize(lm, class_predicate=lambda path, mod: quant.get(path, False))
    weights = []
    for key, desc in store.index.items():
        if not key.startswith("language_model.") or any(
                part in key for part in (".mtp.", ".ffn.experts.", ".engram.embed.")):
            continue
        name = mapped(key)
        value = mx.array(store.tensor(key))
        if desc[3] == "BF16":
            value = value.view(mx.bfloat16)
        if name == "head.weight" or name.endswith(".ffn.gate.weight"):
            value = value.astype(mx.float32)
        if name.endswith(".attn.wo_a.weight"):
            value = value.reshape(cfg.o_groups, cfg.o_lora_rank, -1)
        mx.eval(value)
        weights.append((name, value))
    lm.load_weights(weights, strict=True)
    lm.eval()
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(store.root), local_files_only=True)
    chat = DeepseekV41Processor(tokenizer, config=cfg)

    def close():
        if pool:
            pool.shutdown(wait=True)
        for bank in banks:
            bank.drain()
            bank.slot_of.clear()

    store.vendor = SimpleNamespace(_moe_offload_slots=banks, close=close)
    store.budget = Budget(store, alias, plan.gb, live)
    store.budget.tick(force=True)
    store.portable_v41 = True
    store.prefill_width = 0
    store.cache_system = False
    print(f"Portable V4.1 | {capacity} slots per layer | SSD Engram | MLX-VLM | prefetch {lookahead} | native reads {bool(reader)}")

    drafter = load_draft(store, cfg) if depth else None
    if drafter is not None:
        print(f"Standalone DSpark | {len(drafter.stages)} stages | depth {depth}")
    return Decoder(lm, drafter), chat
