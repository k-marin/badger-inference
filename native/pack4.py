"""Create a separate 4-bit Qwen3-Coder-Next checkpoint, preserving 8-bit routers."""

import json
import shutil
import sys
from pathlib import Path

import mlx.core as mx

src, dst = map(Path, sys.argv[1:])
cfg = json.loads((src / "config.json").read_text())
q = cfg["quantization"]
assert (
    cfg["model_type"] == "qwen3_next"
    and q["bits"] == 8
    and q["group_size"] == 64
    and q["mode"] == "affine"
)
idx = json.loads((src / "model.safetensors.index.json").read_text())
weights = idx["weight_map"]
dst.mkdir(parents=True, exist_ok=False)
total = 0
mx.set_cache_limit(256 * 1024**2)
for shard in sorted(set(weights.values())):
    if Path(shard).name != shard or not shard.endswith(".safetensors"):
        raise ValueError("Expected a local safetensors filename")
    tensors = mx.load(str(src / shard))
    for key in list(tensors):
        if not key.endswith(".scales"):
            continue
        prefix = key[:-7]
        if prefix in q:
            assert q[prefix]["bits"] == 8
            continue
        names = [prefix + "." + s for s in ("weight", "scales", "biases")]
        x = mx.dequantize(*(tensors[k] for k in names), group_size=64, bits=8)
        packed = mx.quantize(x.astype(mx.float16), group_size=64, bits=4)
        mx.eval(*packed)
        tensors.update(zip(names, packed))
        del x, packed
    total += sum(v.nbytes for v in tensors.values())
    mx.save_safetensors(str(dst / shard), tensors, metadata={"format": "mlx"})
    print(shard, round(total / 1e9, 2), flush=True)
    del tensors
idx["metadata"] = {"total_size": total}
q["bits"] = 4
cfg["quantization_config"] = q
for f in (
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "chat_template.jinja",
):
    shutil.copy2(src / f, dst / f)
(dst / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2))
(dst / "config.json").write_text(json.dumps(cfg, indent=2))
