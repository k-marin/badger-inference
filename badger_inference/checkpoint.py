"""Header-only layout checks. The model directory is data, never Python code."""

import json
import math
import os
import re
import struct
from pathlib import Path

from .adapters import ADAPTERS, vlm
from .config import config

EXPERT = re.compile(r"^model\.layers\.(\d+)\.(mlp|block_sparse_moe|ffn)\.switch_mlp\.")
KEYS = [
    f"{proj}_proj.{kind}"
    for proj in ("gate", "up", "down")
    for kind in ("weight", "scales", "biases")
]
DTYPES = {
    "F16": "float16",
    "BF16": "uint16",
    "F32": "float32",
    "U32": "uint32",
    "I32": "int32",
    "I64": "int64",
    "U8": "uint8",
    "BOOL": "bool",
}
SIZES = dict(F16=2, BF16=2, F32=4, U32=4, I32=4, I64=8, U8=1, BOOL=1)


class Store:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.cfg = config(self.root)
        self.family = self.cfg["model_type"]
        self.files, self.index, self.layouts = {}, {}, {}
        self.reads = self.hits = 0
        index = self.root / "model.safetensors.index.json"
        mapping = json.loads(index.read_text())["weight_map"] if index.exists() else None
        names = (
            sorted(set(mapping.values()))
            if mapping
            else sorted(
                f.name
                for f in self.root.glob("model*.safetensors")
                if re.fullmatch(r"model(-\d+-of-\d+)?\.safetensors", f.name)
            )
        )
        if not names:
            raise ValueError("Missing safetensors index or standard model shards")
        for name in names:
            if Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError("Invalid shard path")
            if (self.root / name).resolve().parent != self.root:
                raise ValueError("Shard must be inside the checkpoint directory")
            f = open(self.root / name, "rb")
            self.files[name] = f
            n = struct.unpack("<Q", f.read(8))[0]
            if not 2 <= n <= 100_000_000:
                raise ValueError(f"Invalid header in {name}")
            limit = os.fstat(f.fileno()).st_size - 8 - n
            for k, v in json.loads(f.read(n)).items():
                if k == "__metadata__" or (mapping and mapping.get(k) != name):
                    continue
                b, e = v["data_offsets"]
                dt, shape = v["dtype"], tuple(v["shape"])
                if k in self.index or not 0 <= b <= e <= limit or any(i < 0 for i in shape):
                    raise ValueError(f"Bad tensor range {k}")
                if dt in SIZES and math.prod(shape) * SIZES[dt] != e - b:
                    raise ValueError(f"Shape mismatch {k}")
                self.index[k] = (f.fileno(), 8 + n + b, e - b, dt, shape)
        if mapping and self.index.keys() != mapping.keys():
            raise ValueError("Incomplete weight map")
        self.indexed_bytes = sum(v[2] for v in self.index.values())
        if self.family in ADAPTERS and ADAPTERS[self.family].vlm:
            self.index = vlm.text_index(self.family, self.index)
        if self.family in ("qwen4_exp", "qwen4_moe"):
            from .adapters.flash_next import text_index

            self.index, self.ple_bytes = text_index(self.index)
        if self.family == "inkling_mm_model":
            self.index = {
                k.replace("model.llm.layers.", "model.layers.", 1).replace(
                    ".mlp.experts.", ".mlp.switch_mlp."
                ): v for k, v in self.index.items() if k.startswith("model.llm.")
            }
        self.total = sum(v[2] for v in self.index.values())
        self.base = sum(v[2] for k, v in self.index.items() if not EXPERT.match(k))
        self.prefixes = sorted(
            {m[0] for k in self.index if (m := EXPERT.match(k))},
            key=lambda p: int(p.split(".")[2]),
        )

    def close(self):
        if getattr(self, "vendor", None) is not None:
            self.vendor.close()
            self.vendor = None
        for f in self.files.values():
            f.close()

    def quant(self, path):
        q = self.cfg["quantization"]
        key = vlm.quant_name(self, path)
        if self.family in ("qwen4_exp", "qwen4_moe") and not path.startswith("mtp."):
            key = "language_model." + path
        mode = q.get(key, q)
        if (
            self.family == "deepseek_v4"
            and mode.get("mode") == "mxfp8"
            and ".switch_mlp." not in path
            and mode.get("bits") == 8
            and mode.get("group_size") == 32
        ):
            return dict(mode="mxfp8", bits=8, group_size=32)
        if not isinstance(mode, dict) or mode.get("mode", q.get("mode", "affine")) != "affine":
            raise ValueError(f"Unsupported quantization at {path}")
        result = {k: mode.get(k, q.get(k)) for k in ("bits", "group_size")}
        if result["bits"] not in (2, 3, 4, 5, 6, 8) or result["group_size"] not in (
            32,
            64,
            128,
        ):
            raise ValueError(f"Unsupported bit width or group size at {path}")
        return result

    def validate(self):
        if self.family not in ADAPTERS:
            raise ValueError(f"No registered adapter for {self.family}")
        self.adapter = ADAPTERS[self.family]
        if self.family == "deepseek_v41":
            from .adapters.deepseek_v41 import validate

            return validate(self)
        if self.family == "inkling_mm_model":
            text = self.cfg["text_config"]
            q = self.cfg.get("quantization", {})
            if (self.cfg.get("reap", {}).get("kept_experts") != 192
                    or text.get("n_routed_experts") != 192
                    or text.get("num_experts_per_tok") != 6
                    or text.get("num_hidden_layers") != 42
                    or q.get("bits") != 4 or q.get("group_size") != 64
                    or q.get("recipe") != "uniform"
                    or self.prefixes != [f"model.layers.{i}.mlp.switch_mlp." for i in range(2, 42)]
                    or not (self.root / "chat_template.jinja").is_file()):
                raise ValueError("Requires Inkling Small REAP25 uniform 4-bit, 192 experts")
        if not self.prefixes:
            raise ValueError("Expected stacked switch_mlp tensors")
        self.tokenizer_root = self.root / "tokenizer-compat" if self.family == "qwen4_moe" else self.root
        if not (self.tokenizer_root / "tokenizer.json").exists():
            raise ValueError("Missing tokenizer.json")
        if any(v[3] not in SIZES for v in self.index.values()):
            raise ValueError("Unsupported tensor dtype")
        text = self.cfg.get("text_config", self.cfg)
        expected = (
            text.get("num_experts")
            or text.get("n_routed_experts")
            or text.get("num_local_experts")
        )
        if not isinstance(expected, int) or expected < 1:
            raise ValueError("Missing positive expert count")
        if self.adapter.vlm:
            if self.family == "glm5_next" and "text_config" not in self.cfg:
                raise ValueError("Expected GLM text_config")
            if not text.get("swiglu_limit"):
                raise ValueError("Missing swiglu_limit")
            layers = text["num_hidden_layers"]
            types = text.get("mlp_layer_types") or ["sparse"] * layers
            if len(types) != layers or [int(p.split(".")[2]) for p in self.prefixes] != [
                i for i, t in enumerate(types) if t == "sparse"
            ]:
                raise ValueError("Expert layers disagree with the text configuration")
        for p in self.prefixes:
            if p.split(".")[3] != self.adapter.component:
                raise ValueError(f"Unexpected expert module at {p}")
            if {k[len(p) :] for k in self.index if k.startswith(p)} != set(KEYS):
                raise ValueError(f"Expected exactly nine affine expert tensors at {p}")
            rows = [self.index[p + k] for k in KEYS]
            if any(len(v[4]) != 3 or v[4][0] != expected for v in rows):
                raise ValueError(f"Expert count mismatch at {p}")
            dimensions = []
            for j in range(0, 9, 3):
                w, s, b = rows[j : j + 3]
                q = self.quant(p + KEYS[j].rsplit(".", 1)[0])
                width = s[4][-1] * q["group_size"]
                if (
                    w[3] != "U32"
                    or s[3] not in ("BF16", "F16", "F32")
                    or s[3:] != b[3:]
                    or w[4][:2] != s[4][:2]
                    or w[4][-1] * 32 != width * q["bits"]
                ):
                    raise ValueError(f"Packed expert shape mismatch at {p}")
                dimensions.append((width, w[4][1]))
            if dimensions[0] != dimensions[1] or dimensions[2] != dimensions[0][::-1]:
                raise ValueError(f"Inconsistent GLU at {p}")
            if self.adapter.vlm and dimensions[0] != (
                text["hidden_size"],
                text["moe_intermediate_size"],
            ):
                raise ValueError(f"Expert dimensions disagree with text config at {p}")
            self.layouts[p] = (
                expected,
                *dimensions[0],
                sum(v[2] for v in rows) // expected,
            )
        if len({v[:3] for v in self.layouts.values()}) != 1:
            raise ValueError("Mixed expert dimensions require another adapter")
        if self.family in ("qwen4_exp", "qwen4_moe"):
            if self.family == "qwen4_moe":
                from .adapters.qwen4_moe import validate
            else:
                from .adapters.flash_next import validate

            validate(self)
        if self.family == "inkling_mm_model" and dimensions[0] != (
            text["hidden_size"], text["intermediate_size"]
        ):
            raise ValueError("Inkling expert dimensions disagree with configuration")
        return self

    def tensor(self, k, i=None):
        import numpy as np

        fd, off, size, dt, shape = self.index[k]
        if i is not None:
            if not 0 <= i < shape[0]:
                raise IndexError(i)
            size //= shape[0]
            off += size * i
            shape = shape[1:]
        data = os.pread(fd, size, off)
        if len(data) != size:
            raise IOError(k)
        return np.frombuffer(data, DTYPES[dt]).reshape(shape)
