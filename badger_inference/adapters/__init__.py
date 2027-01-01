"""Only import model implementations from the engine or installed MLX-LM."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Adapter:
    module: str
    component: str = "mlp"
    batch: int = 2048
    tools: bool = False
    tested: bool = False
    vlm: bool = False


ADAPTERS = {
    "inkling_mm_model": Adapter(
        "badger_inference.adapters.inkling", batch=1024, tools=True, tested=True
    ),
    "deepseek_v41": Adapter(
        "badger_inference.adapters.deepseek_v41", component="ffn", batch=512, tools=True, tested=True
    ),
    "qwen4_moe": Adapter("badger_inference.adapters.qwen4_moe", batch=512, tools=True, tested=True),
    "qwen4_exp": Adapter(
        "badger_inference.adapters.flash_next", batch=512, tools=True, tested=True
    ),
    "glm5_next": Adapter("mlx_vlm.models.glm5_next.language", vlm=True, batch=512, tested=True),
    "deepseek_v4": Adapter(
        "mlx_vlm.models.deepseek_v4.language", component="ffn", tools=True, vlm=True, batch=512, tested=True
    ),
    "muse_spark": Adapter(
        "badger_inference.adapters.tower", batch=20480, tools=True, tested=True
    ),
    "qwen3_next": Adapter("mlx_lm.models.qwen3_next", tools=True, tested=True),
    "qwen3_moe": Adapter("mlx_lm.models.qwen3_moe"),
    "mixtral": Adapter("mlx_lm.models.mixtral", component="block_sparse_moe"),
    "glm4_moe": Adapter("mlx_lm.models.glm4_moe"),
}
