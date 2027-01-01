"""Muse Spark text tower adapted from the staccs lecore checkpoint.
Built with Muse Spark Open. See licenses/Muse.md and licenses/Muse-Usage.md.
Expert operators are attached after strict loading of the base network.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import BaseModelArgs, scaled_dot_product_attention


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "muse_spark"
    hidden_size: int = 8192
    intermediate_size: int = 16384
    num_hidden_layers: int = 62
    num_attention_heads: int = 128
    num_key_value_heads: int = 16
    head_dim: int = 64
    vocab_size: int = 202048
    rms_norm_eps: float = 1e-5
    post_norm_eps: float = 1e-8
    sliding_window: int = 2048
    layer_types: Optional[List[str]] = None
    mlp_layer_types: Optional[List[str]] = None
    layer_rope_theta: Optional[List[float]] = None
    rope_parameters: Optional[Dict[str, Any]] = None
    rope_theta: float = 500000.0
    final_logit_softcapping: float = 20.0
    qk_scale_factor: float = 5.4730064863875
    output_multiplier: float = 0.1767766952966369
    moe_hidden_size: int = 4096
    moe_intermediate_size: int = 4096
    num_local_experts: int = 256
    num_experts_per_tok: int = 8
    routed_scaling_factor: float = 1.0
    residual_gate_temperature: float = 0.3
    attention_bias: bool = False
    tie_word_embeddings: bool = False

    @classmethod
    def from_dict(cls, params):
        p = dict(params)
        if "text_config" in p:
            t = dict(p["text_config"])
            t["model_type"] = p.get("model_type", "muse_spark")
            if "tie_word_embeddings" in p:
                t.setdefault("tie_word_embeddings", p["tie_word_embeddings"])
            p = t
        return cls(**{k: v for k, v in p.items() if k in cls.__dataclass_fields__})

    def __post_init__(self):
        n = self.num_hidden_layers
        if self.rope_parameters and "rope_theta" in self.rope_parameters:
            self.rope_theta = self.rope_parameters["rope_theta"]
        if self.mlp_layer_types is None:
            self.mlp_layer_types = ["sparse"] * n
        if self.layer_types is None:
            self.layer_types = [
                "full_attention" if (n - 1 - i) % 4 == 0 else "sliding_attention"
                for i in range(n)
            ]
        if self.layer_rope_theta is None:
            self.layer_rope_theta = [
                0 if (n - 1 - i) % 4 == 0 else self.rope_theta for i in range(n)
            ]


def _rms(x, eps):
    return x * mx.rsqrt(mx.mean(mx.square(x), axis=-1, keepdims=True) + eps)


class PlainNorm(nn.Module):
    def __init__(self, eps):
        super().__init__()
        self.eps = eps

    def __call__(self, x):
        return _rms(x.astype(mx.float32), self.eps).astype(x.dtype)


class ScaledNorm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.weight = mx.ones((d,))
        self.eps = eps

    def __call__(self, x):
        return (_rms(x.astype(mx.float32), self.eps) * self.weight.astype(mx.float32)).astype(
            x.dtype
        )


class CenteredNorm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.weight = mx.zeros((d,))
        self.eps = eps

    def __call__(self, x):
        return (
            _rms(x.astype(mx.float32), self.eps) * (1.0 + self.weight.astype(mx.float32))
        ).astype(x.dtype)


class InputScaledNorm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.weight = mx.zeros((d,))
        self.eps = eps

    def __call__(self, x):
        y = (x.astype(mx.float32) * (1.0 + self.weight.astype(mx.float32))).astype(x.dtype)
        return _rms(y.astype(mx.float32), self.eps).astype(x.dtype)


class ResidualGate(nn.Module):
    def __init__(self, d, temp, eps=1e-3):
        super().__init__()
        self.gate = mx.zeros((d,))
        self.temp = temp
        self.eps = eps

    def __call__(self, residual, h):
        w = self.gate.astype(mx.float32) / self.temp
        beta = mx.sigmoid(w)
        alpha = mx.sqrt(mx.maximum(mx.sigmoid(-w) * (1.0 + beta), self.eps))
        return (alpha * residual.astype(mx.float32) + beta * h.astype(mx.float32)).astype(
            residual.dtype
        )


class Attention(nn.Module):
    def __init__(self, a, i):
        super().__init__()
        self.nh, self.nkv, self.hd = (
            a.num_attention_heads,
            a.num_key_value_heads,
            a.head_dim,
        )
        self.window = a.sliding_window if a.layer_types[i] == "sliding_attention" else None
        self.scale = self.hd**-0.5
        H = a.hidden_size
        b = a.attention_bias
        self.q_proj = nn.Linear(H, self.nh * self.hd, bias=b)
        self.k_proj = nn.Linear(H, self.nkv * self.hd, bias=b)
        self.v_proj = nn.Linear(H, self.nkv * self.hd, bias=b)
        self.o_proj = nn.Linear(self.nh * self.hd, H, bias=b)
        self.gate_proj = nn.Linear(H, self.nh * self.hd, bias=False)
        self.qk_norm = PlainNorm(a.rms_norm_eps)
        self.o_norm = PlainNorm(a.rms_norm_eps)
        self.qk_scale = a.qk_scale_factor
        th = a.layer_rope_theta[i]
        self.rope = nn.RoPE(self.hd, traditional=False, base=th) if th else None

    def __call__(self, x, mask, cache=None):
        fork = None
        if isinstance(mask, tuple):
            mask, fork = mask
        B, L, _ = x.shape
        q = self.q_proj(x).reshape(B, L, self.nh, self.hd).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, L, self.nkv, self.hd).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.nkv, self.hd).transpose(0, 2, 1, 3)
        q = self.qk_norm(q) * self.qk_scale
        k = self.qk_norm(k)
        off = cache.offset if cache is not None else 0
        if self.rope is not None:
            def rotate(a):
                if fork is None:
                    return self.rope(a, offset=off)
                return mx.concatenate([self.rope(a[:, :, :fork], offset=off),
                                       self.rope(a[:, :, fork:], offset=off + 1)], axis=2)
            q, k = rotate(q), rotate(k)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        if self.window and off >= self.window:
            # Earlier keys cannot contribute even to the first query in this batch.
            start = off + 1 - self.window
            k, v = k[:, :, start:], v[:, :, start:]
        o = scaled_dot_product_attention(q, k, v, cache=cache, scale=self.scale, mask=mask)
        o = self.o_norm(o.transpose(0, 2, 1, 3)).reshape(B, L, -1) * mx.sigmoid(
            self.gate_proj(x)
        )
        return self.o_proj(o)


class Router(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.weight = mx.zeros((a.num_local_experts, a.hidden_size))
        self.e_score_correction_bias = mx.zeros((a.num_local_experts,))
        self.k = a.num_experts_per_tok
        self.mult = a.output_multiplier
        self.rsf = a.routed_scaling_factor

    def __call__(self, x):
        w = mx.sigmoid((x.astype(mx.float32) @ self.weight.astype(mx.float32).T) * self.mult)
        sc = w + self.e_score_correction_bias.astype(mx.float32)
        idx = mx.stop_gradient(mx.argpartition(-sc, kth=self.k - 1, axis=-1)[..., : self.k])
        tw = mx.take_along_axis(w, idx, axis=-1)
        return idx, tw / (mx.sum(tw, axis=-1, keepdims=True) + 1e-15) * self.rsf


class MoE(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.gate = Router(a)
        self.pre_expert_proj = nn.Linear(a.hidden_size, a.moe_hidden_size, bias=False)
        self.pre_expert_norm = CenteredNorm(a.moe_hidden_size, a.rms_norm_eps)
        self.switch_mlp = None
        self.post_expert_norm = InputScaledNorm(a.moe_hidden_size, a.post_norm_eps)
        self.post_expert_proj = nn.Linear(a.moe_hidden_size, a.hidden_size, bias=False)

    def __call__(self, x, ahead=None):
        idx, tw = self.gate(x)
        op = self.switch_mlp
        if ahead is not None:
            target, scores = ahead
            mx.async_eval(idx, scores)
        elif idx.size <= 56 and getattr(op, "slots", None) and op.store.pipeline:
            mx.async_eval(idx)
        h = self.pre_expert_norm(self.pre_expert_proj(x))
        if ahead is not None and op.slots.ahead.early:
            # Use a second private slab while this layer's reads are still pending.
            op.slots.ahead.submit(target, np.asarray(scores).reshape(-1))
        y = self.post_expert_norm(self.switch_mlp(h, idx))
        if ahead is not None and not op.slots.ahead.early:
            op.slots.ahead.submit(target, np.asarray(scores).reshape(-1))
        y = (y.astype(mx.float32) * tw[..., None]).sum(axis=-2).astype(h.dtype)
        return self.post_expert_proj(y)


class DenseMLP(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.gate_proj = nn.Linear(a.hidden_size, a.intermediate_size, bias=False)
        self.up_proj = nn.Linear(a.hidden_size, a.intermediate_size, bias=False)
        self.down_proj = nn.Linear(a.intermediate_size, a.hidden_size, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, a, i):
        super().__init__()
        self.sliding = a.layer_types[i] == "sliding_attention"
        H = a.hidden_size
        self.self_attn = Attention(a, i)
        self.mlp = MoE(a) if a.mlp_layer_types[i] == "sparse" else DenseMLP(a)
        self.input_layernorm = CenteredNorm(H, a.rms_norm_eps)
        self.post_attention_layernorm = PlainNorm(a.post_norm_eps)
        self.pre_feedforward_layernorm = CenteredNorm(H, a.rms_norm_eps)
        self.post_feedforward_layernorm = InputScaledNorm(H, a.post_norm_eps)
        self.post_attention_residual_gate = ResidualGate(H, a.residual_gate_temperature)
        self.post_feedforward_residual_gate = ResidualGate(H, a.residual_gate_temperature)

    def route_tile(self, part, cache):
        length = part.shape[1]
        mask = "causal" if length > 1 else None
        if self.sliding and length > 1:
            window = self.self_attn.window
            mask = _mask(length, min(cache.offset, window - 1), window)
        a = self.self_attn(self.input_layernorm(part), mask, cache)
        r = self.post_attention_residual_gate(part, self.post_attention_layernorm(a))
        z = self.pre_feedforward_layernorm(r)
        ix, tw = self.mlp.gate(z)
        h = self.mlp.pre_expert_norm(self.mlp.pre_expert_proj(z))
        mx.eval(r, h, ix, tw)
        return r, h, ix, tw

    def prefill(self, x, cache, tile, first=None, first_stage=None, following=None):
        # An early tile has already updated this layer's KV cache. Start
        # at tile two in that case. Never execute the first attention twice.
        parts = [first] if first is not None else []
        for start in range(len(parts) * tile, x.shape[1], tile):
            parts.append(self.route_tile(x[:, start:start + tile], cache))
        local = mx.concatenate([part[2] for part in parts], axis=1)
        op = self.mlp.switch_mlp
        if hasattr(op, "prepare"):
            op, local = op.prepare(local, staged=first_stage)
        outputs = []
        next_first = next_stage = None
        try:
            for j, (r, h, _, tw) in enumerate(parts):
                y = op(h, local[:, j * tile : (j + 1) * tile])
                y = self.mlp.post_expert_norm(y)
                y = (y.astype(mx.float32) * tw[..., None]).sum(axis=-2).astype(h.dtype)
                y = self.mlp.post_expert_proj(y)
                out = self.post_feedforward_residual_gate(r, self.post_feedforward_layernorm(y))
                mx.eval(out)
                outputs.append(out)
                # The next layer can route its first tile without waiting
                # for later tiles. Overlap its exact reads with our outputs.
                if j == 0 and following is not None:
                    layer, next_cache = following
                    next_first = layer.route_tile(out, next_cache)
                    next_stage = layer.mlp.switch_mlp.stage(next_first[2])
        finally:
            if next_stage:
                next_stage.join()
        return mx.concatenate(outputs, axis=1), next_first, next_stage

    def __call__(self, x, mask, cache=None, following=None):
        x = self.post_attention_residual_gate(
            x,
            self.post_attention_layernorm(self.self_attn(self.input_layernorm(x), mask, cache)),
        )
        ahead = None
        if following is not None:
            gate = following.mlp.gate
            a = following.pre_feedforward_layernorm(x)
            w = mx.sigmoid((a.astype(mx.float32) @ gate.weight.T) * gate.mult)
            ahead = following.mlp.switch_mlp.slots, w + gate.e_score_correction_bias
        h = self.pre_feedforward_layernorm(x)
        y = self.mlp(h, ahead) if ahead is not None else self.mlp(h)
        return self.post_feedforward_residual_gate(x, self.post_feedforward_layernorm(y))


def _mask(L, off, window):
    q = mx.arange(off, off + L)[:, None]
    k = mx.arange(off + L)[None]
    ok = k <= q
    return ok & (q - k < window) if window else ok


def branch_mask(length, off, window, fork):
    """Both suffixes see the prefix and anchor, but never the sibling path."""
    rows = mx.arange(length)[:, None]
    cols = mx.arange(off + length)[None] - off
    alt = rows >= fork
    visible = (cols <= rows) & (~alt | (cols < 1) | (cols >= fork))
    if window:
        pos = mx.where(alt, rows - fork + 1, rows)
        key = mx.where(cols >= fork, cols - fork + 1, cols)
        visible = visible & (pos - key < window)
    return visible


class TextModel(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.args = a
        self.embed_tokens = nn.Embedding(a.vocab_size, a.hidden_size)
        self.embed_norm = PlainNorm(a.rms_norm_eps)
        self.layers = [Layer(a, i) for i in range(a.num_hidden_layers)]
        self.norm = ScaledNorm(a.hidden_size, a.rms_norm_eps)

    def __call__(self, inputs, cache=None, input_embeddings=None, fork=None):
        h = (
            input_embeddings
            if input_embeddings is not None
            else self.embed_norm(self.embed_tokens(inputs))
        )
        if cache is None:
            cache = [None] * len(self.layers)
        L = h.shape[1]
        off = cache[0].offset if cache[0] is not None else 0
        if L > 2048 and cache[0] is not None:
            page = self.layers[0].mlp.switch_mlp
            overlap = (L >= 6144 and getattr(page, "slots", None)
                       and page.slots.reader and page.store.overlap)
            first = staged = None
            for i, (lay, c) in enumerate(zip(self.layers, cache)):
                following = None
                if overlap and i + 1 < len(self.layers):
                    following = self.layers[i + 1], cache[i + 1]
                h, first, staged = lay.prefill(h, c, 2048, first, staged, following)
                mx.eval(h)
            return self.norm(h)
        mfull = "causal" if L > 1 else None
        mloc = (
            _mask(L, min(off, self.args.sliding_window - 1), self.args.sliding_window)
            if L > 1
            else None
        )
        if fork is not None:
            win = self.args.sliding_window
            mfull = (branch_mask(L, off, None, fork), fork)
            mloc = (branch_mask(L, min(off, win - 1), win, fork), fork)
        slots = getattr(getattr(self.layers[0].mlp, "switch_mlp", None), "slots", None)
        ahead = slots.ahead if slots and h.shape[0] == 1 and (
            L == 1 or (L <= 7 and slots.ahead and slots.ahead.width > 1)
        ) else None
        try:
            for i, (lay, c) in enumerate(zip(self.layers, cache)):
                following = self.layers[i+1] if ahead and i+1 < len(self.layers) else None
                h = lay(h, mloc if lay.sliding else mfull, c, following)
        finally:
            if ahead:
                ahead.finish()
        return self.norm(h)


class Model(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = TextModel(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(self, inputs, cache=None, input_embeddings=None, verify=False, fork=None):
        if fork is not None and (not verify or not 1 < fork < inputs.shape[1] <= 7):
            raise ValueError("Invalid Muse branch")
        page = getattr(self.layers[0].mlp, "switch_mlp", None)
        if verify and getattr(page, "slots", None):
            if inputs.shape[1] > 7:
                raise ValueError("Verification block is too wide")
            page.store.verifying = True
            try:
                h = self.model(inputs, cache, input_embeddings, fork=fork)
            finally:
                page.store.verifying = False
        else:
            h = self.model(inputs, cache, input_embeddings, fork=fork)
        if not verify:
            h = h[:, -1:, :]
        lg = (
            self.model.embed_tokens.as_linear(h)
            if self.args.tie_word_embeddings
            else self.lm_head(h)
        )
        c = self.args.final_logit_softcapping
        return mx.tanh(lg.astype(mx.float32) * self.args.output_multiplier / c) * c

    @property
    def layers(self):
        return self.model.layers
