"""Badger's single-lane Qwen4 verifier over the pinned MLX-VLM layers."""

import mlx.core as mx
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpBatchInvariantForward, dispatch_qsa_attention
from mlx_vlm.speculative.cache_state import start_speculative_cache

from .qwen4_metal import paired_experts, project_q8


class BlockVerifier(Qwen4ExpBatchInvariantForward):
    """Project a complete verification window once in the sparse regime."""

    def __init__(self, model=None, taps=()):
        # DFlash2 reads the input to the next attention branch. Hold references
        # to the exact tensors already produced by the target's learned mixer.
        self.taps = {id(model.layers[i + 1].attn_hyper_connection) for i in taps}
        self.captured = []
        self.prepare_next = None

    def _linear(self, layer, x):
        if (getattr(layer, "bits", None) == 8 and layer.group_size == 64
                and layer.mode == "affine" and "bias" not in layer
                and x.ndim == 3 and x.shape[0] == 1 and x.shape[1] in (2, 4, 6, 8)
                and x.shape[-1] % 256 == 0 and layer.weight.shape[0] % 8 == 0
                and layer.weight.shape[1] * 4 == x.shape[-1]
                and x.dtype == layer.scales.dtype == mx.bfloat16
                and mx.default_device() == mx.gpu and mx.metal.is_available()):
            return project_q8(layer, x)
        return super()._linear(layer, x)

    def _linears(self, layers, x):
        if x.shape[1] in (2, 4, 6, 8) and getattr(layers[0], "bits", None) == 8:
            return tuple(self._linear(layer, x) for layer in layers)
        return super()._linears(layers, x)

    def _hyper_connection(self, module, hidden_states):
        result = super()._hyper_connection(module, hidden_states)
        if id(module) in self.taps:
            self.captured.append(result[0])
            if self.prepare_next and len(self.captured) == len(self.taps):
                self.prepare_next(self.captured)
        return result

    def context(self, count):
        if len(self.captured) != len(self.taps) or not self.taps:
            raise RuntimeError("Missing Qwen4 draft features")
        return mx.concatenate([x[:, :count] for x in self.captured], axis=-1)

    def _switch_glu(self, bank, x, indices):
        if (x.ndim == 3 and x.shape == (1, indices.shape[1], 2048)
                and indices.shape == (1, x.shape[1], 8) and 3 <= x.shape[1] <= 8
                and x.dtype == mx.bfloat16 and mx.metal.is_available()
                and mx.default_device() == mx.gpu
                and all(getattr(layer, "bits", None) == 4 and layer.mode == "affine"
                        and layer.group_size == 64 and layer.weight.shape == shape
                        for layer, shape in ((bank.gate_proj, (256, 512, 256)),
                                             (bank.up_proj, (256, 512, 256)),
                                             (bank.down_proj, (256, 2048, 64))))):
            return paired_experts(bank, x, indices)
        return super()._switch_glu(bank, x, indices)

    def _qsa_attention(self, attention, hidden_states, cache, position_ids, mask):
        index = attention.indexer
        rows = hidden_states.shape[1]
        first_sparse = (index.block_topk + 1) * index.compress_ratio
        # Keep the reference reductions for dense rows and transitions.
        if rows <= 2 or cache.offset + 1 < first_sparse:
            return super()._qsa_attention(attention, hidden_states, cache, position_ids, mask)
        projected = self._linear(index.index_qk_proj, hidden_states)
        qkv = self._linears((attention.q_proj, attention.k_proj, attention.v_proj), hidden_states)
        # Each pair must see its original number of complete blocks for
        # argpartition tie breaking. The indexer appends its own keys, so the
        # main KV cache can still be updated once for the whole block.
        blocks, ends = [], []
        offset = cache.offset
        try:
            for start in range(0, rows, 2):
                part = slice(start, start + 2)
                cache.offset = offset + start
                selection = index.select_from_projected(projected[:, part], cache, position_ids[..., part])
                blocks.append(selection.selected_blocks)
                ends.append(selection.query_ends)
        finally:
            cache.offset = offset
        q, keys, values, gate, _ = attention._prepare_projected_qkv(
            *qkv, cache, position_ids, None, None,
        )
        # Each row retains its own top-k selection and causal boundary.
        selection.selected_blocks = mx.concatenate(blocks, axis=1)
        selection.query_ends = mx.concatenate(ends, axis=1)
        selection.complete_counts = selection.query_ends // index.compress_ratio
        context = dispatch_qsa_attention(
            q, keys, values, selection.selected_blocks,
            selection.query_ends, cache=cache, scale=attention.scale,
            block_size=index.compress_ratio, causal=True, mask=None,
            mask_factory=lambda: index.build_mask(selection), allow_sparse_decode=True,
        )
        mixed = context.transpose(0, 2, 1, 3).reshape(gate.shape) * mx.sigmoid(gate)
        return self._linear(attention.o_proj, mixed)

    def verify(self, lm, inputs, cache):
        self.captured.clear()
        rows = inputs.shape[1]
        if (inputs.shape[0] != 1 or rows > 8 or lm._rope_deltas is not None
                or getattr(cache[lm.model.fa_idx], "left_padding", None) is not None):
            if self.taps:
                raise ValueError("Qwen4 DFlash2 requires one unpadded text sequence of up to 8 rows")
            hidden, _, transaction = lm.speculative_verify_hidden(inputs, cache)
            return hidden, transaction
        mx.async_eval([entry.state for entry in cache])
        offset = cache[lm.model.fa_idx].offset
        positions = mx.arange(offset, offset + rows, dtype=mx.int64)[None]
        if lm._position_ids is not None and lm._position_ids.ndim == 3:
            positions = mx.broadcast_to(positions, (3, 1, rows))
        transaction = start_speculative_cache(cache, rows)
        try:
            # Skip the unused final mixer. The vocabulary argmax applies it.
            hidden = self._model(lm.model, inputs, cache, None, positions)
            return hidden, transaction
        except BaseException:
            transaction.abort()
            raise


def target_tokens(lm, states):
    """Stay on the exact four-row affine Q6 kernel even with a wider draft."""
    winners = []
    for start in range(0, states.shape[1], 4):
        group = states[:, start:start + 4]
        ids = lm.speculative_argmax_from_hidden(group)
        if ids is None:
            ids = mx.argmax(lm.speculative_logits_from_hidden(group), axis=-1)
        winners.append(ids)
    return winners[0] if len(winners) == 1 else mx.concatenate(winners, axis=1)
