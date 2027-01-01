"""Badger's single-lane Qwen4 verifier over the pinned MLX-VLM layers."""

import mlx.core as mx
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpBatchInvariantForward, dispatch_qsa_attention
from mlx_vlm.speculative.cache_state import start_speculative_cache


class BlockVerifier(Qwen4ExpBatchInvariantForward):
    """Project a complete verification window once in the sparse regime."""

    def _qsa_attention(self, attention, hidden_states, cache, position_ids, mask):
        index = attention.indexer
        rows = hidden_states.shape[1]
        first_sparse = (index.block_topk + 1) * index.compress_ratio
        # Keep the reference reductions for dense rows and transitions.
        if rows <= 2 or cache.offset + 1 < first_sparse:
            return super()._qsa_attention(attention, hidden_states, cache, position_ids, mask)
        projected = self._linear(index.index_qk_proj, hidden_states)
        qkv = self._linears((attention.q_proj, attention.k_proj, attention.v_proj), hidden_states)
        # Keep the same block selection and KV append order as the two-row
        # reference. The large input and output projections span all rows.
        queries, gates, blocks, ends = [], [], [], []
        for start in range(0, rows, 2):
            part = slice(start, start + 2)
            pos = position_ids[..., part]
            selection = index.select_from_projected(projected[:, part], cache, pos)
            q, keys, values, gate, _ = attention._prepare_projected_qkv(
                *(tensor[:, part] for tensor in qkv), cache, pos, None, None,
            )
            queries.append(q)
            gates.append(gate)
            blocks.append(selection.selected_blocks)
            ends.append(selection.query_ends)
        # Each row retains its own top-k selection and causal boundary.
        selection.selected_blocks = mx.concatenate(blocks, axis=1)
        selection.query_ends = mx.concatenate(ends, axis=1)
        selection.complete_counts = selection.query_ends // index.compress_ratio
        context = dispatch_qsa_attention(
            mx.concatenate(queries, axis=2), keys, values, selection.selected_blocks,
            selection.query_ends, cache=cache, scale=attention.scale,
            block_size=index.compress_ratio, causal=True, mask=None,
            mask_factory=lambda: index.build_mask(selection), allow_sparse_decode=True,
        )
        gate = mx.concatenate(gates, axis=1)
        mixed = context.transpose(0, 2, 1, 3).reshape(gate.shape) * mx.sigmoid(gate)
        return self._linear(attention.o_proj, mixed)

    def verify(self, lm, inputs, cache):
        rows = inputs.shape[1]
        if (inputs.shape[0] != 1 or rows > 8 or lm._rope_deltas is not None
                or getattr(cache[lm.model.fa_idx], "left_padding", None) is not None):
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
