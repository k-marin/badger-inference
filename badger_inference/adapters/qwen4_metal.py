"""Draft-only affine Q6 projection. Each SIMD group scores one vocabulary row."""

from functools import lru_cache


@lru_cache(maxsize=1)
def _projection():
    import mlx.core as mx

    # Each lane owns one group of 64 coefficients, packed into 12 words.
    # Generate constant shifts so no 64-bit arithmetic or padding is needed.
    steps = []
    for i in range(16):
        word, bit = divmod(i * 6, 32)
        value = f"(w[{word}] >> {bit})"
        if bit > 26:
            value += f" | (w[{word + 1}] << {32 - bit})"
        steps.append(f"dot += float(({value}) & 63u) * float(x[base + {i}]);")
    return mx.fast.metal_kernel(
        name="badger_qwen4_draft_q6",
        input_names=["x", "weight", "scales", "biases"],
        output_names=["scores"],
        source="""
            uint row = thread_position_in_grid.x / 32;
            uint lane = thread_index_in_simdgroup;
            uint group = row * 32 + lane;
            float dot = 0.0f;
            float sum = 0.0f;
            for (uint j = 0; j < 4; ++j) {
                uint base = lane * 64 + j * 16;
                auto w = weight + group * 12 + j * 3;
                for (uint k = 0; k < 16; ++k) sum += float(x[base + k]);
        """ + "\n".join(steps) + """
            }
            float score = simd_sum(dot * float(scales[group]) + sum * float(biases[group]));
            if (lane == 0) scores[row] = score;
        """)


def scores(head, x):
    import mlx.core as mx

    rows = head.weight.shape[0]
    return _projection()(
        inputs=[x, head.weight, head.scales, head.biases],
        grid=(rows * 32, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(1, 1, rows)], output_dtypes=[mx.float32])[0]
