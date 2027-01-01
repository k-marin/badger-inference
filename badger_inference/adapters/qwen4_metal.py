"""Metal kernels for Qwen4-35B draft vocabulary scoring and routed experts."""

from functools import lru_cache


# Keep the bottom 96 Ki IDs and the last 512 rows, including XML and
# chat delimiters. These limits apply only to the draft of this checkpoint.
COMMON = 98304
TAIL = 247808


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
            uint source = row < COMMON_ROWS ? row : row + SKIP_ROWS;
            uint group = source * 32 + lane;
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


def scores(head, x, *, ranges=None):
    import mlx.core as mx

    rows = head.weight.shape[0]
    common, tail = ranges or (rows, rows)
    if not 0 < common <= tail <= rows:
        raise ValueError("Invalid draft vocabulary ranges")
    return _projection()(
        inputs=[x, head.weight, head.scales, head.biases],
        template=[("COMMON_ROWS", common), ("SKIP_ROWS", tail - common)],
        grid=((rows - tail + common) * 32, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(1, 1, rows - tail + common)], output_dtypes=[mx.float32])[0]


@lru_cache(maxsize=1)
def _pair_routes():
    import mlx.core as mx

    # Flattened routes stay in their original order. Even occurrences own
    # the next equal expert, odd occurrences run as part of that earlier pair.
    return mx.fast.metal_kernel(
        name="badger_pair_routes", input_names=["indices"], output_names=["pair"],
        source="""
            uint pos = thread_position_in_grid.x;
            uint me = indices[pos];
            uint count = 0;
            uint next = pos;
            for (uint i = 0; i < N; i++) {
                bool match = indices[i] == me;
                count += (match && i < pos);
                if (match && i > pos && next == pos) next = i;
            }
            pair[pos] = (count & 1) ? -1 : int(next);
        """)


@lru_cache(maxsize=1)
def _pair_projection():
    import mlx.core as mx

    # Each SIMD group reads four output rows for one expert. A second
    # routed token reuses the packed values and the affine coefficients.
    # Keep the 16-coefficient lane reduction of a singleton projection.
    return mx.fast.metal_kernel(
        name="badger_pair_q4",
        input_names=["x", "indices", "pairs", "weight", "scales", "biases"],
        output_names=["output"],
        source="""
            uint i = thread_position_in_grid.z;
            int p = pairs[i];
            if (p < 0) return;
            uint col = thread_position_in_grid.y * TILE;
            uint lane = thread_index_in_simdgroup;
            uint start = indices[i]*D + col;
            uint n = i==uint(p) ? 1 : 2;
            float accum[2][TILE] = {};
            for(uint k = lane*16; k < K; k += 512) {
                float sums[2] = {};
                float4 a[2][4];
                #pragma clang loop unroll(full)
                for(uint t=0;t<2;t++){
                    if(t>=n) break;
                    auto src=x+((t==0 ? i : uint(p))/DIVISOR)*K+k;
                    for(uint j=0;j<4;j++){
                       auto vec=float4(src[4*j],src[4*j+1],src[4*j+2],src[4*j+3]);
                       sums[t]+=vec.x+vec.y+vec.z+vec.w;
                       a[t][j]=vec*float4(1.f,0.0625f,0.00390625f,0.000244140625f);
                    }
                }
                for(uint r=0;r<TILE;r++){
                    uint b=(start+r)*K+k;
                    uint2 packed=*((device const uint2*)(weight+b/8));
                    ushort4 words=as_type<ushort4>(packed);
                    float scale=float(scales[b/64]), bias=float(biases[b/64]);
                    for(uint t=0;t<2;t++){
                        if(t>=n)break;
                        float u=0;
                        for(uint j=0;j<4;j++){
                            float4 v=float4(ushort4(words[j]) & ushort4(15,240,3840,61440));
                            float4 z=a[t][j]*v;
                            u+=z.x+z.y+z.z+z.w;
                        }
                        accum[t][r]+=u*scale+sums[t]*bias;
                    }
                }
            }
            for(uint t=0;t<2;t++){
                if(t>=n)break;
                for(uint r=0;r<TILE;r++){
                    float result=simd_sum(accum[t][r]);
                    if(lane==0)output[(t==0?i:uint(p))*D+col+r]=T(result);
                }
            }
        """)


def paired_experts(bank, x, indices):
    """Qwen4-35B affine Q4, eight routes per row, no reordering or expert pruning."""
    import mlx.core as mx

    pairs = _pair_routes()(
        inputs=[indices], template=[("N", indices.size)],
        grid=(indices.size, 1, 1), threadgroup=(indices.size, 1, 1),
        output_shapes=[indices.shape], output_dtypes=[mx.int32])[0]

    def project(layer, inputs, divisor):
        _, columns, words = layer.weight.shape
        return _pair_projection()(
            inputs=[inputs, indices, pairs, layer.weight, layer.scales, layer.biases],
            template=[("K", words * 8), ("D", columns), ("TILE", 4),
                      ("DIVISOR", divisor), ("T", x.dtype)],
            grid=(32, columns // 4, indices.size), threadgroup=(32, 2, 1),
            output_shapes=[(*indices.shape, columns)], output_dtypes=[x.dtype])[0]

    gate = project(bank.gate_proj, x, 8)
    up = project(bank.up_proj, x, 8)
    return project(bank.down_proj, bank.activation(up, gate), 1)


@lru_cache(maxsize=1)
def _q8_projection():
    import mlx.core as mx

    # One SIMD group covers a small rectangle of verification tokens and
    # output channels. Eight inputs per lane preserves the Q8 reduction order.
    return mx.fast.metal_kernel(
        name="badger_qwen4_block_q8",
        input_names=["x", "weight", "scales", "biases"], output_names=["output"],
        source="""
            uint lane = thread_index_in_simdgroup;
            uint row = thread_position_in_grid.y * D;
            uint pos = thread_position_in_grid.z * B;
            float sums[B][D] = {};
            for (uint j = lane * 8; j < K; j += 256) {
                float v[B][8];
                float bias_sum[B] = {};
                for (uint t = 0; t < B; t++) {
                    for (uint e = 0; e < 8; e++) {
                        v[t][e] = float(x[(pos + t) * K + j + e]);
                        bias_sum[t] += v[t][e];
                    }
                }
                for (uint r = 0; r < D; r++) {
                    uint first = (row + r) * K + j;
                    auto data = (const device uchar*)(weight + first / 4);
                    float scale = float(scales[first / 64]);
                    float bias = float(biases[first / 64]);
                    for (uint t = 0; t < B; t++) {
                        float s = 0;
                        for (uint e = 0; e < 8; e++) s += v[t][e] * float(data[e]);
                        sums[t][r] += s * scale + bias_sum[t] * bias;
                    }
                }
            }
            for (uint t = 0; t < B; t++) {
                for (uint r = 0; r < D; r++) {
                    float y = simd_sum(sums[t][r]);
                    if (lane == 0) output[(pos + t) * N + row + r] = T(y);
                }
            }
        """)


def project_q8(layer, x):
    columns = layer.weight.shape[0]
    tokens = x.shape[1]
    block = 3 if tokens == 6 else min(tokens, 4)
    tile = 4 if x.shape[-1] == 8192 and columns > 4 else 2
    return _q8_projection()(
        inputs=[x, layer.weight, layer.scales, layer.biases],
        template=[("K", x.shape[2]), ("T", x.dtype), ("B", block),
                  ("D", tile), ("N", columns)],
        grid=(32, columns // tile, tokens // block), threadgroup=(32, 2, 1),
        output_shapes=[(1, tokens, columns)], output_dtypes=[x.dtype])[0]
