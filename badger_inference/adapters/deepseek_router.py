"""Exact six-way Metal routing on a 384-expert V4.1 Flash layer."""

from functools import lru_cache


# One SIMD group per input. Keep twelve biased scores per lane in registers.
# Tie breaking and weight accumulation follow the installed router, including
# use of the original unadjusted scores for the normalization.
_SOURCE = """
    const uint lane = thread_index_in_simdgroup;
    const uint b = threadgroup_position_in_grid.y;
    const device float* row = scores + b * NE;
    constexpr uint per_lane = NE / 32;
    float values[per_lane];
    for (uint i = 0; i < per_lane; ++i) {
        const uint e = 32 * i + lane;
        values[i] = row[e] + bias[e];
    }
    uint selected[TOPK];
    float total = 0.0f;
    for (uint k = 0; k < TOPK; ++k) {
        float best = -INFINITY;
        uint id = lane;
        for (uint i = 0; i < per_lane; ++i) {
            const float v = values[i];
            if (v > best) {
                best = v;
                id = 32 * i + lane;
            }
        }
        const float high = simd_max(best);
        const uint winner = simd_min(best == high ? id : 0xffffffffu);
        selected[k] = winner;
        total += row[winner];
        for (uint i = 0; i < per_lane; ++i) {
            if (32 * i + lane == winner) values[i] = -INFINITY;
        }
    }
    if (lane < TOPK) {
        const uint id = selected[lane];
        out_idx[b * TOPK + lane] = id;
        out_w[b * TOPK + lane] = row[id] / (total + 1e-20f) * route_scale[0];
    }
"""


@lru_cache(maxsize=1)
def kernel(mx):
    return mx.fast.metal_kernel(
        name="badger_v41_route6", input_names=["scores", "bias", "route_scale"],
        output_names=["out_idx", "out_w"], source=_SOURCE,
    )
