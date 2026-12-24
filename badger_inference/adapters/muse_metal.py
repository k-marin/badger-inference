"""Muse Spark paired affine Q2 up and gate projections for one token."""
import mlx.core as mx

PAIRED = """
    uint lane = thread_index_in_simdgroup;
    uint expert = threadgroup_position_in_grid.y;
    uint row = 8 * threadgroup_position_in_grid.x + 4 * simdgroup_index_in_threadgroup;
    uint first = ids[expert] * 4096 + row;
    float u[4] = {0}, g[4] = {0};
    for (uint tile = 0; tile < 8; ++tile) {
        uint pos = tile * 32 + lane;
        float total = 0;
        float4 v[4];
        for (uint i = 0; i < 4; ++i) {
            uint j = 16 * pos + 4 * i;
            float4 a = float4(x[j], x[j+1], x[j+2], x[j+3]);
            total += a.x + a.y + a.z + a.w;
            v[i] = a * float4(1, .25f, .0625f, .015625f);
        }
        for (uint i=0; i<4; ++i) {
            uint w = (first+i)*256 + pos;
            uint s = (first+i)*64 + pos/4;
            uint a = uw[w], b = gw[w];
            float pu = 0, pg = 0;
            for (uint j=0; j<4; ++j) {
                uint av = a >> (8*j), bv = b >> (8*j);
                float4 z = v[j];
                pu += z.x*(av & 3) + z.y*(av & 12) + z.z*(av & 48) + z.w*(av & 192);
                pg += z.x*(bv & 3) + z.y*(bv & 12) + z.z*(bv & 48) + z.w*(bv & 192);
            }
            u[i] += float(us[s])*pu + float(ub[s])*total;
            g[i] += float(gs[s])*pg + float(gb[s])*total;
        }
    }
    for (uint i=0; i<4; ++i) {
        float v = simd_sum(u[i]), z = simd_sum(g[i]);
        if (!lane) {
            up[expert*4096+row+i] = T(v);
            gate[expert*4096+row+i] = T(z);
        }
    }
"""
paired = mx.fast.metal_kernel(name="muse_q2_pair",
    input_names=["x", "ids", "uw", "us", "ub", "gw", "gs", "gb"],
    output_names=["up", "gate"], source=PAIRED)


def project(op, x, ids):
    up, gate = op.up_proj, op.gate_proj
    return paired(
        inputs=[x, ids, up.weight, up.scales, up.biases, gate.weight, gate.scales, gate.biases],
        template=[("T", x.dtype)], grid=(32768, 8, 1), threadgroup=(64, 1, 1),
        output_shapes=[(1, 1, 8, 1, 4096)] * 2, output_dtypes=[x.dtype] * 2,
    )
