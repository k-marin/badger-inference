"""Muse Spark paired Q2 decode and grouped M5 verification kernels."""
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


# Apple10 cooperative fragments, as in native/flash-next/flash.patch. Each
# SIMD group reads 32 Q2 output channels once for all tokens using this slot.
_M5 = """
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto a = op.get_left_input_cooperative_tensor<half,half,float>();
    auto b = op.get_right_input_cooperative_tensor<half,half,float>();
    auto c = op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, float>();
    uint lane = thread_index_in_simdgroup;
    uint group = threadgroup_position_in_grid.y;
    uint tile = threadgroup_position_in_grid.x * 32;
    uint row = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    uint col = ((lane & 1) | ((lane >> 2) & 2)) * 4;
    uint slot = groups[group * 9];
    uint dest = groups[group * 9 + 1 + row];
    uint token = (dest == 0 ? 0 : dest - 1);
    uint base = (DOWN ? token : token / 8) * 4096;
    for (int i=0; i<16; ++i) c[i] = 0.0f;
    for (uint k=0; k<4096; k+=16) {
        for (uint i=0; i<4; ++i) {
            a[i] = half(x[base+k+col+i]);
            a[4+i] = half(0);
        }
        for (uint j=0; j<4; ++j) {
            uint channel = slot*4096 + tile + j*8 + row;
            uint word = w[channel*256+k/16] >> (2*col);
            uint idx = channel*64+k/64;
            half4 q = half4((uint4(word) >> uint4(0,2,4,6)) & 3u);
            half4 v = fma(q,half4(half(sc[idx])),half4(half(bias[idx])));
            for (uint i=0; i<4; ++i) b[j*4+i] = v[i];
        }
        op.run(a,b,c);
    }
    if (dest) {
        for (uint j=0; j<2; ++j)
            for (uint i=0; i<4; ++i)
                y[token*4096+tile+16*j+col+i] = T(c[j*8+i]);
    }
"""


def groups(ids):
    """One-based destinations in the router's original token-major order."""
    import numpy as np

    if ids.ndim != 3 or not 1 <= ids.shape[1] <= 7 or ids.shape != (1, ids.shape[1], 8):
        raise ValueError("Expected a single Muse verification block")
    buckets = {}
    for pos, slot in enumerate(np.asarray(ids).reshape(-1).tolist(), 1):
        buckets.setdefault(slot, []).append(pos)
    if any(len(v) > 7 for v in buckets.values()):
        raise ValueError("Too many rows per expert")
    return mx.array([[k, *v, *([0] * (8 - len(v)))] for k, v in buckets.items()], mx.uint32)


def grouped(op, x, ids):
    mapping = groups(ids)
    kernel = m5_kernel()

    def linear(layer, inputs, down=False):
        return kernel(
            inputs=[inputs, mapping, layer.weight, layer.scales, layer.biases],
            template=[("T", x.dtype), ("DOWN", down)],
            grid=(4096, mapping.shape[0], 1), threadgroup=(32, 1, 1),
            output_shapes=[(*ids.shape, 1, 4096)], output_dtypes=[x.dtype],
        )[0]

    up, gate = linear(op.up_proj, x), linear(op.gate_proj, x)
    return linear(op.down_proj, op.activation(up, gate), True).squeeze(-2)


def m5_kernel():
    global _kernel
    if _kernel is None:
        _kernel = mx.fast.metal_kernel(
            name="muse_grouped_q2", input_names=["x", "groups", "w", "sc", "bias"],
            output_names=["y"], source=_M5,
            header="#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n",
        )
    return _kernel


_kernel = None
