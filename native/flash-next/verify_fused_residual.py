"""Validate fused delta, Q8 projection and residual on packed and split recurrent inputs."""
from pathlib import Path
from argparse import ArgumentParser
from statistics import median
from time import perf_counter
import mlx.core as mx


def check(path, bench):
    source = path.read_text()
    header = source.split('private let mlxOperationsHeader = """')[1].split('"""')[0]
    delta = source.split('private let gatedDeltaNetSource = """')[1].split('"""')[0]

    def kernel(name, inputs, outputs, code=None):
        body = code or source.split(f'name: "{name}"')[1].split('source: """')[1].split('"""')[0]
        return mx.fast.metal_kernel(name=name, input_names=inputs.split(),
                                    output_names=outputs.split(), source=body, header=header)

    args = 'qkv z b a conv_state conv_w a_log dt_bias state_in norm_w scales params tree'
    outs = 'y new_conv_state state_out checkpoint_conv_state checkpoint_state'
    steps = [kernel('ref_gdn', args, outs, delta),
             kernel('fused_gdn', args, outs+' sums', '#define RECURRENT_SUMS 1\n'+delta)]
    dense = kernel('badger_dense8', 'x w sc bias', 'y')
    fused = kernel('badger_recurrent_inject_sums', 'x w sc bias hyper inject sums', 'updated')

    @mx.compile
    def inject(h, y, gate):
        return h + y * (2 * mx.sigmoid(gate / 4))

    mx.random.seed(617)
    half = mx.float16
    d, hidden = 6144, 2560
    ks, dk, dv, hk, hv = 4, 128, 128, 16, 48
    c = 2 * hk * dk + hv * dv
    weights = mx.quantize(mx.random.normal((hidden, d)).astype(half) / 80, group_size=64, bits=8)

    def r(*shape):
        return mx.random.uniform(-0.5, 0.5, shape, dtype=half)

    checked = 0
    for n in range(2, 9):
        for pack in (0, 1):
            inputs = [r(n, c+pack*hv*(dv+2)), r(n,d), r(n,hv), r(n,hv), r(ks-1,c), r(c,ks),
                      r(hv), r(hv), r(hv,dv,dk).astype(mx.float32), r(dv),
                      mx.array([1/dk, dk**-0.5]), mx.array([1e-6/dk, 1e-6]), mx.array([0])]
            h = r(n,4,hidden)
            gate = r(n,324)*10
            mx.eval(*inputs, *weights, h, gate)

            def run(flag, stride=324, verify=False):
                out = steps[flag](
                    inputs=inputs, template=[("T", half), ("HK", hk), ("HV", hv), ("DK", dk), ("DV", dv),
                                              ("KS", ks), ("S", n), ("SPLIT", 1), ("PACK", pack),
                                              ("COMPACT", 1), ("TREE", 0), ("Q", mx.float32)],
                    grid=(1024*hv,1,1), threadgroup=(1024,1,1),
                    output_shapes=[(n,d), (ks-1,c), (hv,dv,dk), (n-1,ks-1,c), (n-1,hv,dk+dv+1)]
                                  + ([(n,d//8)] if flag else []),
                    output_dtypes=[half,half,mx.float32,half,mx.float32] + ([mx.float32] if flag else []))
                params = [("T", half), ("D", d), ("S", n)]
                dispatch = dict(grid=(32*hidden,1,1), threadgroup=(64,1,1), output_dtypes=[half])
                if flag:
                    values = gate if stride == 324 else gate[...,320:]
                    y = fused(inputs=[out[0],*weights,h,values,out[5]], output_shapes=[h.shape],
                              template=params+[("STRIDE",stride)], **dispatch)[0]
                else:
                    z = dense(inputs=[out[0],*weights], output_shapes=[(n,1,hidden)],
                              template=params+[("N",hidden),("ACT",0)], **dispatch)[0]
                    y = inject(h,z,gate[...,320:,None])
                return [*out[:5],y] if verify else y

            ref = run(0, verify=True)
            for stride in (4,324):
                val = run(1, stride, True)
                for i, (a,b) in enumerate(zip(ref,val)):
                    if not mx.array_equal(a.view(mx.uint16),b.view(mx.uint16)).item():
                        raise AssertionError((n,pack,stride,i))
                checked += val[-1].size
            if pack and bench:
                times = [[],[]]
                for t in range(16):
                    for flag in (t%2, 1-t%2):
                        batch = [run(flag) for _ in range(12)]
                        start = perf_counter()
                        mx.eval(*batch)
                        if t >= 2:
                            times[flag].append((perf_counter()-start)*1e6/len(batch))
                print(n, "rows, median us (separate, fused)", *[round(median(t),2) for t in times],flush=True)
    print("Matched all states plus", checked, "FP16 residual values")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--kernels', type=Path, required=True)
    parser.add_argument('--bench',action='store_true')
    args = parser.parse_args()
    check(args.kernels,args.bench)
