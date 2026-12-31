"""Validate packed Metal tree outputs against independent paths and FP32 attention."""
import argparse
from pathlib import Path

import mlx.core as mx
from verify_delta import kernel


def check(source):
    mx.random.seed(623)
    delta = kernel(source, "verify_tree_delta")
    attention = mx.fast.metal_kernel(
        name="verify_tree_attention",
        input_names="q pastK pastV k v tree offset scale blocks".split(),
        output_names=["out"],
        source=source.read_text().split('name: "badger_tree_attention"')[1]
        .split('source: """')[1].split('"""')[0],
    )
    hk, hv, d = 16, 48, 128
    c = (2*hk + hv)*d
    half = mx.float16

    def rand(*shape):
        return mx.random.uniform(-0.5, 0.5, shape, dtype=half)

    for lengths in ([3, 1], [5, 3], [8, 4, 3, 1]):
        paths = []
        rows = []
        for i, width in enumerate(lengths):
            start = len(rows)
            paths.append(list(range(i)) + list(range(start, start+width)))
            for t in range(start, start+width):
                parent = i-1 if t == start else t-1
                restore = -1
                if t == start and i:
                    restore = len(lengths)+i-1
                    rows[parent][2] = restore
                mask = (0 if parent < 0 else rows[parent][3]) | (1 << t)
                rows.append([parent, restore, i if t == start+width-1 else -1, mask])
        n = len(rows)
        table = mx.array(rows)
        for packed in [0, 1]:
            projections = [rand(n, c+packed*hv*(d+2)), rand(n, hv*d), rand(n,hv), rand(n,hv)]
            base = [rand(3,c), rand(c,4), rand(hv), rand(hv),
                    rand(hv,d,d).astype(mx.float32), rand(d),
                    mx.array([1/d, d**-0.5]), mx.array([1e-6/d, 1e-6])]

            def run(ids=None):
                tree = ids is None
                s = n if tree else len(ids)
                saved = s if tree else s-1
                inputs = projections if tree else [x[mx.array(ids)] for x in projections]
                return delta(
                    inputs=inputs+base+[table],
                    template=[("T", half), ("HK", hk), ("HV", hv), ("DK", d), ("DV", d),
                              ("KS", 4), ("S", s), ("SPLIT", 1), ("PACK", packed),
                              ("COMPACT", 1), ("TREE", int(tree)), ("Q", half if tree else mx.float32)],
                    grid=(1024*hv,1,1), threadgroup=(1024,1,1),
                    output_shapes=[(s,hv*d), (3,c), (2*len(paths)-1 if tree else 1,hv,d,d),
                                   (saved,3,c), (saved,hv,2*d+1)],
                    output_dtypes=[half,half,mx.float32,half,mx.float32])
            result = run()
            for i, ids in enumerate(paths):
                serial = run(ids)
                for a,b in [(result[0][mx.array(ids)],serial[0]),
                            (result[2][i],serial[2][0]), (result[3][ids[-1]], serial[1]),
                            (result[3][mx.array(ids[:-1])],serial[3]),
                            (result[4][mx.array(ids[:-1])],serial[4])]:
                    if not mx.array_equal(a,b).item():
                        raise AssertionError((n,i,packed,a.shape,mx.max(mx.abs(a-b)).item()))
        for offset in [1, 31, 2040, 2045, 3091]:
            q = rand(1,24,n,256)
            pk,pv = rand(1,2,3328,256),rand(1,2,3328,256)
            k,v = rand(1,2,n,256),rand(1,2,n,256)
            kb = 512 if offset > 2040 else 0
            # Include selected blocks straddling the old / new KV boundary.
            blocks = []
            for row in rows:
                end = (offset + row[3].bit_count())//4
                blocks.append(list(reversed(range(max(0, end-kb), max(end,kb)))))
            top = mx.array(blocks) if kb else mx.array([0])
            y = attention(inputs=[q,pk,pv,k,v,table,mx.array([offset]),mx.array([1/16]),top],
                          template=[("T",half), ("H",24), ("KV",2), ("D",256), ("S",n), ("KB",kb), ("R",4)],
                          grid=(256*24,n,1),threadgroup=(256,1,1),
                          output_shapes=[(n,24,256)],output_dtypes=[half])[0]
            for t,row in enumerate(rows):
                visible = mx.array([j for j in range(n) if row[3] & (1<<j)])
                keys,values = [mx.concatenate([past[0,:,:offset], mx.take(new[0],visible,axis=1)],axis=1)
                               for past,new in [(pk,k),(pv,v)]]
                if kb:
                    count = keys.shape[1]
                    selected = [4*b+i for b in blocks[t] if b < count//4 for i in range(4)]
                    selected.extend(range(count//4*4, count))
                    keys,values = [mx.take(x,mx.array(selected),axis=1) for x in (keys,values)]
                query = q[0,:,t].reshape(2,12,256).astype(mx.float32)
                logits = query @ keys.astype(mx.float32).swapaxes(1,2) / 16
                ref = (mx.softmax(logits,axis=-1) @ values.astype(mx.float32)).reshape(24,256)
                if not mx.allclose(y[t].astype(mx.float32), ref, atol=0.0003, rtol=0.002).item():
                    raise AssertionError((n,offset,t,mx.max(mx.abs(y[t]-ref)).item()))
        print(n, "rows passed recurrent, rollback and attention checks", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernels", type=Path)
    check(parser.parse_args().kernels)

