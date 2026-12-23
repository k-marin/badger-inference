import MLX
import MLXNN

// Each SIMD group owns one 128-component Q, K or V head. The four
// convolution taps consume three saved rows followed by the new projection.
private let prepareDelta = MLXFast.metalKernel(
  name: "badger_delta_in", inputNames: ["mixed", "ba", "state", "conv", "alog", "dt"],
  outputNames: ["q", "k", "v", "gamma", "beta", "nextState"],
  source: """
    uint t=thread_position_in_grid.x;
    uint head=t/32;
    uint lane=t%32;
    uint src=(head<16 ? head*768 : head<32 ? (head-16)*768+128 : ((head-32)/2)*768+256+(head%2)*128);
    float values[4];
    float ss=0;
    for(uint j=0;j<4;j++) {
        uint d=lane+32*j;
        uint offset=head*128+d;
        half cur=mixed[src+d];
        half a=state[offset], b=state[8192+offset], c=state[16384+offset];
        nextState[offset]=b;
        nextState[offset+8192]=c;
        nextState[offset+16384]=cur;
        uint p=offset*4;
        half y=half(float(a)*conv[p]+float(b)*conv[p+1]+float(c)*conv[p+2]+float(cur)*conv[p+3]);
        half z=y*half(1.f/(1.f+metal::exp(-float(y))));
        values[j]=float(z);
        ss+=float(z)*float(z);
    }
    if(head<32) {
        float inv=metal::rsqrt((simd_sum(ss)+1e-6f)/128.f);
        for(uint j=0;j<4;j++) {
            uint offset=(head%16)*128+lane+j*32;
            half val=half(values[j]*inv);
            if(head<16) q[offset]=float(val*half(1.f/128.f));
            else k[offset]=float(val*half(0.0883883476483f));
        }
        if(lane==0) {
            uint b=(head/2)*4+(head%2);
            float u=float(half(ba[b+2]+dt[head]));
            half sp=half(max(0.f,u)+metal::log(1.f+metal::exp(-abs(u))));
            gamma[head]=metal::exp(-metal::exp(float(alog[head]))*float(sp));
            beta[head]=float(half(1.f/(1.f+metal::exp(-float(ba[b])))));
        }
    } else {
        for(uint j=0;j<4;j++) v[(head-32)*128+lane+j*32]=half(values[j]);
    }
    """)

private let finishDelta = MLXFast.metalKernel(
  name: "badger_delta_out", inputNames: ["values", "mixed", "norm"], outputNames: ["y"],
  source: """
    uint t=thread_position_in_grid.x;
    uint head=t/32, lane=t%32;
    uint src=(head/2)*768+512+(head%2)*128;
    float ss=0;
    for(uint j=0;j<4;j++) {
        float a=float(half(values[head*128+lane+j*32]));
        ss+=a*a;
    }
    float inv=metal::rsqrt(simd_sum(ss)/128.f+1e-6f);
    for(uint j=0;j<4;j++) {
        uint d=lane+j*32;
        uint i=head*128+d;
        float z=float(mixed[src+d]);
        half a=half(float(half(values[i]))*inv*float(norm[d]));
        y[i]=half(float(a)*z/(1.f+metal::exp(-z)));
    }
    """)

struct DeltaLayer {
  let qkvz: Linear
  let ba: Linear
  let out: Linear
  let conv, alog, dt, norm: MLXArray

  init(_ i: Int, _ m: [String: Module], _ w: [String: MLXArray]) throws {
    let p = "model.layers.\(i).linear_attn."
    guard let a = m[p + "in_proj_qkvz"] as? Linear, let b = m[p + "in_proj_ba"] as? Linear,
      let c = m[p + "out_proj"] as? Linear,
      let cv = w[p + "conv1d.weight"], cv.shape == [8192, 4, 1],
      let l = w[p + "A_log"], l.shape == [32],
      let d = w[p + "dt_bias"], d.shape == [32],
      let n = w[p + "norm.weight"], n.shape == [128]
    else { throw Failure.unsupportedModel }
    qkvz = a
    ba = b
    out = c
    conv = cv
    alog = l
    dt = d
    norm = n
  }
  func step(_ x: MLXArray, _ history: MLXArray, _ state: MLXArray) -> (MLXArray, MLXArray, MLXArray)
  {
    let mixed = qkvz(x)
    let a = prepareDelta(
      [mixed, ba(x), history, conv, alog, dt], grid: (2048, 1, 1), threadGroup: (64, 1, 1),
      outputShapes: [
        [1, 1, 16, 128], [1, 1, 16, 128], [1, 1, 32, 128], [1, 1, 32], [1, 1, 32], [1, 3, 8192],
      ],
      outputDTypes: [.float32, .float32, .float16, .float32, .float32, .float16])
    let (v, s) = MLXFast.gatedDeltaUpdate(
      queries: a[0], keys: a[1], values: a[2], gamma: a[3], beta: a[4], initialState: state)
    let z = finishDelta(
      [v, mixed, norm], grid: (1024, 1, 1), threadGroup: (64, 1, 1), outputShapes: [[1, 1, 4096]],
      outputDTypes: [.float16])[0]
    return (out(z), a[5], s)
  }
}
