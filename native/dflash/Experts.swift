import Foundation
import MLX
import MLXLMCommon
import MLXNN

// One SIMD group computes both affine 8-bit projections for a row.
// Routes 0...9 are selected by the router. Route 10 is the shared expert.
private let fused = MLXFast.metalKernel(
  name: "badger_gate_up",
  inputNames: [
    "x", "ids", "gateW", "gateS", "gateB", "upW", "upS", "upB", "gw2", "gs2", "gb2", "uw2", "us2",
    "ub2",
  ],
  outputNames: ["y"],
  source: """
    uint t = thread_position_in_grid.y;
    uint lane = thread_position_in_grid.x % 32;
    uint row = thread_position_in_grid.x / 32;
    uint route = row / 512;
    uint expertRow = (route==10 ? 0u : ids[t*10+route]) * 512 + row % 512;
    float g = 0, u = 0;
    for (uint i = lane * 8; i < 2048; i += 256) {
        uint pos = expertRow * 2048 + i;
        uint idx = pos / 64;
        float4 a = float4(((const device half4*)x)[t*512+i/4]);
        float4 b = float4(((const device half4*)x)[t*512+i/4+1]);
        float sum = dot(a+b,float4(1));
        const device uchar4* gw = (const device uchar4*) (route==10 ? gw2 : gateW) + pos/4;
        const device uchar4* uw = (const device uchar4*) (route==10 ? uw2 : upW) + pos/4;
        g += float((route==10 ? gs2 : gateS)[idx]) * (dot(a,float4(gw[0]))+dot(b,float4(gw[1]))) + float((route==10 ? gb2 : gateB)[idx])*sum;
        u += float((route==10 ? us2 : upS)[idx]) * (dot(a,float4(uw[0]))+dot(b,float4(uw[1]))) + float((route==10 ? ub2 : upB)[idx])*sum;
    }
    half gate = half(simd_sum(g)), up = half(simd_sum(u));
    if (lane == 0) y[t*11*512+row] = (gate * half(1.0f/(1.0f+metal::exp(-float(gate))))) * up;
    """)

// Four adjacent rows share each activation load. One scale per 64 weights,
// so each 512-wide row advances eight scales and 128 uchar4 packs.
private let downKernel = MLXFast.metalKernel(
  name: "badger_4_down",
  inputNames: ["x", "ids", "w", "s", "b", "w2", "s2", "b2"], outputNames: ["y"],
  source: """
    uint t = thread_position_in_grid.y;
    uint lane = thread_position_in_grid.x % 32;
    uint row = thread_position_in_grid.x / 32 * 4;
    uint route = row / 2048;
    uint expertRow = (route==10 ? 0u : ids[t*10+route]) * 2048 + row % 2048;
    float out0 = 0;
    float out1 = 0;
    float out2 = 0;
    float out3 = 0;
    for (uint i = lane * 8; i < 512; i += 256) {
        uint pos = expertRow * 512 + i;
        uint idx = pos / 64;
        const device half4* v = (const device half4*)x + (t*11*512+route*512+i)/4;
        float4 a = float4(v[0]), c = float4(v[1]);
        const device uchar4* ww = (const device uchar4*) (route==10 ? w2 : w) + pos/4;
        out0 += float((route==10 ? s2 : s)[idx+0]) * (dot(a,float4(ww[0]))+dot(c,float4(ww[1]))) + float((route==10 ? b2 : b)[idx+0])*dot(a+c,float4(1));
        out1 += float((route==10 ? s2 : s)[idx+8]) * (dot(a,float4(ww[128]))+dot(c,float4(ww[129]))) + float((route==10 ? b2 : b)[idx+8])*dot(a+c,float4(1));
        out2 += float((route==10 ? s2 : s)[idx+16]) * (dot(a,float4(ww[256]))+dot(c,float4(ww[257]))) + float((route==10 ? b2 : b)[idx+16])*dot(a+c,float4(1));
        out3 += float((route==10 ? s2 : s)[idx+24]) * (dot(a,float4(ww[384]))+dot(c,float4(ww[385]))) + float((route==10 ? b2 : b)[idx+24])*dot(a+c,float4(1));
    }
    half val0 = half(simd_sum(out0));
    half val1 = half(simd_sum(out1));
    half val2 = half(simd_sum(out2));
    half val3 = half(simd_sum(out3));
    if (lane == 0) y[t*11*2048+row+0] = val0;
    if (lane == 0) y[t*11*2048+row+1] = val1;
    if (lane == 0) y[t*11*2048+row+2] = val2;
    if (lane == 0) y[t*11*2048+row+3] = val3;
    """)

// Two affine 4-bit weights per byte, low nibble first.
private let fused4 = MLXFast.metalKernel(
  name: "badger_gate_up4",
  inputNames: [
    "x", "ids", "gateW", "gateS", "gateB", "upW", "upS", "upB", "gw2", "gs2", "gb2", "uw2", "us2",
    "ub2",
  ],
  outputNames: ["y"],
  source: """
    uint lane = thread_position_in_grid.x % 32;
    uint row = thread_position_in_grid.x / 32;
    uint route = row / 512;
    uint expertRow = (route==10 ? 0u : ids[route]) * 512 + row % 512;
    float g = 0, u = 0;
    for (uint i = lane * 8; i < 2048; i += 256) {
        uint pos = expertRow * 2048 + i;
        uint idx = pos / 64;
        float4 a = float4(((const device half4*)x)[i/4]);
        float4 b = float4(((const device half4*)x)[i/4+1]);
        float sum = dot(a+b,float4(1));
        float4 even = float4(a.xz,b.xz);
        float4 odd = float4(a.yw,b.yw) * 0.0625f;
        const device uchar4* gw = (const device uchar4*) (route==10 ? gw2 : gateW) + pos/8;
        const device uchar4* uw = (const device uchar4*) (route==10 ? uw2 : upW) + pos/8;
        g += float((route==10 ? gs2 : gateS)[idx]) * (dot(even,float4(gw[0]&uchar4(15)))+dot(odd,float4(gw[0]&uchar4(240)))) + float((route==10 ? gb2 : gateB)[idx])*sum;
        u += float((route==10 ? us2 : upS)[idx]) * (dot(even,float4(uw[0]&uchar4(15)))+dot(odd,float4(uw[0]&uchar4(240)))) + float((route==10 ? ub2 : upB)[idx])*sum;
    }
    half gate = half(simd_sum(g)), up = half(simd_sum(u));
    if (lane == 0) y[row] = (gate * half(1.0f/(1.0f+metal::exp(-float(gate))))) * up;
    """)

private let downKernel4 = MLXFast.metalKernel(
  name: "badger_down4",
  inputNames: ["x", "ids", "w", "s", "b", "w2", "s2", "b2"], outputNames: ["y"],
  source: """
    uint lane = thread_position_in_grid.x % 32;
    uint row = thread_position_in_grid.x / 32 * 2;
    uint route = row / 2048;
    uint expertRow = (route==10 ? 0u : ids[route]) * 2048 + row % 2048;
    float out = 0, out2 = 0;
    for (uint i = lane * 8; i < 512; i += 256) {
        uint pos = expertRow * 512 + i;
        uint idx = pos / 64;
        const device half4* v = (const device half4*)x + (route*512+i)/4;
        float4 a = float4(v[0]), c = float4(v[1]);
        const device uchar4* ww = (const device uchar4*) (route==10 ? w2 : w) + pos/8;
        float4 even = float4(a.xz,c.xz);
        float4 odd = float4(a.yw,c.yw) * 0.0625f;
        out += float((route==10 ? s2 : s)[idx]) * (dot(even,float4(ww[0]&uchar4(15)))+dot(odd,float4(ww[0]&uchar4(240)))) + float((route==10 ? b2 : b)[idx])*dot(a+c,float4(1));
        out2 += float((route==10 ? s2 : s)[idx+8]) * (dot(even,float4(ww[64]&uchar4(15)))+dot(odd,float4(ww[64]&uchar4(240)))) + float((route==10 ? b2 : b)[idx+8])*dot(a+c,float4(1));
    }
    half val = half(simd_sum(out));
    half val2 = half(simd_sum(out2));
    if (lane == 0) { y[row] = val; y[row+1] = val2; }
    """)

// Sort positive FP16 probabilities by bit pattern with the expert index
// as a deterministic tie breaker. Each of 32 lanes owns 16 candidates.
private let routeKernel = MLXFast.metalKernel(
  name: "badger_route", inputNames: ["logits"], outputNames: ["ids", "scores"],
  source: """
    uint t = thread_position_in_grid.y; uint lane = thread_position_in_grid.x;
    float p[16], peak = -INFINITY;
    for(int i=0;i<16;i++) {
        p[i]=float(logits[t*512+i*32+lane]);
        peak=max(peak,p[i]);
    }
    peak=simd_max(peak);
    float denom=0;
    for(int i=0;i<16;i++) {
        p[i]=metal::exp(p[i]-peak);
        denom+=p[i];
    }
    denom=simd_sum(denom);
    uint keys[16];
    for(uint i=0;i<16;i++) keys[i]=(uint(as_type<ushort>(half(p[i]/denom)))<<10) + i*32+lane+1;
    float sum=0;
    half chosen[10];
    for(int i=9;i>=0;i--) {
        uint best=0;
        for(int j=0;j<16;j++) best=max(best,keys[j]);
        best=simd_max(best);
        chosen[i]=as_type<half>(ushort(best>>10));
        sum+=float(chosen[i]);
        if(lane==0) ids[t*10+i]=(best-1)&511;
        for(int j=0;j<16;j++) keys[j]=keys[j]==best?0:keys[j];
    }
    if(lane==0) for(int i=0;i<10;i++) scores[t*10+i]=chosen[i]/half(sum);
    """)
private let combine = MLXFast.metalKernel(
  name: "badger_mix", inputNames: ["bank", "score", "resid", "sharedGate"], outputNames: ["y"],
  source: """
    uint t=thread_position_in_grid.y; uint j=thread_position_in_grid.x;
    float sum=0;
    for(uint i=0;i<10;i++) sum+=float(half(bank[t*11*2048+i*2048+j]*score[t*10+i]));
    half shared=bank[t*11*2048+20480+j]*half(1.0f/(1.0f+metal::exp(-float(sharedGate[t]))));
    y[t*2048+j]=resid[t*2048+j]+(half(sum)+shared);
    """)

struct ExpertLayer {
  let four: Bool
  let norm: RMSNorm
  let router: Linear
  let sharedGate: Linear
  let up: [MLXArray]
  let down: [MLXArray]
  init(_ i: Int, _ m: [String: Module], _ w: [String: MLXArray]) throws {
    let p = "model.layers.\(i)."
    guard let n = m[p + "post_attention_layernorm"] as? RMSNorm,
      let r = m[p + "mlp.gate"] as? Linear,
      let sg = m[p + "mlp.shared_expert_gate"] as? Linear
    else { throw Failure.unsupportedModel }
    let packed = w[p + "mlp.switch_mlp.gate_proj.weight"]?.shape.last == 256
    four = packed
    norm = n
    router = r
    sharedGate = sg
    func collect(_ projections: [String]) throws -> [MLXArray] {
      var a = [MLXArray]()
      for bank in ["switch_mlp", "shared_expert"] {
        for proj in projections {
          let (n, k) = proj == "down_proj" ? (2048, 512) : (512, 2048)
          for part in ["weight", "scales", "biases"] {
            let shape = (bank == "switch_mlp" ? [512] : []) + [n, k / (part == "weight" ? (packed ? 8 : 4) : 64)]
            guard let v = w[p + "mlp." + bank + "." + proj + "." + part], v.shape == shape,
              v.dtype == (part == "weight" ? .uint32 : .float16)
            else { throw Failure.unsupportedModel }
            a.append(v)
          }
        }
      }
      return a
    }
    up = try collect(["gate_proj", "up_proj"])
    down = try collect(["down_proj"])
  }
  func callAsFunction(_ r: MLXArray) -> MLXArray {
    let x = norm(r)
    let count = r.size / 2048
    precondition(!four || count == 1)
    let routes = routeKernel(
      [router(x)], grid: (32, count, 1), threadGroup: (32, 1, 1), outputShapes: [[count,10], [count,10]],
      outputDTypes: [.uint32, .float16])
    let h = (four ? fused4 : fused)(
      [x, routes[0]] + up, grid: (512 * 11 * (four ? 32 : 32), count, 1), threadGroup: (64, 1, 1),
      outputShapes: [[count,11, 512]], outputDTypes: [.float16])[0]
    let z = (four ? downKernel4 : downKernel)(
      [h, routes[0]] + down, grid: (2048 * 11 * (four ? 16 : 8), count, 1), threadGroup: (64, 1, 1),
      outputShapes: [[count,11, 2048]], outputDTypes: [.float16])[0]
    return combine(
      [z, routes[1], r, sharedGate(x)], grid: (2048, count, 1), threadGroup: (128, 1, 1),
      outputShapes: [[1, count, 2048]], outputDTypes: [.float16])[0]
  }
}
