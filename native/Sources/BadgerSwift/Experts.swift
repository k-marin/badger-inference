import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
#if canImport(SwiftMetal)
import SwiftMetal
#endif

struct DownProjection {
  let kernel: MLXFast.MLXFastKernel
  let threads: Int

  func callAsFunction(_ inputs: [MLXArray]) -> MLXArray {
    kernel(inputs, grid: (threads, 1, 1), threadGroup: (64, 1, 1),
           outputShapes: [[11, 2048]], outputDTypes: [.float16])[0]
  }

  init(bits: Int, rows: Int) throws {
    if rows == 0 {
      kernel = bits == 4 ? downKernel4 : downKernel
      threads = 2048 * 11 * (bits == 4 ? 16 : 32)
      return
    }
    #if canImport(SwiftMetal)
    if let plan = AffineExpertGEMV(bits: bits, rows: 2048, columns: 512, routes: 10,
                                  rowsPerGroup: rows) {
      kernel = MLXFast.metalKernel(
        name: "badger_sm_q\(bits)_r\(rows)",
        inputNames: ["x", "ids", "w", "s", "b", "w2", "s2", "b2"], outputNames: ["y"],
        source: plan.source)
      threads = plan.threadCount
      return
    }
    #endif
    throw Failure.swiftMetalUnavailableOrInvalidRows
  }
}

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
        const device uchar4* gw = (const device uchar4*) (route==10 ? gw2 : gateW) + pos/4;
        const device uchar4* uw = (const device uchar4*) (route==10 ? uw2 : upW) + pos/4;
        g += float((route==10 ? gs2 : gateS)[idx]) * (dot(a,float4(gw[0]))+dot(b,float4(gw[1]))) + float((route==10 ? gb2 : gateB)[idx])*sum;
        u += float((route==10 ? us2 : upS)[idx]) * (dot(a,float4(uw[0]))+dot(b,float4(uw[1]))) + float((route==10 ? ub2 : upB)[idx])*sum;
    }
    half gate = half(simd_sum(g)), up = half(simd_sum(u));
    if (lane == 0) y[row] = (gate * half(1.0f/(1.0f+metal::exp(-float(gate))))) * up;
    """)

private let downKernel = MLXFast.metalKernel(
  name: "badger_down",
  inputNames: ["x", "ids", "w", "s", "b", "w2", "s2", "b2"], outputNames: ["y"],
  source: """
    uint lane = thread_position_in_grid.x % 32;
    uint row = thread_position_in_grid.x / 32;
    uint route = row / 2048;
    uint expertRow = (route==10 ? 0u : ids[route]) * 2048 + row % 2048;
    float out = 0;
    for (uint i = lane * 8; i < 512; i += 256) {
        uint pos = expertRow * 512 + i;
        uint idx = pos / 64;
        const device half4* v = (const device half4*)x + (route*512+i)/4;
        float4 a = float4(v[0]), c = float4(v[1]);
        const device uchar4* ww = (const device uchar4*) (route==10 ? w2 : w) + pos/4;
        out += float((route==10 ? s2 : s)[idx]) * (dot(a,float4(ww[0]))+dot(c,float4(ww[1]))) + float((route==10 ? b2 : b)[idx])*dot(a+c,float4(1));
    }
    half val = half(simd_sum(out));
    if (lane == 0) y[row] = val;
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
    uint lane = thread_position_in_grid.x;
    float p[16], peak = -INFINITY;
    for(int i=0;i<16;i++) {
        p[i]=float(logits[i*32+lane]);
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
        if(lane==0) ids[i]=(best-1)&511;
        for(int j=0;j<16;j++) keys[j]=keys[j]==best?0:keys[j];
    }
    if(lane==0) for(int i=0;i<10;i++) scores[i]=chosen[i]/half(sum);
    """)
private let combine = MLXFast.metalKernel(
  name: "badger_mix", inputNames: ["bank", "score", "resid", "sharedGate"], outputNames: ["y"],
  source: """
    uint j=thread_position_in_grid.x;
    float sum=0;
    for(uint i=0;i<10;i++) sum+=float(half(bank[i*2048+j]*score[i]));
    half shared=bank[20480+j]*half(1.0f/(1.0f+metal::exp(-float(sharedGate[0]))));
    y[j]=resid[j]+(half(sum)+shared);
    """)

struct ExpertLayer {
  let projection: DownProjection
  let four: Bool
  let norm: RMSNorm
  let router: Linear
  let sharedGate: Linear
  let up: [MLXArray]
  let down: [MLXArray]
  init(_ i: Int, _ m: [String: Module], _ w: [String: MLXArray],
       q4: DownProjection, q8: DownProjection) throws {
    let p = "model.layers.\(i)."
    guard let n = m[p + "post_attention_layernorm"] as? RMSNorm,
      let r = m[p + "mlp.gate"] as? Linear,
      let sg = m[p + "mlp.shared_expert_gate"] as? Linear
    else { throw Failure.unsupportedModel }
    let packed = w[p + "mlp.switch_mlp.gate_proj.weight"]?.shape.last == 256
    projection = packed ? q4 : q8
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
    let routes = routeKernel(
      [router(x)], grid: (32, 1, 1), threadGroup: (32, 1, 1), outputShapes: [[10], [10]],
      outputDTypes: [.uint32, .float16])
    let h = (four ? fused4 : fused)(
      [x, routes[0]] + up, grid: (512 * 11 * 32, 1, 1), threadGroup: (64, 1, 1),
      outputShapes: [[11, 512]], outputDTypes: [.float16])[0]
    let z = projection([h, routes[0]] + down)
    return combine(
      [z, routes[1], r, sharedGate(x)], grid: (2048, 1, 1), threadGroup: (128, 1, 1),
      outputShapes: [[1, 1, 2048]], outputDTypes: [.float16])[0]
  }
}

// Check the first layer with nonuniform activations, boundary IDs and the shared expert.
func verifyProjections(_ model: Qwen3NextModel, variants: [Int]) throws {
  let layer = try ExpertLayer(
    0, Dictionary(uniqueKeysWithValues: model.namedModules()),
    Dictionary(uniqueKeysWithValues: model.parameters().flattened()),
    q4: DownProjection(bits: 4, rows: 0), q8: DownProjection(bits: 8, rows: 0))
  let activations: [Float] = (0..<5632).map { i in
    let value = (i * 17) % 127 - 63
    return Float(value) / 64
  }
  let x = MLXArray(activations).reshaped(11, 512).asType(.float16)
  let ids = MLXArray([UInt32(511), 0, 128, 4, 32, 10, 7, 91, 332, 465])
  let inputs = [x, ids] + layer.down
  let reference = layer.projection(inputs).asArray(Float.self)
  for rows in variants where rows != 0 {
    let candidate = try DownProjection(bits: layer.four ? 4 : 8, rows: rows)
    let values = candidate(inputs).asArray(Float.self)
    guard values == reference else { throw Failure.projectionMismatch }
  }
}
