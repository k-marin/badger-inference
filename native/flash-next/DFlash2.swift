import Foundation
import MLX
import MLXLLM
import MLXNN

/// Only committed target features enter this cache. The eight noncausal
/// query rows are transient, including the anchor at position zero.
final class DFlash2 {
  struct State {
    var offset = 0
    var kv = [(MLXArray, MLXArray)]()
  }
  var state = State()
  var calibration = Schedule()
  private let weights: [String: MLXArray]
  private let bits = ProcessInfo.processInfo.environment["BADGER_FLASH_DRAFT_Q8"] == "1" ? 8 : 16
  private var packed = [String: (MLXArray, MLXArray, MLXArray?)]()
  private let window = 2048
  private let masks = MLXArray([Int32](repeating: 248077, count: 7))

  // The CLI pins the exact draft file before launching this worker.
  init(_ path: String) throws {
    // Residual magnitudes exceed FP16 range. Preserve the trained BF16 dtype.
    var loaded = try loadArrays(url: URL(fileURLWithPath: path))
    // Pack only draft projections, leaving residuals and the selector in BF16.
    if bits == 8 {
      for name in loaded.keys.sorted() where name.hasSuffix("_proj.weight") || name == "fc.weight" {
        guard let w = loaded[name], w.ndim == 2, w.dim(1) % 64 == 0 else { continue }
        let q = quantized(w, groupSize: 64, bits: bits)
        guard let bias = q.biases else { continue }
        eval(q.wq, q.scales, bias)
        packed[name] = q
        loaded.removeValue(forKey: name)
      }
    }
    weights = loaded
    eval(Array(weights.values))
  }

  private func linear(_ x: MLXArray, _ name: String) -> MLXArray {
    if let q = packed[name + ".weight"] {
      return quantizedMM(x, q.0, scales: q.1, biases: q.2, transpose: true, groupSize: 64, bits: bits)
    }
    return matmul(x, weights[name + ".weight"]!.T)
  }

  private func norm(_ x: MLXArray, _ name: String) -> MLXArray {
    MLXFast.rmsNorm(x, weight: weights[name + ".weight"]!, eps: 1e-6)
  }

  private func heads(_ x: MLXArray, _ name: String, _ count: Int) -> MLXArray {
    linear(x, name).reshaped(1, -1, count, 128).transposed(0, 2, 1, 3)
  }

  private func rotary(_ x: MLXArray, _ name: String, _ offset: Int) -> MLXArray {
    MLXFast.RoPE(norm(x, name), dimensions: 128, traditional: false,
                 base: 10000, scale: 1, offset: offset)
  }

  struct Projection {
    let rows: [MLXArray] // unrotated K and V for each layer
    let count: Int
  }

  private func project(_ features: MLXArray) -> Projection {
    let x = norm(linear(features[0].asType(.bfloat16), "fc"), "hidden_norm")
    var rows = [MLXArray]()
    for i in 0..<5 {
      let a = "layers.\(i).self_attn."
      rows.append(heads(x, a + "k_proj", 8))
      rows.append(heads(x, a + "v_proj", 8))
    }
    return Projection(rows: rows, count: features.dim(1))
  }

  // The last tap is layer 45. Submit its consumers independently of
  // layers 46-47 and the target head. These rows cannot mutate the cache.
  func prepare(_ features: MLXArray) -> Projection {
    Stream.withNewDefaultStream {
      let pending = project(features)
      asyncEval(pending.rows)
      return pending
    }
  }

  func append(_ features: MLXArray) {
    let skip = max(0, features.dim(1) - window)
    commit(project(features[0..., skip...]), kept: features.dim(1) - skip, skip: skip)
  }

  func commit(_ projected: Projection, kept n: Int, skip: Int = 0,
              sibling: (common: Int, split: Int)? = nil) {
    func selected(_ rows: MLXArray) -> MLXArray {
      if let (common, split) = sibling {
        return concatenated([rows[0..., 0..., ..<common],
          rows[0..., 0..., split..<(split + n - common)]], axis: 2)
      }
      return n == projected.count ? rows : rows[0..., 0..., ..<n]
    }
    var updated = [(MLXArray, MLXArray)]()
    for i in 0..<5 {
      let k = rotary(selected(projected.rows[2*i]), "layers.\(i).self_attn.k_norm", state.offset + skip)
      let v = selected(projected.rows[2*i+1])
      if n >= window || state.kv.isEmpty {
        updated.append((k, v))
      } else {
        let (oldK, oldV) = state.kv[i]
        let drop = max(0, oldK.dim(2) + n - window)
        updated.append((concatenated([oldK[0..., 0..., drop...], k], axis: 2),
                        concatenated([oldV[0..., 0..., drop...], v], axis: 2)))
      }
    }
    state = State(offset: state.offset + skip + n, kv: updated)
  }

  private let fused = ProcessInfo.processInfo.environment["BADGER_DFLASH_FUSED"] == "1"

  // One dispatch per phase. Read each group coefficient in place instead
  // of expanding the dynamic projection and materializing shifted rows.
  private static let convolution = MLXFast.metalKernel(
    name: "badger_dflash_conv", inputNames: ["rows", "dynamic", "base", "residual"],
    outputNames: ["filtered"], source: """
      uint i = thread_position_in_grid.x;
      uint channel = i % 2560;
      uint coeff = (i / 2560) * 640 + PHASE * 320 + channel / 16;
      uint offset = PHASE * 5120 + channel;
      T a = T(base[offset] + dynamic[coeff]);
      T b = T(base[offset + 2560] + dynamic[coeff + 160]);
      T value = T(rows[i] * a);
      if (i >= 2560) value = T(value + T(rows[i - 2560] * b));
      if (PHASE) value = T(value + residual[i]);
      filtered[i] = value;
      """)

  // A single projection supplies both the input and residual filters.
  // Each dynamic coefficient modulates sixteen adjacent channels.
  private func sublayer(_ x: MLXArray, _ normName: String, _ conv: String,
                        _ body: (MLXArray) -> MLXArray) -> MLXArray {
    let z = norm(x, normName)
    let dynamic = linear(z, conv + ".kernel_projection").reshaped(8, 2, 2, 160)
    if fused {
      let base = weights[conv + ".base_kernel"]!
      func apply(_ rows: MLXArray, _ phase: Int) -> MLXArray {
        Self.convolution([rows, dynamic, base, x],
          template: [("T", rows.dtype), ("PHASE", phase)],
          grid: (8 * 2560, 1, 1), threadGroup: (256, 1, 1),
          outputShapes: [[8, 2560]], outputDTypes: [rows.dtype])[0]
      }
      return apply(body(apply(z, 0)), 1)
    }
    let kernel = repeated(dynamic, count: 16, axis: 3) + weights[conv + ".base_kernel"]!
    func filter(_ rows: MLXArray, _ phase: Int) -> MLXArray {
      let previous = concatenated([MLXArray.zeros([1, 2560], dtype: rows.dtype), rows[0..<7]])
      return rows * kernel[0..., phase, 0] + previous * kernel[0..., phase, 1]
    }
    return x + filter(body(filter(z, 0)), 1)
  }

  // Request-local cost fit. Seed with eight rounds at either end of the
  // width range so near-identical widths cannot destabilize the slope.
  struct Schedule {
    private let exponent = Double(ProcessInfo.processInfo.environment["BADGER_DFLASH_POWER"] ?? "") ?? 1.5
    private var weight = 16.0
    private var meanWidth = 4.5
    private var meanMS = 31.7
    private var variance = 100.0
    private var covariance = 260.0
    private var hits = [Double](repeating: 0, count: 10)
    private var trials = [Double](repeating: 0, count: 10)
    var slope: Double { min(meanMS * 0.9 / meanWidth, max(0.1, covariance / variance)) }
    var overhead: Double { meanMS - slope * meanWidth }

    // Calibration lives with the loaded model. Store aggregate timings and
    // confidence bins only. Ignore first-use compilation for each width.
    private var costs = [Double](repeating: 0, count: 17)
    private var observations = [Int](repeating: 0, count: 17)
    private var byDepth = [Double](repeating: 0, count: 70)
    private var seen = [Double](repeating: 0, count: 70)
    var samples: Int { observations.reduce(0,+) }

    mutating func record(rows: Int, scores: ArraySlice<Int32>, accepted: Int, ms: Double) {
      guard (2...16).contains(rows), ms.isFinite, ms > 0 else { return }
      let estimate = cost(rows)
      if observations[rows] > 0 {
        let bounded = min(estimate * 1.5, max(estimate * 0.5, ms))
        costs[rows] += (bounded - costs[rows]) / Double(min(32, observations[rows]))
      }
      observations[rows] += 1
      for (i, score) in scores.prefix(min(7, accepted+1)).enumerated() {
        let bin = i*10 + min(9, max(0, Int(score)/1000))
        seen[bin] += 1
        if i < accepted { byDepth[bin] += 1 }
      }
    }

    func cost(_ rows: Int) -> Double {
      let prior = overhead + slope * Double(rows-1)
      let count = Double(max(0, observations[rows]-1))
      return (prior * 8 + costs[rows]*count)/(8+count)
    }

    func chance(_ score: Int32, depth: Int) -> Double {
      let bin = depth*10 + min(9, max(0, Int(score)/1000))
      return (32 * probability(score) + byDepth[bin]) / (32 + seen[bin])
    }

    mutating func observe(_ scores: ArraySlice<Int32>, accepted: Int, ms: Double) {
      guard scores.count >= 2, ms > 0, ms.isFinite else { return }
      let width = Double(scores.count)
      let estimate = overhead + slope * width
      // Bound stalls and first-use shader compilation. Decay older samples
      // so increasing attention cost can change the selected width.
      let elapsed = min(estimate * 1.5, max(estimate * 0.5, ms))
      weight = weight * 0.99 + 1
      let dx = width - meanWidth
      meanWidth += dx / weight
      meanMS += (elapsed - meanMS) / weight
      variance = 0.99 * variance + dx * (width - meanWidth)
      covariance = 0.99 * covariance + dx * (elapsed - meanMS)
      // Candidates beyond a mismatch have no observed target label.
      for (i, score) in scores.prefix(accepted + 1).enumerated() {
        let bin = min(9, Int(score) / 1000)
        trials[bin] += 1
        if i < accepted { hits[bin] += 1 }
      }
    }

    func probability(_ score: Int32) -> Double {
      let bin = min(9, Int(score) / 1000)
      let p = Double(score) / 10000
      let prior = exponent == 1.5 ? p * sqrt(p) : pow(p, exponent)
      return (32 * prior + hits[bin]) / (32 + trials[bin])
    }
  }

  // Rank each prefix by expected emitted tokens per millisecond.
  // M5 Max measurements with all ten experts: roughly 20 ms per round
  // plus 2.6 ms per proposal. Temper the top-16 probabilities to account
  // for overconfidence. The target still verifies every selected row.
  static func depth(_ probabilities: ArraySlice<Int32>, limit: Int, schedule: Schedule = Schedule()) -> Int {
    guard limit > 2 else { return limit }
    var winner = 2
    var best = 0.0
    var survival = 1.0
    var expected = 1.0  // The already verified anchor.
    for (i, score) in probabilities.prefix(limit).enumerated() {
      survival *= schedule.chance(score, depth: i)
      expected += survival
      let rate = expected / schedule.cost(i+2)
      if i >= 1 && rate > best {
        best = rate
        winner = i + 1
      }
    }
    return winner
  }

  // One SIMD group scores one of the sixteen candidates. Keep the entire
  // predecessor chain on-device, including the probability of each winner.
  private static let selectPath = MLXFast.metalKernel(
    name: "badger_dflash_path",
    inputNames: ["first", "ids", "scores", "projection", "before", "after"],
    outputNames: ["result"], source: """
      uint lane = thread_index_in_simdgroup;
      uint candidate = simdgroup_index_in_threadgroup;
      threadgroup float adjusted[16];
      threadgroup int previous, runner[3];
      threadgroup float sibling[3][16];
      if (!candidate && !lane) {
        previous = first[0];
        if (TREE) for (int j = 29; j < 71; ++j) result[j] = 0;
        result[0] = first[0];
      }
      for (int i = 0; i < 7; ++i) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int id = ids[16*i + candidate];
        float acc = 0, alt[3] = {0,0,0};
        for (int j = lane; j < 256; j += 32) {
          float pair = float(after[id*256+j]) * float(projection[i*256+j]);
          acc += pair * float(before[previous*256+j]);
          if (TREE) for (int b = 0; b < min(i, 3); ++b)
            alt[b] += pair * float(before[runner[b]*256+j]);
        }
        float edge = simd_sum(acc);
        if (TREE) for (int b = 0; b < min(i, 3); ++b) {
          float other = simd_sum(alt[b]);
          if (!lane) sibling[b][candidate] = float(scores[16*i+candidate]) + other;
        }
        if (!lane) adjusted[candidate] = float(scores[16*i+candidate]) + edge;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!candidate) {
          float v = lane < 16 ? adjusted[lane] : -INFINITY;
          float best = simd_max(v);
          uint winner = simd_min(v == best ? lane : 16u);
          float mass = simd_sum(fast::exp(v - best));
          if (TREE) {
            float second = simd_max(lane == winner ? -INFINITY : v);
            uint pick = simd_min(lane != winner && v == second ? lane : 16u);
            for (int b = 0; b < min(i, 3); ++b) {
              float u = lane < 16 ? sibling[b][lane] : -INFINITY;
              float top = simd_max(u);
              uint next = simd_min(u == top ? lane : 16u);
              float sum = simd_sum(fast::exp(u - top));
              if (!lane) {
                runner[b] = ids[16*i + min(next, 15u)];
                result[29+7*b+i] = runner[b];
                result[50+7*b+i] = isfinite(sum) ? int(10000.0f/max(sum,1.0f)) : 0;
              }
            }
            if (!lane) {
              int id2 = ids[16*i + min(pick, 15u)];
              if (i < 3) runner[i] = id2;
              result[15+i] = id2;
              result[22+i] = isfinite(mass) ? int(10000.0f * fast::exp(second-best) / max(mass, 1.0f)) : 0;
            }
          }
          if (!lane) {
            previous = ids[16*i + min(winner, 15u)];
            result[i+1] = previous;
            result[i+8] = isfinite(mass) ? int(10000.0f / max(mass, 1.0f)) : 0;
          }
        }
      }
      """)

  func propose(_ model: Qwen4ExpModel, anchor: Int32, confidence: Bool, tree: Bool = false) -> MLXArray {
    let first = MLXArray([anchor])
    var x = model.draftEmbedding(concatenated([first, masks])).asType(.bfloat16)
    for i in 0..<5 {
      let l = "layers.\(i)."
      let a = l + "self_attn."
      x = sublayer(x, l + "input_layernorm", l + "attention_conv") { h in
        let q = rotary(heads(h, a + "q_proj", 32), a + "q_norm", state.offset)
        let k = rotary(heads(h, a + "k_proj", 8), a + "k_norm", state.offset)
        let v = heads(h, a + "v_proj", 8)
        let (ck, cv) = state.kv[i]
        let y = MLXFast.scaledDotProductAttention(
          queries: q, keys: concatenated([ck, k], axis: 2),
          values: concatenated([cv, v], axis: 2), scale: 1 / sqrt(Float(128)), mask: .none)
        return linear(y.transposed(0, 2, 1, 3).reshaped(8, 4096), a + "o_proj")
      }
      x = sublayer(x, l + "post_attention_layernorm", l + "mlp_conv") { h in
        let gate = linear(h, l + "mlp.gate_proj")
        let up = linear(h, l + "mlp.up_proj")
        return linear(silu(gate) * up, l + "mlp.down_proj")
      }
    }

    let h = norm(x[1...], "norm")
    let logits = model.draftLogits(h.asType(.float16))
    let local = argPartition(-logits, kth: 15, axis: 1)[0..., 0..<16].asType(.int32)
    let scores = takeAlong(logits, local, axis: 1)
    // Map compact indices back before predecessor/successor codebook lookups.
    let skip = model.vocabularySize - logits.dim(-1)
    let ids = skip == 0 ? local : MLX.where(local .< Int32(65536), local, local + Int32(skip))
    let selector = "candidate_selector."
    let projection = linear(h, selector + "hidden_projection")
    if confidence {
      return Self.selectPath([first, ids, scores, projection,
          weights[selector + "predecessor_codebook"]!, weights[selector + "successor_codebook"]!],
        template: [("TREE", tree ? 1 : 0)], grid: (512, 1, 1), threadGroup: (512, 1, 1),
        outputShapes: [[tree ? 71 : 15]], outputDTypes: [.int32])[0]
    }
    let successors = take(weights[selector + "successor_codebook"]!, ids, axis: 0)
    let edges = successors * projection.expandedDimensions(axis: 1)
    // Greedy path through the top-16 lattice, conditioned on the previous ID.
    var path = [first]
    for i in 0..<7 {
      let prev = take(weights[selector + "predecessor_codebook"]!, path[i], axis: 0)
      let adjusted = scores[i] + (edges[i] * prev).sum(axis: 1)
      path.append(take(ids[i], argMax(adjusted).reshaped(1), axis: 0))
    }
    return concatenated(path)
  }
}
