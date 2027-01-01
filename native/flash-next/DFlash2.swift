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
    // With deferred joins the committed window is prefix followed by kv.
    // Keep both pieces in snapshots, including between commit and propose.
    var prefix = [(MLXArray, MLXArray)]()

    func committed(_ layer: Int) -> (MLXArray, MLXArray) {
      let (k, v) = kv[layer]
      guard !prefix.isEmpty else { return (k, v) }
      // Consecutive commits (e.g. lookup hits) skipped the usual join in propose.
      let (pk, pv) = prefix[layer]
      return (concatenated([pk, k], axis: 2), concatenated([pv, v], axis: 2))
    }
  }
  var state = State()
  var calibration = Schedule()
  private let weights: [String: MLXArray]
  private let bits = ProcessInfo.processInfo.environment["BADGER_FLASH_DRAFT_Q8"] == "1" ? 8 : 16
  private let fusedQKV = ProcessInfo.processInfo.environment["BADGER_DRAFT_QKV"] == "1"
  private let rankedDraft = ProcessInfo.processInfo.environment["BADGER_DRAFT_TOPK"] == "1"
  private let deferKV = ProcessInfo.processInfo.environment["BADGER_DRAFT_KV"] == "1"
  private var packed = [String: (MLXArray, MLXArray, MLXArray?)]()
  private let window = 2048
  private let masks = MLXArray([Int32](repeating: 248077, count: 7))

  // The CLI pins the exact draft file before launching this worker.
  init(_ path: String) throws {
    // Residual magnitudes exceed FP16 range. Preserve the trained BF16 dtype.
    var loaded = try loadArrays(url: URL(fileURLWithPath: path))
    // Join output rows so Q8 groups along the input dimension are unchanged.
    if fusedQKV {
      for i in 0..<5 {
        let a = "layers.\(i).self_attn."
        let rows = ["q", "k", "v"].map { loaded.removeValue(forKey: a + $0 + "_proj.weight")! }
        loaded[a + "qkv_proj.weight"] = concatenated(rows, axis: 0)
      }
    }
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
    if fusedQKV {
      // Committed target features need only K and V. Share the trailing
      // weight rows rather than projecting queries or retaining a second copy.
      let start = 32 * 128
      for i in 0..<5 {
        let a = "layers.\(i).self_attn."
        let qkv = a + "qkv_proj.weight", kv = a + "kv_proj.weight"
        if let q = packed[qkv] {
          packed[kv] = (q.0[start...], q.1[start...], q.2?[start...])
        } else {
          loaded[kv] = loaded[qkv]![start...]
        }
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

  private func queryKeyValue(_ x: MLXArray, _ a: String) -> (MLXArray, MLXArray, MLXArray) {
    if fusedQKV {
      let all = heads(x, a + "qkv_proj", 48)
      return (all[0..., ..<32], all[0..., 32..<40], all[0..., 40...])
    }
    return (heads(x, a + "q_proj", 32), heads(x, a + "k_proj", 8), heads(x, a + "v_proj", 8))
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
      if fusedQKV {
        let kv = heads(x, a + "kv_proj", 16)
        rows.append(kv[0..., ..<8])
        rows.append(kv[0..., 8...])
      } else {
        rows.append(heads(x, a + "k_proj", 8))
        rows.append(heads(x, a + "v_proj", 8))
      }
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
    var prefix = [(MLXArray, MLXArray)]()
    for i in 0..<5 {
      let k = rotary(selected(projected.rows[2*i]), "layers.\(i).self_attn.k_norm", state.offset + skip)
      let v = selected(projected.rows[2*i+1])
      if n >= window || state.kv.isEmpty {
        updated.append((k, v))
      } else {
        let (oldK, oldV) = state.committed(i)
        let drop = max(0, oldK.dim(2) + n - window)
        let pk = oldK[0..., 0..., drop...], pv = oldV[0..., 0..., drop...]
        if deferKV {
          prefix.append((pk, pv))
          updated.append((k, v))
        } else {
          updated.append((concatenated([pk, k], axis: 2), concatenated([pv, v], axis: 2)))
        }
      }
    }
    state = State(offset: state.offset + skip + n, kv: updated, prefix: prefix)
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
    // On the M5 Max the marginal cost of another verification row is
    // lower with column-parallel experts. Leave the sample weight alone
    // so measured schedules can still replace the prior at the usual rate.
    init(columnCost: Bool = ProcessInfo.processInfo.environment["BADGER_COLUMN_COST"] == "1") {
      if columnCost {
        meanMS = 25.5 + 1.84 * meanWidth
        covariance = 1.84 * variance
      }
    }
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
      recordLabels(scores, accepted: accepted)
    }

    // Label only edges whose parent was reached. Alternatives at a reached
    // divergence have a negative label unless the target selected them.
    mutating func recordLabels(_ scores: ArraySlice<Int32>, accepted: Int, offset: Int = 0) {
      for (i, score) in scores.prefix(min(7 - offset, accepted + 1)).enumerated() {
        let bin = (offset + i)*10 + min(9, max(0, Int(score)/1000))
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

    func trimmedChance(_ score: Int32, depth: Int) -> Double {
      // Early errors waste the whole suffix. Temper early confidence more
      // than later scores conditioned on a long run of accepted tokens.
      pow(Double(score) / 10_000, exponent + 0.25 - 0.1 * Double(depth))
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

  // The last target prediction supplies a token without another input row.
  // A proposed stop ID is handled by its predecessor in exactly the same way.
  static func trimmedDepth(_ scores: ArraySlice<Int32>, path: [Int32], limit: Int,
                           remaining: Int, stops: [Int], schedule: Schedule) -> Int {
    var cap = min(limit, max(0, remaining - 1), scores.count, 7)
    if !stops.isEmpty, let stop = path.dropFirst().prefix(cap).firstIndex(where: { stops.contains(Int($0)) }) {
      cap = stop - 1
    }
    guard cap >= 2 else { return cap }
    // Only let a single proposal compete when the first two draft scores
    // (scaled by 10,000) give a joint probability below 0.15.
    let start = scores.startIndex
    let floor = Int64(scores[start]) * Int64(scores[start + 1]) < 15_000_000 ? 1 : 2
    var best = 0.0, survival = 1.0, expected = 1.0
    var winner = floor
    for (i, score) in scores.prefix(cap).enumerated() {
      survival *= schedule.trimmedChance(score, depth: i)
      expected += survival
      let rate = expected / schedule.cost(i + 2)
      if i + 1 >= floor && rate > best {
        best = rate
        winner = i + 1
      }
    }
    return winner
  }

  // Rerank a single path after the scheduler fixes its width. The selector
  // supplies the runner-up and its own conditional continuation at each
  // of the first three positions. No additional target rows are needed.
  struct ConfidenceReranker {
    private var history = [Int32]()
    private var pending: (index: Int, primary: Int32, replacement: Int32)?
    private(set) var changed = 0
    private(set) var reached = 0
    private(set) var wins = 0
    private(set) var losses = 0

    // Prefer the token that followed the longest matching suffix of this
    // request. Discount a single short match and cancel contradictory votes.
    // Only committed tokens can vote. The proposed prefix can be a query.
    private func evidence(_ values: [Int32], at i: Int) -> Double {
      let primary = values[1+i], other = values[15+i]
      let n = history.count
      var longest = 2, votes = 0
      for j in 2..<n where history[j] == primary || history[j] == other {
        var length = 0
        while length < min(j, 8) {
          let token = length <= i ? values[i-length] : history[n-1+i-length]
          if history[j-1-length] != token { break }
          length += 1
        }
        if length > longest { longest = length; votes = 0 }
        if length == longest { votes += history[j] == other ? 1 : -1 }
      }
      if votes == 0 { return 1 }
      let weight = longest >= 3 || abs(votes) >= 2 ? 2.0 : 1.5
      return votes > 0 ? weight : 1 / weight
    }

    mutating func rerank(_ values: inout [Int32], depth: Int, stops: [Int]) {
      pending = nil
      guard values.count == 71, (1...7).contains(depth) else { return }
      if history.last != values[0] { history = [values[0]] }
      func ordinary(_ id: Int32) -> Bool {
        (0..<248044).contains(id) && !stops.contains(Int(id))
      }
      guard values[1...depth].allSatisfy(ordinary) else { return }
      var reach = 1.0, bestGain = 0.0
      for i in 0..<min(3, depth) {
        let first = Double(values[8+i]) / 10000, second = Double(values[22+i]) / 10000
        defer { reach *= first }
        // Ignore remote alternatives even in repetitive sequences.
        guard second >= 0.15, second <= first, second * 2 >= first,
              values[1+i] != values[15+i], ordinary(values[15+i]) else { continue }
        let ids = 29 + 7*i, scores = 50 + 7*i
        guard values[(ids+i+1)..<(ids+depth)].allSatisfy(ordinary) else { continue }
        // Compare expected prefix lengths within the same budget. Discount
        // successor evidence because it shares the same draft hidden states.
        var primary = 1.0, alternate = 1.0, p = 1.0, q = 1.0
        for j in (i+1)..<depth {
          p *= Double(values[8+j]) / 10000
          q *= Double(values[scores+j]) / 10000
          primary += 0.5 * p
          alternate += 0.5 * q
        }
        let prior = history.count >= 3 ? evidence(values, at: i) : 1
        // A close miss on the last proposal has no dependent rows to
        // invalidate. Allow a smaller margin here after the prefix has
        // filled, then back off if verified choices favor the original.
        // Interior swaps must pay for the risk to the whole suffix.
        let terminal = i + 1 == depth && history.count >= 16 && losses <= wins
        let margin = terminal ? 0.90 : 1.10
        let gain = reach * (second * alternate * prior - margin * first * primary)
        if gain > bestGain {
          bestGain = gain
          pending = (i, values[1+i], values[15+i])
        }
      }
      guard let pick = pending else { return }
      changed += 1
      let i = pick.index
      values[1+i] = pick.replacement
      values[8+i] = values[22+i]
      for j in (i+1)..<depth {
        values[1+j] = values[29+7*i+j]
        values[8+j] = values[50+7*i+j]
      }
    }

    mutating func observe(_ verified: ArraySlice<Int32>) {
      if let pick = pending, pick.index < verified.count {
        reached += 1
        let token = verified[verified.startIndex + pick.index]
        if token == pick.replacement { wins += 1 }
        if token == pick.primary { losses += 1 }
      }
      pending = nil
      history.append(contentsOf: verified)
      if history.count > 1024 { history.removeFirst(history.count - 512) }
    }
  }

  // The normal planner maximizes local tokens/ms. A difficult cycle can
  // still buy expensive, low-probability rows at a rate below the rest of
  // the request. Price those rows against recent verified throughput.
  struct ExpertBudget {
    // Eight virtual cycles smooth the rate until we have some history.
    private var emitted = 4.2 * 8
    private var spent = 31.7 * 8

    mutating func record(depth: Int, kept: Int, schedule: Schedule) {
      guard (2...7).contains(depth), (1...(depth+1)).contains(kept) else { return }
      // Use modeled costs, so contention and shader compilation cannot
      // perturb a subsequent token decision.
      emitted = 0.97 * emitted + Double(kept)
      spent = 0.97 * spent + schedule.cost(depth + 1)
    }

    func depth(_ scores: ArraySlice<Int32>, limit: Int, schedule: Schedule) -> Int {
      let cap = DFlash2.depth(scores, limit: min(limit, scores.count, 7), schedule: schedule)
      guard cap > 2 else { return cap }
      var reach = 1.0
      for (i, score) in scores.prefix(cap).enumerated() {
        reach *= schedule.chance(score, depth: i)
        // With the fixed single-path schedule the marginal cost is
        // constant and survival cannot recover after the first miss.
        if i >= 2 && reach < schedule.slope * emitted / spent { return i }
      }
      return cap
    }
  }

  // Request-local history includes the current anchor. Counters expire
  // after 64 committed IDs. Speculative siblings never enter this state.
  struct Vocabulary {
    private let minimum: Int
    private var mid = 0, wide = 0, full = 0
    init(wideBase: Bool) { minimum = wideBase ? 95_744 : 65_536 }
    var prefix: Int {
      if full > 0 { return 248_320 }
      if wide > 0 { return 148_288 }
      return mid > 0 ? 95_744 : minimum
    }
    mutating func record(_ ids: ArraySlice<Int32>) {
      for id in ids.suffix(64) {
        mid = max(0, mid-1)
        wide = max(0, wide-1)
        full = max(0, full-1)
        switch id {
        case 65_536..<95_744: mid = 64
        case 95_744..<148_288: wide = 64
        case 148_288..<248_000: full = 64
        default: break
        }
      }
    }
  }

  // Keep the best sixteen in each 512-logit stripe. Ties use the lower
  // vocabulary ID, including ties at the shortlist boundary.
  private static let stripe = MLXFast.metalKernel(
    name: "badger_dflash_topk", inputNames: ["logits"], outputNames: ["ids", "scores"],
    source: """
      uint lane = thread_index_in_simdgroup;
      uint group = thread_position_in_grid.x / 32;
      uint row = group / STRIPES, base = (group % STRIPES)*512 + lane;
      float values[16];
      for (uint i=0; i<16; ++i) {
        uint col = base + 32*i;
        float v = col < N ? float(logits[row*N + col]) : -INFINITY;
        values[i] = isnan(v) ? -INFINITY : v;
      }
      uint used = 0;
      #pragma clang loop unroll(disable)
      for (uint rank=0; rank<16; ++rank) {
        float best = -INFINITY;
        for (uint i=0; i<16; ++i) best = max(best, values[i]);
        best = simd_max(best);
        uint matches = 0;
        for (uint i=0; i<16; ++i) matches |= uint(values[i] == best) << i;
        uint col = base + 32*ctz(matches & ~used);
        uint winner = simd_min(col < N && (matches & ~used) ? col : 0x7fffffffu);
        if (winner == col) used |= 1u << ((col-base)/32);
        for (uint i=0; i<16; ++i) if (base + 32*i == winner) values[i] = -INFINITY;
        if (!lane) {
          ids[group*16+rank] = int(winner);
          scores[group*16+rank] = best;
        }
      }
      """)

  // Each lane owns a sorted list. Only the winning lane advances. Two
  // merges cover the entire Flash Next vocabulary without a full index array.
  private static let merge = MLXFast.metalKernel(
    name: "badger_dflash_topk_merge", inputNames: ["indices", "values"],
    outputNames: ["ids", "scores"], source: """
      uint lane = thread_index_in_simdgroup;
      uint group = thread_position_in_grid.x / 32;
      uint row = group / GROUPS, list = (group % GROUPS)*32 + lane;
      uint offset = (row*LISTS + list)*16;
      int id = list < LISTS ? indices[offset] : 0x7fffffff;
      float value = list < LISTS ? values[offset] : -INFINITY;
      #pragma clang loop unroll(disable)
      for (uint rank=0; rank<16; ++rank) {
        float best = simd_max(value);
        int winner = simd_min(value == best ? id : 0x7fffffff);
        if (!lane) {
          ids[group*16+rank] = winner;
          scores[group*16+rank] = best;
        }
        if (id == winner && rank < 15) {
          ++offset;
          id = indices[offset];
          value = values[offset];
        }
      }
      """)

  private static func candidates(_ logits: MLXArray) -> (MLXArray, MLXArray) {
    let n = logits.dim(-1)
    var lists = (n + 511) / 512
    var top = stripe([logits], template: [("N", n), ("STRIPES", lists)],
                     grid: (32 * lists * 7, 1, 1), threadGroup: (32, 1, 1),
                     outputShapes: [[7, lists * 16], [7, lists * 16]], outputDTypes: [.int32, .float32])
    while lists > 1 {
      let groups = (lists + 31) / 32
      top = merge(top, template: [("LISTS", lists), ("GROUPS", groups)],
                  grid: (32 * groups * 7, 1, 1), threadGroup: (32, 1, 1),
                  outputShapes: [[7, groups * 16], [7, groups * 16]], outputDTypes: [.int32, .float32])
      lists = groups
    }
    return (top[0], top[1])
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
      threadgroup int previous, runner[RUNNERS];
      threadgroup float sibling[RUNNERS][16];
      if (!candidate && !lane) {
        previous = first[0];
        if (TREE && RUNNERS == 3) for (int j = 29; j < 71; ++j) result[j] = 0;
        result[0] = first[0];
      }
      for (int i = 0; i < 7; ++i) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int id = ids[16*i + candidate];
        float acc = 0, alt[RUNNERS] = {};
        for (int j = lane; j < 256; j += 32) {
          float pair = float(after[id*256+j]) * float(projection[i*256+j]);
          acc += pair * float(before[previous*256+j]);
          if (TREE) for (int b = 0; b < min(i, int(RUNNERS)); ++b)
            alt[b] += pair * float(before[runner[b]*256+j]);
        }
        float edge = simd_sum(acc);
        if (TREE) for (int b = 0; b < min(i, int(RUNNERS)); ++b) {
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
          // Rank in the original sorted shortlist, before conditioning on
          // the previous ID. Return the evidence with the normal path read.
          if (HISTORY) {
            uint rank = simd_min(lane < 16 && ids[16*i+lane] == first[i+1] ? lane : 16u);
            if (!lane) result[(TREE ? 71 : 15) + i] = rank == 0 ? 0 : (rank < 16 ? 1 : 2);
          }
          if (TREE) {
            float second = simd_max(lane == winner ? -INFINITY : v);
            uint pick = simd_min(lane != winner && v == second ? lane : 16u);
            for (int b = 0; b < min(i, int(RUNNERS)); ++b) {
              float u = lane < 16 ? sibling[b][lane] : -INFINITY;
              float top = simd_max(u);
              uint next = simd_min(u == top ? lane : 16u);
              float sum = simd_sum(fast::exp(u - top));
              if (!lane) {
                runner[b] = ids[16*i + min(next, 15u)];
                // The unused triangle of the first three rows holds all
                // six late successors. Keep the 71-word transfer unchanged.
                int slot = b < 3 ? 7*b+i : 7*(5-b)+(6-i);
                result[29+slot] = runner[b];
                result[50+slot] = isfinite(sum) ? int(10000.0f/max(sum,1.0f)) : 0;
              }
            }
            if (!lane) {
              int id2 = ids[16*i + min(pick, 15u)];
              if (i < RUNNERS) runner[i] = id2;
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

  // One group for the anchor and one per predecessor at the next six
  // positions. Each group scores all 16 successors in parallel, preserving
  // the same reduction as selectPath. The top four retain their local slot
  // for the next position, so a sibling can grow its own continuation.
  private static let lattice = MLXFast.metalKernel(
    name: "badger_dflash_lattice",
    inputNames: ["first", "ids", "scores", "projection", "before", "after"],
    outputNames: ["result"], source: """
      uint group = threadgroup_position_in_grid.x;
      uint lane = thread_index_in_simdgroup;
      uint candidate = simdgroup_index_in_threadgroup;
      uint position = group == 0 ? 0 : 1 + (group - 1) / 16;
      int previous = group == 0 ? first[0] : ids[group-1];
      uint index = position*16 + candidate;
      int id = ids[index];
      float acc = 0;
      for (uint j = lane; j < 256; j += 32) {
        float pair = float(after[id*256+j]) * float(projection[position*256+j]);
        acc += pair * float(before[previous*256+j]);
      }
      threadgroup float adjusted[16];
      float edge = simd_sum(acc);
      if (!lane) adjusted[candidate] = float(scores[index]) + edge;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (candidate != 0) return;
      float v = lane < 16 ? adjusted[lane] : -INFINITY;
      float best = simd_max(v);
      float mass = simd_sum(fast::exp(v - best));
      if (!group && !lane) result[0] = first[0];
      for (uint child = 0; child < 4; ++child) {
        float top = simd_max(v);
        uint pick = simd_min(v == top ? lane : 16u);
        if (!lane) {
          uint out = 1 + 8*group + 2*child;
          uint slot = min(pick, 15u);
          result[out] = (ids[position*16+slot] << 4) | int(slot);
          result[out+1] = isfinite(mass) && isfinite(top)
              ? int(10000.0f * fast::exp(top-best) / max(mass, 1.0f)) : 0;
        }
        if (lane == pick) v = -INFINITY;
      }
      """)

  // A diagnostic pass over the same 16 candidates as selectPath. Condition
  // each edge on its actual reference predecessor, even after a draft miss.
  // No extra graph nodes or readback in ordinary generation.
  private static let rankReference = MLXFast.metalKernel(
    name: "badger_dflash_rank", inputNames: ["reference", "ids", "scores", "projection", "before", "after"],
    outputNames: ["ranks"], source: """
      uint i = threadgroup_position_in_grid.x;
      uint candidate = simdgroup_index_in_threadgroup;
      uint lane = thread_index_in_simdgroup;
      uint index = 16*i + candidate;
      int id = ids[index], previous = reference[i], target = reference[i+1];
      float acc = 0;
      for (uint j = lane; j < 256; j += 32) {
        float pair = float(after[id*256+j]) * float(projection[i*256+j]);
        acc += pair * float(before[previous*256+j]);
      }
      threadgroup float adjusted[16];
      float edge = simd_sum(acc);
      if (!lane) adjusted[candidate] = float(scores[index]) + edge;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (candidate != 0) return;
      uint slot = simd_min(lane < 16 && ids[16*i+lane] == target ? lane : 16u);
      float value = adjusted[min(slot, 15u)];
      float other = adjusted[min(lane, 15u)];
      uint earlier = simd_sum(uint(lane < 16 && (other > value || (other == value && lane < slot))));
      if (!lane) ranks[i] = slot < 16 ? int(earlier + 1) :
          (target >= PREFIX && target < PREFIX + SKIP ? -1 : 0);
      """)
  private(set) var referenceRanks: MLXArray?

  func propose(_ model: Qwen4ExpModel, anchor: Int32, confidence: Bool, tree: Bool = false,
               draftPrefix: Int? = nil, replay: ArraySlice<Int32>? = nil, history: [Int32]? = nil) -> MLXArray {
    let first = MLXArray([anchor])
    var x = model.draftEmbedding(concatenated([first, masks])).asType(.bfloat16)
    var joined = [(MLXArray, MLXArray)]()
    for i in 0..<5 {
      let l = "layers.\(i)."
      let a = l + "self_attn."
      x = sublayer(x, l + "input_layernorm", l + "attention_conv") { h in
        let (rawQ, rawK, v) = queryKeyValue(h, a)
        let q = rotary(rawQ, a + "q_norm", state.offset)
        let k = rotary(rawK, a + "k_norm", state.offset)
        let (ck, cv) = state.kv[i]
        let keys: MLXArray, values: MLXArray
        if state.prefix.isEmpty {
          keys = concatenated([ck, k], axis: 2)
          values = concatenated([cv, v], axis: 2)
        } else {
          let (pk, pv) = state.prefix[i]
          keys = concatenated([pk, ck, k], axis: 2)
          values = concatenated([pv, cv, v], axis: 2)
          // Reuse the attention input without its transient anchor and masks.
          // Only create views. Earlier snapshots may share these buffers.
          let end = pk.dim(2) + ck.dim(2)
          joined.append((keys[0..., 0..., ..<end], values[0..., 0..., ..<end]))
        }
        let y = MLXFast.scaledDotProductAttention(
          queries: q, keys: keys, values: values, scale: 1 / sqrt(Float(128)), mask: .none)
        return linear(y.transposed(0, 2, 1, 3).reshaped(8, 4096), a + "o_proj")
      }
      x = sublayer(x, l + "post_attention_layernorm", l + "mlp_conv") { h in
        let gate = linear(h, l + "mlp.gate_proj")
        let up = linear(h, l + "mlp.up_proj")
        return linear(silu(gate) * up, l + "mlp.down_proj")
      }
    }

    if !joined.isEmpty { state = State(offset: state.offset, kv: joined) }
    let h = norm(x[1...], "norm")
    let logits = model.draftLogits(h.asType(.float16), prefix: draftPrefix)
    let local: MLXArray, scores: MLXArray
    if rankedDraft {
      (local, scores) = Self.candidates(logits)
    } else {
      local = argPartition(-logits, kth: 15, axis: 1)[0..., 0..<16].asType(.int32)
      scores = takeAlong(logits, local, axis: 1)
    }
    // Static lists retain 288 tail rows and adaptive lists retain 320. Recover the
    // prefix width from the actual projection before codebook lookups.
    let skip = model.vocabularySize - logits.dim(-1)
    let prefix = Int32(logits.dim(-1) - (draftPrefix == nil ? 288 : 320))
    let ids = skip == 0 ? local : MLX.where(local .< prefix, local, local + Int32(skip))
    let selector = "candidate_selector."
    let projection = linear(h, selector + "hidden_projection")
    if let replay {
      let n = min(7, replay.count)
      let reference = MLXArray([anchor] + Array(replay.prefix(n)))
      referenceRanks = Self.rankReference([reference, ids, scores, projection,
          weights[selector + "predecessor_codebook"]!, weights[selector + "successor_codebook"]!],
        template: [("PREFIX", Int(prefix)), ("SKIP", skip)],
        grid: (512*n, 1, 1), threadGroup: (512, 1, 1),
        outputShapes: [[n]], outputDTypes: [.int32])[0]
    }
    if confidence && tree && bestTree {
      let groups = 1 + 6 * 16
      return Self.lattice([first, ids, scores, projection,
          weights[selector + "predecessor_codebook"]!, weights[selector + "successor_codebook"]!],
        grid: (512 * groups, 1, 1), threadGroup: (512, 1, 1),
        outputShapes: [[1 + groups * 8]], outputDTypes: [.int32])[0]
    }
    if confidence {
      let hint = history.map { path -> MLXArray in
        let n = min(path.count, 7)
        return MLXArray([anchor] + Array(path.prefix(n)) + [Int32](repeating: -1, count: 7 - n))
      }
      return Self.selectPath([hint ?? first, ids, scores, projection,
          weights[selector + "predecessor_codebook"]!, weights[selector + "successor_codebook"]!],
        template: [("TREE", tree ? 1 : 0), ("HISTORY", hint == nil ? 0 : 1),
                   ("RUNNERS", adaptiveFork ? 6 : 3)],
        grid: (512, 1, 1), threadGroup: (512, 1, 1),
        outputShapes: [[(tree ? 71 : 15) + (hint == nil ? 0 : 7)]], outputDTypes: [.int32])[0]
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
