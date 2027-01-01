import Foundation

/// Predict synchronized draft + target + commit time. The seed curve is the
/// M5 Max Q4 timeline in docs/flash-cycle-stages.json. Only aggregate times
/// survive a request, never a prompt, route or candidate token.
struct FlashTreeCosts {
  private struct Timing {
    var visits = 0
    var ratio = 1.0
  }
  private var samples = [Timing](repeating: Timing(), count: 34)
  private var scale = 1.0
  private var forkScale = 1.0, wideScale = 1.0
  private(set) var observations = 0
  private let separateWide: Bool

  init(separateWide: Bool = false) { self.separateWide = separateWide }

  private static func prior(_ rows: Int, _ fork: Bool) -> Double {
    // Interpolate the unsampled seven-row shape and extrapolate wider
    // trees. Their costs are corrected independently of plain forwards.
    let baseline = [0.0, 0, 19.8, 21.7, 22.9, 25.2, 28.1, 29.9, 31.6]
    return baseline[min(rows, 8)] + 2.1 * Double(max(0, rows - 8)) + (fork ? 1.8 : 0)
  }

  func cost(rows: Int, fork: Bool) -> Double {
    let t = samples[rows + (fork ? 17 : 0)]
    let strength = Double(min(24, max(0, t.visits - 1)))
    // A wide packed pass uses different kernels. Keep its overhead from
    // distorting the estimates for a branch that fits within eight rows.
    let overhead = separateWide && rows > 8 ? wideScale : forkScale
    let common = scale * (fork ? overhead : 1)
    let factor = (8 * common + strength * t.ratio) / (8 + strength)
    return Self.prior(rows, fork) * factor
  }

  mutating func record(rows: Int, fork: Bool, ms: Double) {
    guard (2...16).contains(rows), ms.isFinite, ms > 0 else { return }
    let i = rows + (fork ? 17 : 0)
    samples[i].visits += 1
    // Compilation of each Metal specialization is a one-off cost.
    guard samples[i].visits > 1 else { return }
    let expected = cost(rows: rows, fork: fork)
    let value = max(0.65 * expected, min(1.45 * expected, ms)) / Self.prior(rows, fork)
    let n = Double(min(16, samples[i].visits - 1))
    samples[i].ratio += (value - samples[i].ratio) / n
    if fork && separateWide && rows > 8 {
      wideScale += (value / scale - wideScale) / 12
    } else if fork {
      forkScale += (value / scale - forkScale) / 12
    } else {
      scale += (value - scale) / 16
    }
    observations += 1
  }

  var report: String {
    samples.indices.compactMap { i in
      let t = samples[i]
      guard t.visits > 0 else { return nil }
      return String(format: "%@%d/%d/%.2f", i >= 17 ? "tree" : "line", i % 17, t.visits,
                    cost(rows: i % 17, fork: i >= 17))
    }.joined(separator: " ")
  }
}

// Learn how draft confidence translates to acceptance at each position.
// A common slope lets a near-tie at one depth inform another. The biases
// remain separate because errors accumulate towards the end of a block.
private struct FlashOdds {
  private var slope = 0.75
  private var bias = [0.0, -0.3, -0.55, -0.65, -0.7, -0.75, -0.75]
  private var precision = [48.0] + Array(repeating: 5.0, count: 7)
  private var gradient = Array(repeating: 0.0, count: 8)
  private var parents = 0

  private func feature(_ score: Int32) -> Double {
    let q = Double(min(9999, max(1, score)))
    return log(q / (10000 - q))
  }

  func estimate(_ score: Int32, _ depth: Int) -> Double {
    guard score > 0 else { return 0 }
    return 1 / (1 + exp(-(slope * feature(score) + bias[depth])))
  }

  mutating func observe(_ score: Int32, _ depth: Int, hit: Bool) {
    let x = feature(score)
    let p = 1 / (1 + exp(-(slope * x + bias[depth])))
    let residual = (hit ? 1.0 : 0.0) - p
    let information = p * (1 - p)
    gradient[0] += x * residual
    gradient[depth + 1] += residual
    precision[0] += x * x * information
    precision[depth + 1] += information
  }

  // Damped diagonal Newton steps use only aggregate statistics. Apply
  // one update per batch, after all children of a parent have been seen.
  mutating func finishParent() {
    parents += 1
    guard parents % 32 == 0 else { return }
    slope = min(1.6, max(0.35, slope + 0.6 * gradient[0] / precision[0]))
    gradient[0] = 0
    for d in bias.indices {
      bias[d] = min(1.5, max(-2, bias[d] + 0.6 * gradient[d+1] / precision[d+1]))
      gradient[d+1] = 0
    }
  }
}

// Learn from every reached parent, including the bonus target token at a
// truncated leaf. The draft can predict four successors at each position.
// Separate the winner and alternatives so losing siblings do not depress
// the estimated accuracy of the primary candidate in the same score bin.
struct FlashTreeFeedback {
  private var odds: FlashOdds?
  init(ranked: Bool = false) { odds = ranked ? FlashOdds() : nil }
  private var trials = [Int](repeating: 0, count: 140)
  private var hits = [Int](repeating: 0, count: 140)
  private(set) var labels = 0

  private func bin(_ score: Int32, _ depth: Int, _ alt: Bool) -> Int {
    (alt ? 70 : 0) + depth * 10 + min(9, max(0, Int(score) / 1000))
  }

  func probability(_ score: Int32, depth: Int, alt: Bool, prior: @autoclosure () -> Double) -> Double {
    if let odds { return odds.estimate(score, depth) }
    let i = bin(score, depth, alt)
    return (32 * prior() + Double(hits[i])) / (32 + Double(trials[i]))
  }

  mutating func observe(_ lattice: [Int32], winners: ArraySlice<Int32>) {
    var group = 0
    for (depth, winner) in winners.prefix(7).enumerated() {
      var slot: Int?
      for rank in 0..<4 {
        let j = 1 + 8 * group + 2 * rank
        guard lattice[j+1] > 0 else { break }
        let hit = lattice[j] >> 4 == winner
        if odds != nil {
          odds?.observe(lattice[j+1], depth, hit: hit)
        } else {
          let i = bin(lattice[j+1], depth, rank != 0)
          trials[i] += 1
          if hit { hits[i] += 1 }
        }
        labels += 1
        if hit { slot = Int(lattice[j] & 15) }
      }
      odds?.finishParent()
      guard let slot else { break }
      group = 1 + depth * 16 + slot
    }
  }
}

extension FlashBestTree {
  /// At each primary prefix, solve the small bounded knapsack of alternate
  /// suffix lengths. A suffix competes on the sum of its reachable tokens,
  /// including strong continuations behind a less likely divergence.
  static func measured(_ lattice: [Int32], limit: Int, budget: Int, stops: [Int],
                       schedule: DFlash2.Schedule, costs: FlashTreeCosts,
                       feedback: FlashTreeFeedback = FlashTreeFeedback(),
                       remaining: Int = 8) -> FlashBestTree {
    precondition(lattice.count == 1 + (1 + 6 * 16) * 8)
    func chance(_ score: Int32, _ depth: Int, alt: Bool = false) -> Double {
      feedback.probability(score, depth: depth, alt: alt, prior: schedule.probability(score))
    }
    // The anchor yields a target token even at zero acceptance. The last
    // visible token therefore requires no proposal of its own. Retain the
    // verifier's minimum two-row shape when only one output remains.
    let end = max(1, min(7, limit, remaining - 1))
    let cap = min(16, max(2, budget))
    let stride = cap + 1
    struct Option {
      var gain = -1.0
      var suffixes = [(index: Int, length: Int)]()
    }
    var options = [Option](repeating: Option(), count: 4 * stride)
    options[0].gain = 0
    var alternatives = [FlashFork]()
    var labels = [[Int32]]()
    var primary = FlashBestTree(block: [lattice[0]])
    var winner: FlashBestTree?
    var best = 0.0, expected = 1.0, reach = 1.0
    var group = 0
    func allowed(_ id: Int32) -> Bool {
      id >= 0 && id < 248044 && !stops.contains(Int(id))
    }
    for depth in 0..<min(end, cap - 1) {
      let start = 1 + 8 * group
      let id = lattice[start] >> 4
      if !allowed(id) { break }
      let score = lattice[start + 1]
      let hit = chance(score, depth)
      primary.block.append(id)
      primary.scores.append(score)
      expected += reach * hit
      let room = cap - primary.block.count
      // Each fork shares the prefix through the parent of its first row.
      // All its conditional continuations follow their own predecessor slot.
      var remaining = 1 - hit
      if room > 0 && end > 1 {
        for rank in 1..<4 {
          var slot = start + 2 * rank
          guard lattice[slot + 1] > 0, remaining > 0 else { break }
          let branchChance = min(remaining, chance(lattice[slot + 1], depth, alt: true))
          remaining -= branchChance
          var probability = reach * branchChance
          var fork = FlashFork(common: depth + 1, suffix: [])
          var scores = [Int32](), gains = [0.0]
          for j in depth..<min(end, depth + room) {
            let token = lattice[slot] >> 4
            guard allowed(token), probability > 0 else { break }
            fork.suffix.append(token)
            scores.append(lattice[slot + 1])
            gains.append(gains.last! + probability)
            if j + 1 < end {
              slot = 1 + 8 * (1 + j * 16 + Int(lattice[slot] & 15))
              probability *= chance(lattice[slot + 1], j + 1)
            }
          }
          guard !fork.suffix.isEmpty else { continue }
          let index = alternatives.count
          alternatives.append(fork)
          labels.append(scores)
          // Descend in fork count to use each alternative only once.
          for count in (0...min(2, index)).reversed() {
            for used in 0..<room {
              let previous = options[count * stride + used]
              if previous.gain < 0 { continue }
              for n in 1...min(room - used, fork.suffix.count) {
                let dest = (count + 1) * stride + used + n
                let gain = previous.gain + gains[n]
                if gain > options[dest].gain {
                  options[dest] = Option(gain: gain, suffixes: previous.suffixes + [(index, n)])
                }
              }
            }
          }
        }
      }
      // Include the straight path at every depth. Do not make it pay for
      // branch state or force a sibling when no branch covers its cost.
      for extra in 0...room {
        let rows = primary.block.count + extra
        guard rows >= 3 || end == 1 || cap == 2 else { continue }
        let ms = costs.cost(rows: rows, fork: extra != 0)
        for count in 0...min(3, extra) {
          let option = options[count * stride + extra]
          guard option.gain >= 0 else { continue }
          let rate = (expected + option.gain) / ms
          if rate > best {
            best = rate
            var candidate = primary
            for (i, n) in option.suffixes {
              let path = alternatives[i]
              candidate.forks.append(FlashFork(common: path.common, suffix: Array(path.suffix.prefix(n))))
              candidate.forkScores.append(Array(labels[i].prefix(n)))
            }
            winner = candidate
          }
        }
      }
      reach *= hit
      group = 1 + depth * 16 + Int(lattice[start] & 15)
    }
    if let winner { return winner }
    if primary.scores.isEmpty {
      primary.block.append(lattice[1] >> 4)
      primary.scores.append(lattice[2])
    }
    return primary
  }
}

// A request-local calibration for the compact DFlash2 selector. The second
// prediction is sampled only on a primary miss, so the two probabilities
// cannot add up to more than one. Keep no candidate IDs between rounds.
struct FlashAdaptiveFork {
  private struct Bin {
    var hits = 0, trials = 0

    func estimate(_ prior: Double) -> Double {
      (16 * prior + Double(hits)) / (16 + Double(trials))
    }

    mutating func update(_ hit: Bool) {
      trials += 1
      if hit { hits += 1 }
    }
  }

  private var primary = Array(repeating: Bin(), count: 70)
  private var alternate = Array(repeating: Bin(), count: 70)
  private(set) var labels = 0, misses = 0, resized = 0, displaced = 0
  private(set) var runnerHits = 0, covered = 0
  private let compactFallback: Bool

  init(compactFallback: Bool = false) { self.compactFallback = compactFallback }

  private func bin(_ q: Double, _ i: Int) -> Int {
    10 * i + min(9, max(0, Int(q * 10)))
  }

  private func conditional(_ values: [Int32], _ i: Int) -> Double {
    min(1, Double(values[22+i]) / max(1, 10000 - Double(values[8+i])))
  }

  private func hit(_ score: Int32, _ i: Int, _ schedule: DFlash2.Schedule) -> Double {
    primary[bin(Double(score)/10000, i)].estimate(schedule.trimmedChance(score, depth: i))
  }

  mutating func observe(_ values: [Int32], verified: ArraySlice<Int32>, stops: [Int],
                        fork: FlashFork? = nil) {
    // Include a target bonus prediction when available. Once the target
    // diverges, subsequent primary scores have the wrong predecessor.
    guard values.count == 71 else { return }
    for (i, id) in verified.prefix(7).enumerated() {
      if id >= 248044 || stops.contains(Int(id)) || values[1+i] >= 248044
          || stops.contains(Int(values[1+i])) { break }
      let accepted = values[1+i] == id
      primary[bin(Double(values[8+i])/10000, i)].update(accepted)
      labels += 1
      if !accepted {
        let runner = values[15+i] == id
        alternate[bin(conditional(values, i), i)].update(runner)
        if runner {
          runnerHits += 1
          if fork?.common == i+1 && fork?.suffix.first == id { covered += 1 }
        }
        misses += 1
        break
      }
    }
  }

  mutating func plan(_ values: [Int32], block: [Int32], limit: Int, remaining: Int,
                     stops: [Int], schedule: DFlash2.Schedule, costs: FlashTreeCosts,
                     protect: Bool = false) -> (block: [Int32], fork: FlashFork?) {
    // The reranker and history lookup can substitute their own continuation.
    // Never attach a suffix whose predecessor is no longer on that path.
    let cap = min(7, limit, remaining - 1)
    let original = block.count - 1
    guard values.count == 71, original >= 1, original <= cap,
          block.elementsEqual(values.prefix(block.count)) else { return (block, nil) }
    func allowed(_ id: Int32) -> Bool {
      id >= 0 && id < 248044 && !stops.contains(Int(id))
    }
    var reach = [1.0], expected = [1.0], chances = [Double]()
    for i in 0..<cap {
      guard allowed(values[1+i]) else { break }
      let p = hit(values[8+i], i, schedule)
      chances.append(p)
      reach.append(reach[i] * p)
      expected.append(expected[i] + reach[i+1])
    }
    guard original <= chances.count else { return (block, nil) }

    // Keep history-supported widths intact. Otherwise allow a modest
    // adjustment when measured line throughput beats the trimmed choice.
    let floor = protect ? original : max(min(2, original), original - 2)
    var line = original
    if !protect {
      var best = (expected[line] + 0.06) / costs.cost(rows: line + 1, fork: false)
      for n in floor...chances.count {
        let rate = expected[n] / costs.cost(rows: n + 1, fork: false)
        if rate > best { line = n; best = rate }
      }
    }
    if line != original { resized += 1 }
    let lineMS = costs.cost(rows: line + 1, fork: false)
    // Keep the standard choice when it clears the throughput goal.
    // Otherwise consider a smaller tree at a price halfway between the
    // predicted rate for this block and the 0.20 token/ms goal.
    let price = 0.10 + 0.5 * min(0.20, expected[line] / lineMS)
    typealias Choice = (net: Double, depth: Int, fork: FlashFork)
    var standard: Choice?, compact: Choice?
    for i in 0..<line {
      let id = values[15+i]
      guard allowed(id), id != values[1+i], values[22+i] > 0 else { continue }
      let q = conditional(values, i)
      var mass = reach[i] * (1 - chances[i]) * alternate[bin(q, i)].estimate(q)
      if mass * Double(cap-i) <= (standard?.net ?? 0.10) { continue }
      var suffix = [Int32](), gain = 0.0
      for j in i..<cap {
        if j == i {
          suffix.append(id)
        } else {
          // Mirror selectPath's triangular packing of late successors.
          let slot = i < 3 ? 7*i+j : 7*(5-i)+(6-j)
          let token = values[29+slot], score = values[50+slot]
          guard allowed(token), score > 0 else { break }
          suffix.append(token)
          mass *= hit(score, j, schedule)
        }
        gain += mass
        for n in max(floor, i+1, line - (compactFallback ? 2 : 1))...line {
          let rows = n + 1 + suffix.count
          let regular = rows <= 12 && rows.isMultiple(of: 2) && line - n <= 1
          // The fallback cannot cross the wide-kernel boundary or shorten
          // a history-selected path. Charge for every displaced primary.
          let small = compactFallback && standard == nil && rows <= 8 && rows >= line + 1
          guard regular || small else { continue }
          let extraMS = max(0, costs.cost(rows: rows, fork: true) - lineMS)
          let benefit = gain - (expected[line] - expected[n])
          let net = benefit - 0.20 * extraMS
          if regular && net > (standard?.net ?? 0.10) {
            standard = (net, n, FlashFork(common: i+1, suffix: suffix))
          } else if small && benefit - price * extraMS > (compact?.net ?? 0.10) {
            compact = (benefit - price * extraMS, n, FlashFork(common: i+1, suffix: suffix))
          }
        }
      }
    }
    let choice = standard ?? compact
    let depth = choice?.depth ?? line
    displaced += line - depth
    return (Array(values.prefix(depth+1)), choice?.fork)
  }
}
