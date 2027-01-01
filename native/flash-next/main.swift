import Darwin
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Metal

private let contextLimit = 131_072
private let outputLimit = 8_192

private struct Command: Decodable {
  let prompt: [Int32]
  let count: Int
  let stops: [Int]
  let depth: Int
  let agent: Bool?
  let adaptiveRows: Bool?
  let replay: [Int32]?
}
private enum AdapterError: Error { case checkpoint, request, device }
private func emit(_ line: String) {
  FileHandle.standardOutput.write(Data((line + "\n").utf8))
}
private func log(_ line: String) {
  FileHandle.standardError.write(Data((line + "\n").utf8))
}
private func stream<I: IteratorProtocol>(_ it: inout I, _ req: Command) where I.Element == Int {
  var fd = pollfd(fd: STDIN_FILENO, events: Int16(POLLIN), revents: 0)
  for _ in 0..<req.count {
    if poll(&fd, 1, 0) > 0 {
      _ = readLine()
      break
    }
    guard let id = it.next(), !req.stops.contains(id) else { break }
    emit(String(id))
  }
}
// One in-memory branch per single-flight worker. Attention KV and QSA share
// their original allocations. Save the recurrent layers and either the MTP
// input row or a committed DFlash2 window. Never key by speculative guesses.
private final class FlashPrefix {
  struct Point {
    let length: Int
    let layers: [(Int, KVCache)]
    let last: MLXArray
    let next: Int32?
    let dflashState: DFlash2.State?
  }
  enum Slot: Hashable { case chunk(Int), shared, nested, anchor, tail, prompt, generated, previousGenerated }
  let step: Int

  private let disk: PrefixDisk?
  let dflash: DFlash2?
  init(step: Int, root: URL, dflash: DFlash2?) {
    self.dflash = dflash
    self.step = step
    disk = dflash == nil ? PrefixDisk(root: root, step: step) : nil
    log("Flash disk prefix enabled=\(disk != nil)")
  }

  // Split at the last full 2K boundary before the client-specific tail.
  // A learned exact common prefix always takes precedence.
  func boundary(_ n: Int, total: Int) -> Int {
    if sharedEnd > n { return sharedEnd - n }
    guard disk != nil, n == 0, total >= 8192 else { return 0 }
    return min(32768, (total - 1024) / 2048 * 2048)
  }

  func persist(_ prompt: [Int32]) {
    guard let disk, prompt.count >= 8192, disk.match(prompt, above: 0) == nil else { return }
    let candidates = points.values.filter { $0.length <= min(prompt.count - 1, 32768) }
    var selected = [PrefixDisk.Snapshot]()
    for limit in [32768, min(32768, (prompt.count - 1024) / 2048 * 2048), 20480, 16384, 12288, 8192] {
      if let p = candidates.filter({ $0.length <= limit }).max(by: { $0.length < $1.length }),
         p.length >= 4096, selected.last.map({ $0.n - p.length >= 768 }) ?? true {
        selected.append((p.length, p.layers, p.last))
      }
    }
    guard !selected.isEmpty else { return }
    let start = ProcessInfo.processInfo.systemUptime
    do {
      try disk.save(prompt, points: selected, target: target, draft: draft)
      log("Flash disk saved \(selected.map { $0.n }) in \(ProcessInfo.processInfo.systemUptime - start)s")
    } catch { log("Flash disk save skipped: \(error)") }
  }

  let enabled = ProcessInfo.processInfo.environment["BADGER_PREFIX_CACHE"] != "0"
  private(set) var sharedEnd = 0
  private var points = [Slot: Point]()
  var tuner = FlashTuner()
  var treeCosts = FlashTreeCosts(separateWide: compactFork)
  private(set) var target = [KVCache]()
  func adopt(_ selected: [KVCache]) { target = selected }
  private(set) var draft = [KVCache]()
  private(set) var tokens = [Int32]()

  func reset() {
    dflash?.state = .init()
    points.removeAll()
    target = []
    draft = []
    tokens = []
  }

  // Each Flash attention layer has a paired KV and indexer cache. Check
  // both offsets, including after a cancelled or partially consumed round.
  private func rewind(_ caches: [KVCache], to n: Int) -> Bool {
    for layer in caches {
      if layer is MambaCache { continue }
      guard let pair = layer as? CacheList else { return false }
      let drop = pair[0].offset - n
      guard drop >= 0, pair[1].offset == pair[0].offset,
        drop == 0 || pair.trim(drop) == drop,
        pair[0].offset == n, pair[1].offset == n
      else { return false }
    }
    return true
  }

  func start(_ prompt: [Int32], model: Qwen4ExpModel, head: Qwen4ExpMTPDraftModel?,
             retainAgentAnchor: Bool) throws -> Point? {
    var common = 0
    while common < min(tokens.count, prompt.count), tokens[common] == prompt[common] {
      common += 1
    }
    let best = points.values.filter {
      $0.length <= common && ($0.length < prompt.count || $0.next != nil)
    }.max { $0.length < $1.length }
    var used = 0
    defer {
      if enabled { tokens = prompt }
      // Learn where a recurring system/tool header ends without inspecting
      // text. Avoid another split for a small tail or an exact match.
      sharedEnd = enabled && common - used >= 128 && prompt.count - common >= 256 ? common : 0
      let draftLength = dflash?.state.offset ?? max(0, used - 1)
      log("Flash prefix prompt=\(prompt.count) common=\(common) reused=\(used) fresh=\(prompt.count - used) draft=\(draftLength)")
    }
    // Prefer a live point unless loading disk would save a substantial prefill.
    if let disk, let head, let n = disk.match(prompt, above: best.map { $0.length + 2048 } ?? 0) {
      let start = ProcessInfo.processInfo.systemUptime
      do {
        let restored = try disk.restore(n, target: model.newCache(parameters: nil),
                                        draft: head.badgerCache())
        reset()
        target = restored.target
        draft = restored.draft
        used = n
        common = n
        save(.shared, at: n, streams: restored.last)
        log("Flash disk restored \(n) in \(ProcessInfo.processInfo.systemUptime - start)s")
        return points[.shared]
      } catch {
        disk.invalidate()
        log("Flash disk miss: \(error)")
      }
    }
    // Draft position i consumes target feature i and token i+1. The old
    // successor of the last matched token may belong to another branch.
    if let point = best, rewind(target, to: point.length), rewind(draft, to: point.length - 1) {
      if let saved = point.dflashState { dflash?.state = saved }
      used = point.length
      points = points.filter { $0.value.length <= used }
      // Validation feedback may disappear on the next turn. Keep the
      // last matched state before that edit even if a long response
      // replaces both generated checkpoints. The usual token test still
      // discards it when a later edit changes anything before this point.
      if retainAgentAnchor && common < tokens.count && common < prompt.count {
        points[.anchor] = point
      }
      // A short edit can replace .tail with a point inside the new text.
      // Keep one proven boundary across successive edits to the same header.
      // Point copies retain existing arrays, and the length filter above
      // drops the anchor as soon as any earlier token changes.
      if used >= 512 && prompt.count - used <= 256 && common < prompt.count,
        points[.tail]?.length == used,
        points[.anchor].map({ used - $0.length >= 256 }) ?? true {
        points[.anchor] = point
      }
      for (i, saved) in point.layers { target[i] = saved.copy() }
      return point
    }
    reset()
    target = try model.newCache(parameters: nil)
    draft = head?.badgerCache() ?? []
    return nil
  }

  func save(_ slot: Slot, at n: Int, streams: MLXArray, next: Int32? = nil, retainPrevious: Bool = false) {
    guard enabled else { return }
    // copy() includes the recurrent matrix and convolution, plus the
    // PLE convolution and XOR n-gram history where present.
    var layers = [(Int, KVCache)]()
    for (i, layer) in target.enumerated() where layer is MambaCache {
      layers.append((i, layer.copy()))
    }
    // A slice alone would pin the entire prefill buffer for each point.
    let last = take(streams, MLXArray([Int32(streams.dim(1) - 1)]), axis: 1)
    asyncEval(last)
    // A client can reserialize the last few argument tokens. Preserve
    // one earlier checkpoint for that branch, still subject to exact matching.
    if slot == .generated && retainPrevious {
      points[.previousGenerated] = points[.generated]
    }
    precondition(dflash == nil || dflash?.state.offset == n)
    points[slot] = Point(length: n, layers: layers, last: last, next: next, dflashState: dflash?.state)
  }

  func chunk(_ n: Int, streams: MLXArray) {
    guard enabled else { return }
    // DFlash snapshots are taken at prompt and generation boundaries
    // once the complete sliding window has been projected.
    if dflash != nil { return }
    // At most 16 coarse positions plus six dedicated slots at 32K.
    if n == sharedEnd || (n > 0 && n == boundary(0, total: tokens.count)) {
      // A tool retry can introduce a second shared boundary inside a
      // conversation. Preserve the shorter system header for the next chat.
      let nested = points[.shared].map { $0.length < n } ?? false
      save(nested ? .nested : .shared, at: n, streams: streams)
    } else if tokens.count - n <= 64 {
      save(.tail, at: n, streams: streams)
    } else if ((n - 1) / 2048 + 1) * 2048 - n < step {
      save(.chunk((n - 1) / 2048), at: n, streams: streams)
    }
  }

  func commit(_ block: ArraySlice<Int32>) {
    if enabled { tokens.append(contentsOf: block) }
  }
}

// Back off only after successive early rejections. Require two full
// acceptances to grow again. Never learn from a short final block.
struct FlashDepth {
  let maximum: Int
  private(set) var current: Int
  private var misses = 0
  private var hits = 0

  init(maximum: Int) {
    self.maximum = maximum
    current = maximum
  }

  mutating func observe(proposed: Int, accepted: Int) {
    guard proposed == current, maximum > 2 else { return }
    hits = accepted == proposed ? hits + 1 : 0
    misses = accepted * 2 < proposed ? misses + 1 : 0
    if misses >= 2 || hits >= 2 {
      current = misses >= 2 ? max(2, current - 1) : min(maximum, current + 1)
      hits = 0
      misses = 0
    }
  }
}

// Request-local soft latency target. Integrate the wall-time error in
// fractional rows so adjacent widths can straddle the requested mean.
// Bound each adjustment to keep cold shader compilation and backpressure
// from exhausting the budget of the next several rounds.
struct FlashCycleBudget {
  let target: Double
  private var rows = 3.0

  init(target: Double) { self.target = target }

  func limit(_ depth: Int) -> Int {
    min(depth, max(1, Int(rows.rounded()) - 1))
  }

  mutating func record(depth: Int, ms: Double) {
    guard ms.isFinite, ms > 0, depth > 0 else { return }
    // Avoid accumulating credit when the confidence cap is already tighter.
    if ms < target && depth + 1 < Int(rows.rounded()) { return }
    // At the measured ~2 ms/row slope, correct half the error per cycle.
    let adjustment = max(-1, min(1, (target - ms) / 4))
    // Carry at most one row of debt at the two-row minimum.
    rows = min(8, max(1, rows + adjustment))
  }
}

// Width is decided before reading any current draft IDs. Only aggregate
// timing and success counts survive requests in the same loaded worker.
struct FlashTuner {
  private struct Sample {
    var visits = 0
    var ms = 0.0
    var kept = 0.0
  }
  private var table = [Sample](repeating: Sample(), count: 17)
  private(set) var completed = 0
  private(set) var prepared = false
  mutating func finishPreparing() { prepared = true }

  static func widths(upTo cap: Int) -> [Int] {
    let top = min(16, max(2, cap))
    return Array(Set([min(4, top), min(5, top), min(6, top), min(7, top), min(8, top), top])).sorted()
  }

  mutating func seed(_ rows: Int, ms: Double) {
    guard (2...16).contains(rows), ms.isFinite, ms > 0 else { return }
    table[rows].ms = ms
  }

  func choose(upTo cap: Int) -> Int {
    let choices = Self.widths(upTo: cap)
    // Warm every shape and collect three samples, then revisit a
    // different width every 16 cycles to follow changes in context cost.
    if let cold = choices.reversed().first(where: { table[$0].visits < 4 }) { return cold }
    if completed % 16 == 0 { return choices[(completed / 16) % choices.count] }
    func rate(_ w: Int) -> Double {
      let s = table[w]
      return s.kept / max(0.01, s.ms)
    }
    return choices.max { rate($0) < rate($1) }!
  }

  mutating func record(rows: Int, kept: Int, ms: Double) {
    guard (2...16).contains(rows), (1...rows).contains(kept), ms > 0, ms.isFinite else { return }
    var sample = table[rows]
    sample.visits += 1
    if sample.visits > 1 {
      // Exclude first use (compilation). Clip stalls and smooth noisy
      // single-cycle acceptance with an eight-cycle prior.
      if sample.ms == 0 { sample.ms = ms }
      if sample.visits == 2 { sample.kept = min(Double(rows), 4.2 + 0.24 * Double(rows - 6)) }
      let weight = 1.0 / Double(min(32, sample.visits + 7))
      sample.ms += weight * (min(sample.ms * 1.5, max(sample.ms * 0.5, ms)) - sample.ms)
      sample.kept += weight * (Double(kept) - sample.kept)
    }
    table[rows] = sample
    completed += 1
  }

  var report: String {
    table.indices.filter { table[$0].visits > 0 }.map { i in
      String(format: "%d:%d:%.2f:%.2f", i, table[i].visits, table[i].kept, table[i].ms)
    }.joined(separator: " ")
  }
}

private let adaptive = ProcessInfo.processInfo.environment["BADGER_ADAPTIVE_MTP"] == "1"

// Index only the current request. Never look up generated or rejected guesses.
// End positions form short chains so repeated boilerplate cannot cause a scan.
struct FlashCopy {
  static let width = 7
  private let prompt: [Int32]
  private var latest = [SIMD8<Int32>: Int]()
  private var previous: [Int]
  private var output = [Int32]()
  private var resume: Int?
  private var cooldown = 0
  private(set) var attempts = 0
  private(set) var proposed = 0
  private(set) var accepted = 0

  init(_ ids: [Int32]) {
    prompt = ids
    previous = Array(repeating: -1, count: ids.count)
    for end in 8..<max(8, ids.count) {
      let key = SIMD8<Int32>(ids[(end - 8)..<end])
      previous[end] = latest.updateValue(end, forKey: key) ?? -1
    }
  }

  mutating func propose(remaining: Int, mtp: Int) -> [Int32]? {
    guard cooldown == 0 else { cooldown -= 1; return nil }
    let n = output.count
    guard n >= 8, remaining > mtp else { return nil }
    let key = SIMD8<Int32>(output[(n - 8)...])
    var pos = latest[key] ?? -1
    var best = -1
    var longest = 7
    if let resume, resume < prompt.count, prompt[resume - 1] == output[n - 1] {
      // All preceding proposals matched and the target bonus also matches.
      best = resume
    } else {
      for _ in 0..<8 {
        guard pos >= 8 else { break }
        var len = 8
        while len < min(n, pos, 64), prompt[pos-1-len] == output[n-1-len] { len += 1 }
        if len > longest { best = pos; longest = len }
        pos = previous[pos]
      }
    }
    resume = nil
    guard best >= 0 else { return nil }
    let ids = prompt[best..<min(prompt.count, best + min(remaining, Self.width))]
      .prefix { $0 < 248044 }
    guard ids.count > mtp else { return nil }
    resume = best + ids.count + 1
    attempts += 1
    proposed += ids.count
    return Array(ids)
  }

  mutating func record(_ verified: ArraySlice<Int32>, copied: Int?) {
    output.append(contentsOf: verified)
    guard let copied else { return }
    let hits = verified.count - 1
    accepted += hits
    if hits < copied { resume = nil }
    if hits * 2 < copied { cooldown = 3 }
  }
}

// A request-local suffix index over the prompt and target-confirmed output.
// The newest occurrence is the query itself. Links point strictly backwards.
struct FlashHistory {
  private var ids = [Int32]()
  private var links = [Int]()
  private var last = [SIMD4<Int32>: Int]()
  private var resume: Int?
  private var cursor: (end: Int, length: Int)?
  private let minimum: Int
  private var cooldown = 0
  private(set) var attempts = 0
  private(set) var proposed = 0
  private(set) var accepted = 0

  init(_ prompt: [Int32], minimum: Int = 16) {
    self.minimum = minimum
    ids.reserveCapacity(prompt.count)
    links.reserveCapacity(prompt.count)
    record(prompt[...])
  }

  mutating func record(_ verified: ArraySlice<Int32>, copied: Int = 0, match: FlashBlend.Match? = nil) {
    // A long, confirmed continuation might no longer be in the bounded
    // suffix search. Keep the source position only through an exact bonus.
    cursor = nil
    if let match, match.end + verified.count <= ids.count,
       ids[match.end..<(match.end + verified.count)].elementsEqual(verified),
       verified.allSatisfy({ $0 < 248044 }) {
      cursor = (match.end + verified.count, min(64, match.length + verified.count))
    }
    if copied > 0 {
      attempts += 1
      proposed += copied
      let hits = verified.count - 1
      accepted += hits
      // The next anchor must also match the original source. Repeated
      // boilerplate can otherwise pull us into an adjacent function.
      if let end = resume, hits != copied || end > ids.count || verified.last != ids[end - 1] {
        resume = nil
      }
      if hits * 2 < copied { cooldown = 3 }
    }
    for id in verified {
      ids.append(id)
      let n = ids.count
      let prior = n < 4 ? nil : last.updateValue(n, forKey: SIMD4<Int32>(ids.suffix(4)))
      links.append(prior ?? 0)
    }
  }

  mutating func propose(limit: Int, wide: Bool = false) -> [Int32]? {
    guard cooldown == 0 else { cooldown -= 1; return nil }
    let n = ids.count
    guard n >= minimum, limit >= 2, ids.suffix(4).allSatisfy({ $0 < 248044 }) else { return nil }
    let best = resume ?? matchEnd().end
    resume = nil
    // Keep one additional compiled width. No partial wide blocks, and
    // never speculate past the copied region or across a control token.
    let full = wide && limit >= 15 && best > 0 && best + 15 <= n
      && ids[best..<(best + 15)].allSatisfy({ $0 < 248044 })
    let width = full ? 15 : min(FlashCopy.width, limit)
    guard best > 0, best + width <= n else { return nil }
    let path = ids[best..<(best + width)]
    guard path.allSatisfy({ $0 < 248044 }) else { return nil }
    resume = best + width + 1
    return Array(path)
  }

  func continuation(limit: Int, stops: [Int]) -> FlashBlend.Match? {
    guard limit > 0, ids.count >= 4, ids.suffix(4).allSatisfy({ $0 < 248044 }) else { return nil }
    let match = cursor ?? matchEnd()
    guard match.end > 0 else { return nil }
    let path = ids[match.end...].prefix(limit).prefix { $0 < 248044 && !stops.contains(Int($0)) }
    guard !path.isEmpty else { return nil }
    // Count only unanimous, fully available continuations of the last
    // eight IDs. A conflicting example rules out the consensus shortcut.
    var votes = 0
    if match.length >= 8, match.length < 64, path.count >= 7 {
      var end = links[ids.count - 1]
      for _ in 0..<12 {
        guard end >= 8 else { break }
        if end + path.count <= ids.count, ids[(end-8)..<end].elementsEqual(ids.suffix(8)) {
          if !ids[end..<(end+path.count)].elementsEqual(path) { votes = 0; break }
          votes += 1
        }
        end = links[end-1]
      }
    }
    return FlashBlend.Match(length: match.length, path: Array(path), end: match.end, votes: votes)
  }

  private func matchEnd() -> (end: Int, length: Int) {
    let n = ids.count
    var end = links[n - 1]
    var best = 0
    var longest = minimum - 1
    // Bound both chain traversal and comparisons on repetitive code.
    for _ in 0..<12 {
      guard end >= minimum else { break }
      var length = 4
      while length < min(end, 64), ids[end-length-1] < 248044,
            ids[end-length-1] == ids[n-length-1] { length += 1 }
      if length > longest && ids[end] < 248044 {
        longest = length
        best = end
      }
      end = links[end - 1]
    }
    return (best, longest)
  }
}

// Only one path is sent to the target. A copy and a neural prediction of
// the same token are correlated evidence, so never add their probabilities.
struct FlashBlend {
  static func budget(width: Int, remaining: Int) -> Int {
    // Verification supports 1...8 or exactly 16 input rows. With 15
    // outputs left a full copy costs less than two short passes. The
    // unused prediction and last input are trimmed at commit.
    if width == 15 && remaining == 15 { return 15 }
    return min(width, max(0, remaining - 1))
  }

  struct Match {
    let length: Int
    let path: [Int32]
    let end: Int
    let votes: Int
    var band: Int { min(4, Int.bitWidth - length.leadingZeroBitCount - 3) }
  }

  // Index by matched length (4/8/16/32/64), position (0,1,2-3,4-6,7+)
  // and raw draft rank (first, other top-16, absent, no neural evidence).
  // Keep the calibration private to this generation.
  private var trials = [Double](repeating: 0, count: 100)
  private var hits = [Double](repeating: 0, count: 100)
  private(set) var blends = 0, widened = 0, bypassed = 0
  private(set) var changed = 0, wins = 0, losses = 0
  private var swap: (position: Int, original: Int32)?

  private func cell(_ band: Int, _ position: Int, _ rank: Int) -> Int {
    let group = position < 2 ? position : position < 4 ? 2 : position < 7 ? 3 : 4
    return (5 * band + group) * 4 + rank
  }

  private func rate(_ band: Int, _ position: Int, _ rank: Int) -> Double {
    let index = cell(band, position, rank)
    let prior: Double
    switch rank {
    case 0:
      prior = [0.975, 0.984, 0.99, 0.995, 0.999][band]
    case 1, 2:
      // A disagreement near the anchor usually signals a different span.
      // Farther into an exact run the neural suffix is less informative.
      let start = [0.21, 0.26, 0.32, 0.55, 0.89][band]
      prior = min(0.99, start + [0, 0.12, 0.32, 0.44][min(3, position)]
        - (rank == 2 && position < 2 ? 0.10 : 0))
    default:
      let miss = [0.29, 0.21, 0.14, 0.075, 0.007][band]
      prior = 1 - miss * [1, 0.8, 0.55, 0.42, 0.36][index / 4 % 5]
    }
    return (8 * prior + hits[index]) / (8 + trials[index])
  }

  mutating func bypass(_ match: Match, wide: Bool) -> [Int32]? {
    let n = wide && match.path.count == 15 ? 15 : 7
    guard match.path.count >= n else { return nil }
    if match.votes < 3 || match.length < 12 {
      var survival = 1.0
      for i in 0..<n {
        survival *= rate(match.band, i, 3)
        if survival < 0.90 { return nil }
      }
    }
    bypassed += 1
    return Array(match.path.prefix(n))
  }

  // Score verified-prefix length per unit of target work. The wide kernel
  // has just one additional shape (16), so partial wide paths cannot win.
  mutating func select(_ match: Match, ranks: [Int32], draft: [Int32], limit: Int,
                       stops: [Int], schedule: DFlash2.Schedule) -> [Int32] {
    blends += 1
    let cap = min(7, limit)
    var aligned = true, copying = false
    var path = [draft[0]]
    var best = 0.0, reach = 1.0, expected = 1.0, width = 0
    var change: (Int, Int32)?
    for i in 0..<cap {
      let token = draft[1+i]
      if token >= 248044 || stops.contains(Int(token)) { break }
      var chance = schedule.trimmedChance(draft[8+i], depth: i)
      var pick = token
      if aligned && i < match.path.count {
        let other = match.path[i]
        var history = rate(match.band, i, Int(ranks[i]))
        if match.votes >= 2 && i >= 3 { history = max(history, 0.93) }
        if token == other {
          chance = max(chance, history)
        } else if copying || (match.length >= 8 && history > 0.54 && history > chance + 0.04) {
          if !copying { change = (i, token) }
          copying = true
          pick = other
          chance = history
        } else {
          aligned = false
        }
      } else if copying {
        // The remainder was conditioned on a different predecessor.
        break
      }
      path.append(pick)
      reach *= chance
      expected += reach
      let score = expected / schedule.cost(i + 2)
      if score > best { best = score; width = i + 1 }
    }
    if aligned && path.count == 8 && match.path.count == 15 && (match.length >= 16 || match.votes >= 2) {
      for i in 7..<15 {
        reach *= max(match.votes >= 2 ? 0.96 : 0, rate(match.band, i, 3))
        expected += reach
      }
      if expected / schedule.cost(16) > best * 1.05 {
        path += match.path[7...]
        width = 15
        widened += 1
      }
    }
    if let change, change.0 < width {
      swap = change
      changed += 1
    }
    return Array(path.prefix(width + 1))
  }

  // The first mismatch is a valid label. Nothing after it was reached.
  mutating func observe(_ match: Match, ranks: [Int32], verified: ArraySlice<Int32>) {
    defer { swap = nil }
    for (i, token) in verified.prefix(match.path.count).enumerated() {
      let hit = token == match.path[i]
      if let swap, i == swap.position {
        if hit { wins += 1 }
        if token == swap.original { losses += 1 }
      }
      let rank = i < ranks.count ? Int(ranks[i]) : 3
      for evidence in rank == 3 ? [3] : [rank, 3] {
        let j = cell(match.band, i, evidence)
        trials[j] = 0.99 * trials[j] + 1
        hits[j] = 0.99 * hits[j] + (hit ? 1 : 0)
      }
      if !hit { break }
    }
  }
}

// Rank the next unused row on each path by its probability of being
// reached. A suffix cannot be expanded before its parent has a row.
struct FlashFork {
  let common: Int
  var suffix: [Int32]

  static func plan(_ values: [Int32], depth: Int, stops: [Int], budget: Int?) -> [FlashFork] {
    guard values.count == 71, depth >= 2 else { return [] }
    let limit = budget ?? 16
    var scores = [Double](repeating: 0, count: min(depth, 3))
    var paths = scores.indices.map { FlashFork(common: $0+1, suffix: []) }
    var reach = 1.0
    for i in scores.indices {
      let id = values[15+i]
      if id != values[i+1] && id < 248044 && !stops.contains(Int(id)) {
        scores[i] = reach * Double(values[22+i]) / 10000
      }
      if stops.contains(Int(values[i+1])) { break }
      reach *= Double(values[8+i]) / 10000
    }
    // A larger budget is a ceiling. Avoid paying for an entire tree
    // when the best divergence has negligible probability.
    guard let peak = scores.max(), peak >= 0.05 else { return [] }
    var used = depth + 1
    while used < limit, let i = scores.indices.max(by: { scores[$0] < scores[$1] }) {
      let j = i + paths[i].suffix.count
      guard scores[i] > 0, budget != nil || scores[i] >= (j == i ? 0.25 : 0.16) else { break }
      let id = j == i ? values[15+i] : values[29+7*i+j]
      paths[i].suffix.append(id)
      used += 1
      if j+1 == depth || id >= 248044 || stops.contains(Int(id)) {
        scores[i] = 0
      } else {
        scores[i] *= Double(values[50+7*i+j+1]) / 10000
      }
    }
    return paths.filter { !$0.suffix.isEmpty }
  }

  // Compare the complete successor-conditioned paths already emitted by
  // the GPU. A close second choice can have a much stronger continuation.
  static func rerank(_ values: inout [Int32], limit: Int, stops: [Int],
                     schedule: DFlash2.Schedule) -> Bool {
    guard values.count == 71, (2...7).contains(limit) else { return false }
    func utility(_ scores: ArraySlice<Int32>) -> Double {
      let depth = DFlash2.depth(scores, limit: limit, schedule: schedule)
      var reach = 1.0, expected = 1.0
      for (i, score) in scores.prefix(depth).enumerated() {
        reach *= schedule.chance(score, depth: i)
        expected += reach
      }
      return expected / schedule.cost(depth + 1)
    }
    func ordinary(_ id: Int32) -> Bool { id >= 0 && id < 248044 && !stops.contains(Int(id)) }
    guard values[1...limit].allSatisfy(ordinary) else { return false }
    var best = utility(values[8..<15])
    var choice: Int?
    for i in 0..<min(3, limit-1) {
      guard values[22+i] > 0, ordinary(values[15+i]), values[15+i] != values[1+i] else { continue }
      let offset = 29+7*i
      guard values[(offset+i+1)..<(offset+limit)].allSatisfy(ordinary) else { continue }
      var scores = Array(values[8..<15])
      scores[i] = values[22+i]
      for j in (i+1)..<limit { scores[j] = values[50+7*i+j] }
      let score = utility(scores[...])
      if score > best { best = score; choice = i }
    }
    guard let i = choice else { return false }
    // Retain the old primary as an alternative at the divergence. Paths
    // that diverged later were conditioned on the old prefix and expire.
    values.swapAt(1+i, 15+i)
    values.swapAt(8+i, 22+i)
    for j in (i+1)..<7 {
      values.swapAt(1+j, 29+7*i+j)
      values.swapAt(8+j, 50+7*i+j)
      values[22+j] = 0
    }
    return true
  }

  // Primary rows are already budgeted. Each runner-up is mutually
  // exclusive with the primary and the other first divergences. A suffix
  // row can only pay off if every earlier edge of that path was accepted.
  static func profitable(_ values: [Int32], depth: Int, limit: Int, stops: [Int],
                         budget: Int, schedule: DFlash2.Schedule) -> [FlashFork] {
    let primary = depth + 1
    guard values.count == 71, (2...7).contains(depth), primary < budget else { return [] }
    let end = min(7, limit)
    var paths = (0..<min(depth, 3)).map { FlashFork(common: $0+1, suffix: []) }
    var gain = [Double](repeating: 0, count: paths.count)
    var reach = 1.0, expected = 1.0
    for i in 0..<depth {
      let id = values[i+1]
      if i < paths.count {
        let other = values[15+i]
        if other != id && other < 248044 && !stops.contains(Int(other)) {
          gain[i] = reach * Double(values[22+i]) / 10000
        }
      }
      if stops.contains(Int(id)) { break }
      reach *= schedule.chance(values[8+i], depth: i)
      expected += reach
    }

    // Marginal gains decrease within each suffix, so choosing the largest
    // available gain gives the best prefix-closed tree at each total width.
    // Include the single path and charge once for forking the cache. The
    // extra charge beyond eight rows reflects the wider verification path.
    var best = expected / schedule.cost(primary)
    var result = [FlashFork]()
    for rows in (primary+1)...budget {
      guard let i = gain.indices.max(by: { gain[$0] < gain[$1] }), gain[i] > 0 else { break }
      let j = i + paths[i].suffix.count
      let id = j == i ? values[15+i] : values[29+7*i+j]
      paths[i].suffix.append(id)
      expected += gain[i]
      let extra = schedule.slope * (0.75 + 0.5 * Double(max(0, rows-8)))
      let rate = expected / (schedule.cost(rows) + extra)
      if rate > best {
        best = rate
        result = paths.filter { !$0.suffix.isEmpty }
      }
      if j+1 >= end || id >= 248044 || stops.contains(Int(id)) {
        gain[i] = 0
      } else {
        let next = values[29+7*i+j+1]
        gain[i] *= stops.contains(Int(next)) ? 0 : schedule.chance(values[50+7*i+j+1], depth: j+1)
      }
    }
    return result
  }

  func selected(_ winners: [Int32], block: [Int32]) -> Bool {
    winners.prefix(common-1).elementsEqual(block[1..<common]) && winners[common-1] == suffix[0]
  }
}

// Expand only children of an already packed parent. The verifier accepts
// divergences anywhere on the primary path and one continuation per sibling.
// Keep that representation so rollback, caches and sparse masks stay shared.
struct FlashBestTree {
  private struct Edge {
    let id: Int32
    let score: Int32
    let slot: Int
    let depth: Int
    let path: Int  // -1 for a child of the primary path
    let reach: Double
  }
  var block: [Int32]
  var scores = [Int32]()
  var forks = [FlashFork]()
  var forkScores = [[Int32]]()

  static func plan(_ lattice: [Int32], limit: Int, budget: Int, adaptive: Bool, stops: [Int],
                   schedule: DFlash2.Schedule) -> FlashBestTree {
    precondition(lattice.count == 1 + (1 + 6 * 16) * 8)
    let end = min(7, limit)
    let cap = end <= 1 ? 2 : min(16, budget)
    var result = FlashBestTree(block: [lattice[0]])
    var frontier = [Edge]()
    func expand(_ group: Int, depth: Int, path: Int, reach: Double) {
      guard depth < end else { return }
      for rank in 0..<4 {
        let i = 1 + 8 * group + 2 * rank
        let id = lattice[i] >> 4, score = lattice[i+1]
        guard score > 0, id >= 0, id < 248044, !stops.contains(Int(id)) else { continue }
        let chance = schedule.chance(score, depth: depth)
        frontier.append(Edge(id: id, score: score, slot: Int(lattice[i] & 15),
                             depth: depth, path: path, reach: reach * chance))
        // An existing sibling can only have one successor.
        if path >= 0 { break }
      }
    }

    expand(0, depth: 0, path: -1, reach: 1)
    var expected = 1.0, bestRate = 0.0
    var best: FlashBestTree?
    for rows in 2...cap {
      guard let index = frontier.indices.max(by: { frontier[$0].reach < frontier[$1].reach }) else { break }
      let edge = frontier.remove(at: index)
      var path = edge.path
      if path == -1 && edge.depth == result.scores.count {
        result.block.append(edge.id)
        result.scores.append(edge.score)
      } else {
        if path == -1 {
          path = result.forks.count
          result.forks.append(FlashFork(common: edge.depth + 1, suffix: []))
          result.forkScores.append([])
        }
        result.forks[path].suffix.append(edge.id)
        result.forkScores[path].append(edge.score)
      }

      expected += edge.reach
      if adaptive && rows >= 3 {
        let rate = expected / schedule.cost(rows)
        if rate > bestRate { bestRate = rate; best = result }
      }
      if rows == cap { break }
      expand(1 + edge.depth * 16 + edge.slot, depth: edge.depth + 1, path: path, reach: edge.reach)
      if result.forks.count == 3 {
        // Once all branch slots are occupied, only existing paths may grow.
        frontier.removeAll { $0.path == -1 && $0.depth < result.scores.count }
      }
    }
    if result.scores.isEmpty {
      // A stop/control-only distribution still needs the anchor prediction.
      // Preserve the ordinary single-proposal target path for this boundary.
      result.block.append(lattice[1] >> 4)
      result.scores.append(lattice[2])
    }
    return best ?? result
  }

  // All siblings under a reached parent have a target label. A losing
  // branch contributes just its first edge, never its unreachable tail.
  func learn(_ schedule: inout DFlash2.Schedule, primary: Int, selected: Int?, kept: Int) -> Int {
    var labels = 0
    for (i, fork) in forks.enumerated() where fork.common - 1 <= primary {
      let accepted = selected == i ? kept - fork.common : 0
      schedule.recordLabels(forkScores[i][...], accepted: accepted, offset: fork.common - 1)
      labels += min(forkScores[i].count, accepted + 1)
    }
    return labels
  }
}

let adaptiveFork = ProcessInfo.processInfo.environment["BADGER_ADAPTIVE_FORK"] == "1"
private let compactFork = ProcessInfo.processInfo.environment["BADGER_COMPACT_FORK"] == "1"
private let sharedBranch = adaptiveFork || ProcessInfo.processInfo.environment["BADGER_SHARED_BRANCH"] == "1"
private let gpuPlan = ProcessInfo.processInfo.environment["BADGER_GPU_PLAN"] == "1"
private let tuneRows = ProcessInfo.processInfo.environment["BADGER_TUNE_ROWS"] == "1"
private let cycleMS = ProcessInfo.processInfo.environment["BADGER_CYCLE_MS"].flatMap(Double.init)
private let treeEnabled = ProcessInfo.processInfo.environment["BADGER_DFLASH_TREE"] == "1"
private let pruneTree = ProcessInfo.processInfo.environment["BADGER_PRUNE_TREE"] == "1"
private let costTree = ProcessInfo.processInfo.environment["BADGER_COST_TREE"] == "1"
private let rankTree = ProcessInfo.processInfo.environment["BADGER_RANK_TREE"] == "1"
let bestTree = ProcessInfo.processInfo.environment["BADGER_BEST_TREE"] == "1"
private let treeBudget = ProcessInfo.processInfo.environment["BADGER_DFLASH_TREE_ROWS"].flatMap(Int.init)
private let treeDiagnostic = ProcessInfo.processInfo.environment["BADGER_TREE_CHECK"] ?? "0"
private let treeCheck = treeDiagnostic != "0"
private let overlapEnabled = ProcessInfo.processInfo.environment["BADGER_DFLASH_OVERLAP"] == "1"
private let copyEnabled = !fastVerification
  && ProcessInfo.processInfo.environment["BADGER_FLASH_Q8_SLOTS"] == nil
  && ProcessInfo.processInfo.environment["BADGER_FLASH_COPY"] != "0"

// Trace once per worker on disposable cache views. This prepares MLX's
// per-width traces and direct Metal pipelines without committing any rows.
private func preparePlans(_ model: Qwen4ExpModel, _ target: [KVCache],
                          _ anchor: Int32, _ req: Command, _ tuner: inout FlashTuner) throws {
  let cap = bestTree ? (treeBudget ?? 8) : req.depth + 1
  guard !tuner.prepared, req.prompt.count + cap <= contextLimit else { return }
  let start = ProcessInfo.processInfo.systemUptime
  let seed = Array(req.prompt.suffix(cap - 1))
  let ids = MLXArray([anchor] + (0..<(cap-1)).map { seed[$0 % seed.count] })
  let widths = tuneRows ? FlashTuner.widths(upTo: cap) : [cap]
  for n in widths {
    let input = ids[..<n].reshaped(1, n)
    for trial in 0..<(tuneRows ? 2 : 1) {
      let copies = target.map { $0.copy() }
      let begin = ProcessInfo.processInfo.systemUptime
      if bestTree {
        // The longest legal path has eight rows including the anchor.
        var ends = [min(8, n-1)]
        while ends.last! < n { ends.append(min(n, ends.last! + 7)) }
        let common = [0] + Array(repeating: 1, count: ends.count - 1)
        let paths = sharedBranch ? [copies] : [copies] + ends.dropFirst().map { _ in target.map { $0.copy() } }
        let (tokens, _, _) = model.badgerFork(input, caches: paths, common: common, ends: ends)
        eval(tokens)
      } else {
        let result = try model.badgerForward(input, copies, prefill: false)
        eval(result.tokens)
      }
      if trial == 1 {
        tuner.seed(n, ms: 1000 * (ProcessInfo.processInfo.systemUptime - begin) + 2.6)
      }
    }
  }
  tuner.finishPreparing()
  log(String(format: "Flash prepared verification widths %@ in %.3f s",
             String(describing: widths), ProcessInfo.processInfo.systemUptime - start))
}

// At round start, current is the target's next token. The draft cache
// ends immediately before the shifted tokens in pending.
private func speculate(
  _ model: Qwen4ExpModel, _ head: Qwen4ExpMTPDraftModel?,
  _ req: Command, _ prefix: FlashPrefix, _ rows: FlashRows
) throws {
  let startTime = ProcessInfo.processInfo.systemUptime
  let dflash = prefix.dflash
  let resumeAgent = req.agent == true && prefix.enabled && dflash != nil && req.replay == nil
    && !treeEnabled && !gpuPlan && ProcessInfo.processInfo.environment["BADGER_AGENT_RESUME"] == "1"
  let point = try prefix.start(req.prompt, model: model, head: head, retainAgentAnchor: resumeAgent)
  var target = prefix.target
  let confidence = dflash != nil && req.adaptiveRows == true
  guard !(gpuPlan || tuneRows || bestTree || cycleMS != nil || trimDraft || tailExperts < 10)
          || confidence else { throw AdapterError.request }
  var cycleBudget = cycleMS.map(FlashCycleBudget.init(target:))
  let draft = prefix.draft
  let n = point?.length ?? 0
  var current: Int32
  var hidden: MLXArray
  if let point, n == req.prompt.count, let next = point.next {
    current = next
    hidden = point.last
  } else {
    let ids = MLXArray(Array(req.prompt.dropFirst(n))).reshaped(1, -1)
    let boundary = prefix.boundary(n, total: req.prompt.count)
    let env = ProcessInfo.processInfo.environment
    let pipeline: FlashRowPipeline?
    // Match the 64-token reserved tail in Qwen4Exp.prefillStreams.
    if n == 0, req.prompt.count > prefix.step + 64, env["BADGER_FLASH_Q8_SLOTS"] == nil,
       let width = PrefillParameters(stepSize: prefix.step).chunkLength(forChunking: req.prompt.count - 64) {
      let reader = FlashRowPipeline(rows, prompt: req.prompt, boundary: boundary,
        width: width, ahead: env["BADGER_PREFETCH_ROWS"] != "0")
      pipeline = reader
      model.badgerBack(reader.gather)
    } else { pipeline = nil }
    defer { if pipeline != nil { model.badgerBack(rows.gather) } }
    let (first, features, _) = try model.badgerForward(
      ids, target, prefill: true, step: prefix.step,
      boundary: boundary,
      singlePass: resumeAgent && n > 0 && ids.dim(1) <= min(256, prefix.step),
      onChunk: { end, streams in
      prefix.chunk(n + end, streams: streams)
      if n + end < req.prompt.count && ProcessInfo.processInfo.environment["BADGER_FLASH_Q8_SLOTS"] != nil {
        emit("prefill \(n + end)")
      }
    })
    current = first.item(Int32.self)
    if let pipeline, env["BADGER_PROFILE"] == "1" {
      log("Flash rows hits=\(pipeline.hits) wait=\(pipeline.wait)s")
    }
    dflash?.append(features)
    hidden = point.map { concatenated([$0.last, features], axis: 1) } ?? features
  }
  if ProcessInfo.processInfo.environment["BADGER_PROFILE"] == "1" {
    let seconds = ProcessInfo.processInfo.systemUptime - startTime
    log(String(format: "Flash prefill %.3fs for %d fresh IDs | active %.2f GB | peak %.2f GB",
               seconds, req.prompt.count - n, Double(Memory.activeMemory) / 1e9,
               Double(Memory.peakMemory) / 1e9))
  }
  if let reference = req.replay {
    emit("replayStart \(current == reference[0] ? 0 : 1)")
    current = reference[0]
  }
  if req.stops.contains(Int(current)) { return }
  if gpuPlan { try preparePlans(model, target, current, req, &prefix.tuner) }
  emit("prefill \(req.prompt.count)")
  if req.replay == nil { emit(String(current)) }
  var count = 1
  var accepted = 0
  var relaxed = 0
  var proposed = 0
  var rounds = 0
  var pending = MLXArray(Array(req.prompt.dropFirst(max(n, 1))) + [current]).reshaped(1, -1)
  var lastSaved = req.prompt.count
  var fd = pollfd(fd: STDIN_FILENO, events: Int16(POLLIN), revents: 0)
  let profile = ProcessInfo.processInfo.environment["BADGER_PROFILE"] == "1"
  let gpuTrace = ProcessInfo.processInfo.environment["BADGER_GPU_TRACE"] != nil
  let measured = confidence && ProcessInfo.processInfo.environment["BADGER_REQUIRE_AUTO_ROWS"] == "measured"
  guard !treeEnabled || confidence else {
    log("BADGER_DFLASH_TREE requires --verify-rows auto or measured")
    throw AdapterError.request
  }
  let tree = treeEnabled
  let rerank = confidence && ProcessInfo.processInfo.environment["BADGER_DRAFT_LOOKAHEAD"] == "1"
  var candidateRanker: DFlash2.ConfidenceReranker? = confidenceRerank ? .init() : nil
  let budgeted = confidence && ProcessInfo.processInfo.environment["BADGER_EXPERT_BUDGET"] == "1"
  var expertBudget = DFlash2.ExpertBudget()
  var feedback = FlashTreeFeedback(ranked: rankTree)
  var planner = adaptiveFork ? FlashAdaptiveFork(compactFallback: compactFork) : nil
  var changedPaths = 0
  var rankedRounds = 0, rankedRows = 0, displaced = 0, siblingLabels = 0
  var ready: MLXArray?
  var forks = 0, selected = 0, rescued = 0, launches = 0, maxRows = 0
  let calibrated = confidence && ProcessInfo.processInfo.environment["BADGER_CALIBRATE"] == "1"
  var schedule = calibrated ? (dflash?.calibration ?? DFlash2.Schedule()) : DFlash2.Schedule()
  defer {
    if calibrated {
      dflash?.calibration = schedule
      if profile { log("Flash hardware calibration samples=\(schedule.samples)") }
    }
  }
  var plan = FlashDepth(maximum: req.depth)
  var copy = dflash == nil && copyEnabled && req.prompt.count >= 16 ? FlashCopy(req.prompt) : nil
  copy?.record([current], copied: nil)
  // Bypass the neural draft on long repeated spans. Use a stricter match
  // when replacing a confidence-trimmed or reranked path. Every candidate
  // still goes through the selected target verifier.
  let longMatch = trimDraft || confidenceRerank || tailExperts < 10
  var history = dflash != nil && copyEnabled && lookupEnabled
    ? FlashHistory(req.prompt, minimum: blendLookup ? 4 : (longMatch ? 24 : 16)) : nil
  var blender = blendLookup ? FlashBlend() : nil
  history?.record([current])
  var vocabulary: DFlash2.Vocabulary?
  var vocabularyRounds: [Int: Int] = [:]
  if ProcessInfo.processInfo.environment["BADGER_ADAPTIVE_SHORTLIST"] == "1" {
    vocabulary = DFlash2.Vocabulary(wideBase: ProcessInfo.processInfo.environment["BADGER_WIDE_SHORTLIST"] == "1")
    vocabulary?.record(req.prompt.suffix(63))
    vocabulary?.record([current])
  }
  let lookupWidth = wideLookup ? 15 : plan.current
  var nextLookup = blendLookup ? nil : history?.propose(limit: min(lookupWidth, req.count - count), wide: wideLookup)
  // Copied rounds still produce target features needed by future drafts.
  // Project these in batches before the next draft or prefix snapshot.
  var deferred = [MLXArray]()
  func flushFeatures() {
    if !deferred.isEmpty {
      dflash?.append(deferred.count == 1 ? deferred[0] : concatenated(deferred, axis: 1))
      deferred.removeAll(keepingCapacity: true)
    }
  }
  let bins = max(req.depth, lookupWidth, FlashCopy.width) + 1
  var widths = [Int](repeating: 0, count: bins)
  var acceptedBins = [Int](repeating: 0, count: bins)
  let started = ProcessInfo.processInfo.systemUptime
  var draftTime = 0.0
  var verifyTime = 0.0
  defer {
    let elapsed = ProcessInfo.processInfo.systemUptime - started
    if profile && rounds > 0 {
      if vocabulary != nil {
        let summary = vocabularyRounds.keys.sorted().map { "\($0)=\(vocabularyRounds[$0]!)" }
        log("Flash adaptive draft prefix rounds " + summary.joined(separator: " "))
      }
      if let blender {
        log("Flash blend rounds=\(blender.blends) wide=\(blender.widened) skipped=\(blender.bypassed) changed=\(blender.changed) wins=\(blender.wins) losses=\(blender.losses)")
      }
      if let history {
        log("Flash lookup attempts=\(history.attempts) accepted=\(history.accepted)/\(history.proposed)")
      }
      if let copy {
        log("Flash copy attempts=\(copy.attempts) accepted=\(copy.accepted)/\(copy.proposed)")
      }
      log("Flash forks=\(forks) selected=\(selected) rescued=\(rescued) prelaunches=\(launches) maxTreeRows=\(maxRows)")
      if tuneRows { log("Flash row tuning samples=\(prefix.tuner.completed) width:visits:kept:ms \(prefix.tuner.report)") }
      if costTree {
        log("Flash tree cost samples=\(prefix.treeCosts.observations) selectorLabels=\(feedback.labels) width/visits/ms \(prefix.treeCosts.report)")
      }
      if let cycleMS { log("Flash cycle target ms=\(cycleMS)") }
      if gpuPlan { log("Flash scheduled rows enabled lazy=\(!tree)") }
      if let planner {
        log("Flash adaptive fork labels=\(planner.labels) misses=\(planner.misses) runnerHits=\(planner.runnerHits) covered=\(planner.covered) resized=\(planner.resized) displaced=\(planner.displaced) width/visits/ms \(prefix.treeCosts.report)")
      }
      if sharedBranch { log("Flash shared branch commits=\(forks)") }
      if rerank { log("Flash draft lookahead changed=\(changedPaths)") }
      if let ranker = candidateRanker {
        log("Flash confidence rerank changed=\(ranker.changed) reached=\(ranker.reached) wins=\(ranker.wins) losses=\(ranker.losses)")
      }
      if bestTree {
        log("Flash best tree rounds=\(rankedRounds) rows=\(rankedRows) changed=\(displaced) labels=\(siblingLabels)")
      }
      if budgeted { log("Flash expert budget rows=\(rounds + proposed) unused=\(proposed - accepted)") }
      if trimDraft || tailExperts < 10 {
        let routes = 48 * (10 * rounds + tailExperts * proposed)
        log("Flash verification work rows=\(rounds + proposed) unused=\(proposed - accepted) routed=\(routes)")
      }
      log("Flash depth counts \(widths)")
      let ms = 1000 / Double(rounds)
      // Count tokens actually emitted after the initial token. The last
      // verified prefix can extend beyond EOS or the requested length.
      let extra = max(0, elapsed - draftTime - verifyTime)
      let budget = (Double(count - 1) / 200) * ms
      log(String(format: "Flash profile | %d rounds | draft %.3f ms | verify %.3f ms | other %.3f ms | budget at 200 t/s %.3f ms | emitted %d | accepted histogram %@",
        rounds, draftTime * ms, verifyTime * ms, extra * ms, budget, count - 1,
        String(describing: acceptedBins)))
    }
    if fastVerification { log("Flash approximate relaxed=\(relaxed) emitted=\(count - 1)") }
    log("rounds=\(rounds) accepted=\(accepted)/\(proposed) draft=\(draftTime) verify=\(verifyTime)")
  }
  while count < req.count {
    if poll(&fd, 1, 0) > 0 {
      _ = readLine()
      break
    }
    let begin = ProcessInfo.processInfo.systemUptime
    let match = blendLookup ? history?.continuation(
      limit: FlashBlend.budget(width: lookupWidth, remaining: req.count - count), stops: req.stops) : nil
    let lookup = match.flatMap { blender?.bypass($0, wide: wideLookup) } ?? nextLookup
    var ranks = [Int32]()
    let copied = lookup ?? copy?.propose(remaining: req.count - count, mtp: plan.current)
    var depth = copied?.count ?? min(plan.current, req.count - count)
    let cap = bestTree ? (treeBudget ?? 8) : req.depth + 1
    let tunedCap = tuneRows && copied == nil ? prefix.tuner.choose(upTo: cap) : nil
    let scheduled = gpuPlan && !tree && copied == nil
    if scheduled, let tunedCap { depth = min(depth, tunedCap - 1) }
    let proposals: MLXArray?
    // With one output left the anchor is sufficient. Replay still needs
    // the candidate ranks for its last diagnostic record.
    let anchorOnly = trimDraft && count + 1 == req.count && req.replay == nil
    if anchorOnly || lookup != nil {
      proposals = nil
    } else if let dflash {
      flushFeatures()
      if profile, let prefix = vocabulary?.prefix { vocabularyRounds[prefix, default: 0] += 1 }
      let path = ready ?? dflash.propose(model, anchor: current, confidence: confidence,
        tree: tree || rerank || confidenceRerank || adaptiveFork, draftPrefix: vocabulary?.prefix,
        replay: req.replay?[count...], history: match?.path)
      ready = nil
      if scheduled || (overlapEnabled && !confidence) { asyncEval(path) }
      proposals = confidence && !scheduled ? path : path[0...depth]
    } else if let head {
      // Teacher-force the accepted prefix on the MTP head, then chain
      // its own hidden streams only for the speculative suffix.
      var prediction: (MLXArray, MLXArray)?
      for start in stride(from: 0, to: pending.dim(1), by: 512) {
        let range = start..<min(start + 512, pending.dim(1))
        prediction = head.badgerPredict(model, pending[0..., range], hidden[0..., range], draft)
        if range.upperBound < pending.dim(1) { eval(draft) }
      }
      if copied != nil {
        // Materialize only the committed shifted prefix. No draft guesses
        // are appended or trimmed on this path, even on a partial hit.
        asyncEval(draft)
        proposals = nil
      } else {
        var guesses = [MLXArray(current).reshaped(1, 1)]
        var (token, h) = prediction!
        for i in 0..<depth {
          guesses.append(token.reshaped(1, 1))
          if i + 1 < depth { (token, h) = head.badgerPredict(model, token.reshaped(1, 1), h, draft) }
        }
        proposals = concatenated(guesses, axis: 1)
      }
    } else { throw AdapterError.checkpoint }
    // Short tool calls often end before the ordinary decode checkpoint.
    // Bound the extra snapshots to the beginning of the response.
    let interval = req.agent == true && lastSaved - req.prompt.count < 384 ? 64 : 192
    let snapshot = rounds == 0 || prefix.tokens.count - lastSaved >= interval
    // The draft graph has captured its cache inputs. On checkpoint rounds
    // let the GPU finish it while the CPU snapshots committed target state.
    if snapshot && prefix.enabled { flushFeatures() }
    if snapshot && prefix.enabled, let proposals { asyncEval(proposals) }
    if rounds == 0 {
      prefix.save(.prompt, at: req.prompt.count, streams: hidden, next: current)
    } else if snapshot {
      lastSaved = prefix.tokens.count
      prefix.save(.generated, at: lastSaved, streams: hidden, next: current, retainPrevious: req.agent == true)
    }
    var scores = ArraySlice<Int32>()
    var branches = [FlashFork]()
    var ranked: FlashBestTree?
    var lattice: [Int32]?
    var evidence: [Int32]?
    var rankedWinner: Int?
    var block: [Int32]
    let lazyTarget = scheduled || (overlapEnabled && dflash != nil && !confidence && copied == nil)
    if anchorOnly {
      block = [current]
      depth = 0
    } else if let copied {
      block = [current] + copied
    } else if lazyTarget {
      block = [] // Submit the target graph before reading draft IDs on the host.
    } else if let proposals {
      var values = proposals.asArray(Int32.self)
      let limit = depth
      if adaptiveFork { evidence = match == nil ? values : Array(values.prefix(71)) }
      if let match, var controller = blender {
        ranks = Array(values.suffix(7))
        values.removeLast(7)
        block = controller.select(match, ranks: ranks, draft: values,
          limit: min(depth, req.count - count - 1), stops: req.stops, schedule: schedule)
        depth = block.count - 1
        blender = controller
      } else if bestTree {
        if costTree { lattice = values }
        let budget = tunedCap ?? treeBudget ?? 8
        let choice = costTree
          ? FlashBestTree.measured(values, limit: depth, budget: budget, stops: req.stops,
                                   schedule: schedule, costs: prefix.treeCosts, feedback: feedback,
                                   remaining: req.count - count)
          : FlashBestTree.plan(values, limit: depth, budget: budget,
                               adaptive: tunedCap == nil && treeBudget == nil,
                               stops: req.stops, schedule: schedule)
        ranked = choice
        block = choice.block
        scores = choice.scores[...]
        branches = choice.forks
        let rows = block.count + branches.reduce(0) { $0 + $1.suffix.count }
        rankedRounds += 1
        rankedRows += rows
        if !branches.isEmpty && block.count < min(rows, depth + 1) { displaced += 1 }
        depth = scores.count
      } else if confidence {
        if rerank && FlashFork.rerank(&values, limit: depth, stops: req.stops, schedule: schedule) {
          changedPaths += 1
        }
        scores = values[8..<15]
        // Keep the calibrated primary depth. The row budget only caps
        // verification work and never forces a longer primary path.
        if trimDraft {
          depth = DFlash2.trimmedDepth(scores, path: values, limit: limit, remaining: req.count - count,
                                       stops: req.stops, schedule: schedule)
        } else {
          depth = budgeted
            ? expertBudget.depth(scores, limit: limit, schedule: schedule)
            : DFlash2.depth(scores, limit: limit, schedule: schedule)
          if let cycleBudget { depth = cycleBudget.limit(depth) }
        }
        if let treeBudget, tree { depth = min(depth, treeBudget - (pruneTree ? 1 : 2)) }
        // Decide width before using the runner-up. The alternative and
        // its conditional suffix must fit the same target verification.
        if confidenceRerank {
          candidateRanker?.rerank(&values, depth: depth, stops: req.stops)
          scores = values[8..<15]
        }
        block = Array(values.prefix(depth + 1))
        if tree {
          branches = pruneTree
            ? FlashFork.profitable(values, depth: depth, limit: limit, stops: req.stops,
                                   budget: treeBudget ?? 16, schedule: schedule)
            : FlashFork.plan(values, depth: depth, stops: req.stops, budget: treeBudget)
        }
      } else {
        block = values
      }
      if let evidence, let choice = planner?.plan(evidence, block: block, limit: limit,
          remaining: req.count - count, stops: req.stops, schedule: schedule,
          costs: prefix.treeCosts, protect: match != nil) {
        block = choice.block
        depth = block.count - 1
        if let fork = choice.fork { branches = [fork] }
      }
      if depth > 1 {
        for layer in draft where layer.trim(depth - 1) != depth - 1 { throw AdapterError.request }
      }
    } else { throw AdapterError.request }
    let verify = ProcessInfo.processInfo.systemUptime
    var predicted: [Int32]
    let streams: MLXArray
    let margins: [Float]?
    var projection: DFlash2.Projection?
    var sibling: (common: Int, split: Int)?
    var prepare: ((MLXArray) -> Void)?
    if overlapEnabled, let dflash, lookup == nil, count + 1 < req.count {
      prepare = { projection = dflash.prepare($0) }
    }
    if !branches.isEmpty {
      forks += 1
      var packed = block
      var ends = [block.count]
      var caches = [target]
      for branch in branches {
        packed += branch.suffix
        ends.append(packed.count)
        if !sharedBranch { caches.append(target.map { $0.copy() }) }
      }
      maxRows = max(maxRows, packed.count)
      let reference = treeCheck ? target.map { $0.copy() } : []
      let common = [0] + branches.map(\.common)
      let (winners, taps, commitPath) = model.badgerFork(MLXArray(packed).reshaped(1, -1),
        caches: caches, common: common, ends: ends, onDraft: prepare)
      let all = winners.asArray(Int32.self)
      if treeCheck {
        for i in ends.indices {
          let indices = i == 0 ? Array(0..<ends[0]) :
            Array(0..<branches[i-1].common) + Array(ends[i-1]..<ends[i])
          let ids = indices.map { packed[$0] }
          let expected = indices.map { all[$0] }
          if treeDiagnostic == "isolated" {
            // Preserve the numerical kernel shape. Every other suffix changes,
            // including the main path after the last shared ancestor.
            let changed = packed.enumerated().map { j, token -> Int32 in
              indices.contains(j) ? token : (token == 33 ? 34 : 33)
            }
            let copies = (sharedBranch ? [0] : ends).map { _ in reference.map { $0.copy() } }
            let (testIDs, testTaps, _) = model.badgerFork(MLXArray(changed).reshaped(1, -1),
              caches: copies, common: common, ends: ends)
            let rows = MLXArray(indices.map { Int32($0) })
            let original = take(taps, rows, axis: 1)
            let perturbed = take(testTaps, rows, axis: 1)
            guard take(testIDs, rows, axis: 1).asArray(Int32.self) == expected,
                  (original .== perturbed).all().item(Bool.self) else {
              log("Flash tree isolation failure on path \(i) of \(ends.count)")
              throw AdapterError.checkpoint
            }
            continue
          }
          let serial = try model.badgerForward(MLXArray(ids).reshaped(1, -1),
            reference.map { $0.copy() }, prefill: false)
          guard serial.tokens.asArray(Int32.self) == expected else {
            log("Flash tree mismatch ids=\(ids) serial=\(serial.tokens.asArray(Int32.self)) packed=\(expected)")
            throw AdapterError.checkpoint
          }
        }
      }
      // Replay selects the path matching the supplied continuation. Keep
      // the real target predictions for measuring divergence below.
      let labels = req.replay.map { Array($0[count...].prefix(7)) } ?? all
      if let i = branches.firstIndex(where: { $0.selected(labels, block: block) }) {
        let fork = branches[i]
        rankedWinner = i
        commitPath(i + 1)
        sibling = (fork.common, ends[i])
        selected += 1
        if !sharedBranch {
          target = caches[i+1]
          prefix.adopt(target)
        }
        block = Array(block.prefix(fork.common)) + fork.suffix
        predicted = Array(all.prefix(fork.common)) + all[ends[i]..<ends[i+1]]
        streams = concatenated([taps[0..., ..<fork.common], taps[0..., ends[i]..<ends[i+1]]], axis: 1)
      } else {
        commitPath(0)
        predicted = Array(all.prefix(ends[0]))
        streams = taps[0..., ..<ends[0]]
      }
      margins = nil
    } else {
      let ids = lazyTarget ? proposals! : MLXArray(block)
      let result = try model.badgerForward(ids.reshaped(1, -1), target, prefill: false, onDraft: prepare)
      if let gaps = result.gaps { eval(result.tokens, gaps) }
      predicted = result.tokens.asArray(Int32.self)
      if lazyTarget { block = ids.asArray(Int32.self) }
      margins = result.gaps?.asArray(Float.self)
      streams = result.streams
    }
    draftTime += verify - begin
    let finished = ProcessInfo.processInfo.systemUptime
    verifyTime += finished - verify
    if gpuTrace {
      let rows = depth + 1 + branches.reduce(0) { $0 + $1.suffix.count }
      log("BadgerRound \(rounds) \(rows) \(begin) \(verify) \(finished)")
    }
    let actual = req.replay == nil ? nil : predicted
    if let reference = req.replay {
      for i in predicted.indices where count+i < reference.count {
        predicted[i] = reference[count+i]
      }
    }
    var kept = 1
    while kept < block.count {
      let i = kept - 1
      if predicted[i] != block[kept] {
        // 248044 starts the Flash Next added-token range. Keep control
        // tokens and client stop IDs strict in both directions.
        guard let margins, margins[i] >= 0, margins[i] <= draftMargin,
          predicted[i] < 248044, block[kept] < 248044,
          !req.stops.contains(Int(predicted[i])), !req.stops.contains(Int(block[kept]))
        else { break }
        predicted[i] = block[kept]
        relaxed += 1
      }
      kept += 1
      if req.stops.contains(Int(block[kept - 1])) { break }
    }
    // Each verified input supplies the *next* prediction. Leave the stop
    // or final unprocessed bonus outside both caches, even on a full hit.
    if resumeAgent || blendLookup {
      kept = min(kept, req.count - count)
      if let stop = predicted.prefix(kept).firstIndex(where: { req.stops.contains(Int($0)) }) {
        kept = stop + 1
      }
    }
    if let sibling { rescued += kept - sibling.common }
    candidateRanker?.observe(predicted.prefix(min(kept, req.count - count)))
    if let evidence, req.replay == nil {
      planner?.observe(evidence, verified: predicted.prefix(min(kept, req.count - count)),
                       stops: req.stops, fork: branches.first)
    }
    if let lattice {
      feedback.observe(lattice, winners: predicted.prefix(min(kept, req.count - count)))
    } else if let ranked {
      let primary = sibling.map { $0.common - 1 } ?? (kept - 1)
      siblingLabels += ranked.learn(&schedule, primary: primary, selected: rankedWinner, kept: kept)
      // Hardware calibration records primary labels below.
      if !calibrated { schedule.recordLabels(scores, accepted: primary) }
    }
    if calibrated && copied == nil {
      let rows = depth + 1 + branches.reduce(0) { $0 + $1.suffix.count }
      // Only the primary path up to its first mismatch has target labels.
      schedule.record(rows: rows, scores: scores.prefix(depth),
                      accepted: sibling.map { $0.common - 1 } ?? (kept - 1),
                      ms: 1000 * (ProcessInfo.processInfo.systemUptime - begin))
    } else if measured && lookup == nil && branches.isEmpty {
      schedule.observe(scores.prefix(depth), accepted: kept - 1,
                       ms: 1000 * (ProcessInfo.processInfo.systemUptime - begin))
    }
    if let tunedCap, req.count - count >= cap {
      // Score the requested cap, including any early stop by the planner.
      prefix.tuner.record(rows: tunedCap, kept: kept,
        ms: 1000 * (ProcessInfo.processInfo.systemUptime - begin))
    }
    if budgeted && copied == nil { expertBudget.record(depth: depth, kept: kept, schedule: schedule) }
    if let actual, let ranks = dflash?.referenceRanks {
      let emitted = min(kept, req.count - count)
      let mismatches = (0..<emitted).filter { actual[$0] != predicted[$0] }.count
      let rows = depth + 1 + branches.reduce(0) { $0 + $1.suffix.count }
      let recovered = sibling.map { max(0, emitted - $0.common) } ?? 0
      // Position, widths, coverage and timing only. The diagnostic stream
      // contains neither the forced continuation nor any model token IDs.
      emit("replay \(count) \(rows) \(depth) \(block.count-1) \(kept-1) \(emitted) \(recovered) \(mismatches) \(1000*(finished-verify)) \(ranks.asArray(Int32.self))")
    }
    if profile { widths[depth] += 1 }
    rounds += 1
    if profile { acceptedBins[kept - 1] += 1 }
    accepted += kept - 1
    proposed += depth + branches.reduce(0) { $0 + $1.suffix.count }
    if let match { blender?.observe(match, ranks: ranks, verified: predicted.prefix(kept)) }
    history?.record(predicted.prefix(kept), copied: lookup?.count ?? 0, match: match)
    vocabulary?.record(predicted.prefix(kept))
    nextLookup = blendLookup ? nil : history?.propose(limit: min(lookupWidth, req.count - count - kept), wide: wideLookup)
    // The draft only depends on the selected taps and bonus ID. Enqueue
    // before the host rolls back target caches and streams accepted tokens.
    if overlapEnabled, let dflash, nextLookup == nil, count + kept < req.count,
       !predicted.prefix(kept).contains(where: { req.stops.contains(Int($0)) }) {
      flushFeatures()
      if let projection {
        dflash.commit(projection, kept: kept, sibling: sibling)
      } else {
        dflash.append(streams[0..., 0..<kept])
      }
      let path = dflash.propose(model, anchor: predicted[kept-1], confidence: confidence, tree: tree || rerank,
                                draftPrefix: vocabulary?.prefix)
      asyncEval(path)
      ready = path
      launches += 1
    }
    if dflash == nil && copied == nil && adaptive { plan.observe(proposed: depth, accepted: kept - 1) }
    for layer in target {
      if let rec = layer as? MambaCache {
        guard rec.badgerCommit(kept, width: block.count) else { throw AdapterError.checkpoint }
      } else if kept < block.count && layer.trim(block.count - kept) != block.count - kept {
        throw AdapterError.request
      }
    }
    prefix.commit(block.prefix(kept))
    copy?.record(predicted.prefix(kept), copied: copied?.count)
    var stopped = false
    for id in predicted.prefix(kept) {
      if count >= req.count || req.stops.contains(Int(id)) {
        if !resumeAgent { return }
        stopped = true
        break
      }
      if req.replay == nil { emit(String(id)) }
      count += 1
    }
    current = predicted[kept - 1]
    hidden = streams[0..., 0..<kept]
    if history != nil && ready == nil {
      deferred.append(hidden)
      if deferred.count >= 16 { flushFeatures() }
    } else if ready == nil {
      dflash?.append(hidden)
    }
    if stopped { break }
    pending = MLXArray(Array(predicted.prefix(kept))).reshaped(1, -1)
    // Verification has synchronized on the GPU and cache commit is complete.
    // Exclude replay diagnostics from draft time and never learn from cache checks.
    // Per-dispatch traces change launch latency. Use identical timing priors
    // for both GPU diagnostics so tracing cannot change the proposed widths.
    if evidence != nil && depth <= 7 && !treeCheck && !gpuTrace && req.replay == nil {
      // depth is the original primary width even after a sibling wins.
      // Include synchronized target work and host commit in cycle cost.
      let rows = depth + 1 + (branches.first?.suffix.count ?? 0)
      prefix.treeCosts.record(rows: rows, fork: !branches.isEmpty,
                              ms: 1000 * (ProcessInfo.processInfo.systemUptime - begin))
    } else if costTree && !treeCheck, let ranked {
      let rows = ranked.block.count + ranked.forks.reduce(0) { $0 + $1.suffix.count }
      let elapsed = req.replay == nil ? ProcessInfo.processInfo.systemUptime - begin : finished - verify + 0.0026
      prefix.treeCosts.record(rows: rows, fork: !ranked.forks.isEmpty, ms: elapsed * 1000)
    }
    cycleBudget?.record(depth: depth, ms: 1000 * (ProcessInfo.processInfo.systemUptime - begin))
  }
  // A tool result usually extends the entire assistant turn. Save only
  // committed inputs, including after cancellation between decode rounds.
  // Keep the periodic checkpoint for clients that rewrite the closing JSON.
  if resumeAgent && prefix.tokens.count > lastSaved {
    flushFeatures()
    prefix.save(.generated, at: prefix.tokens.count, streams: hidden, retainPrevious: true)
  }
}

private let blendLookup = ProcessInfo.processInfo.environment["BADGER_BLEND_LOOKUP"] == "1"
private let wideLookup = ProcessInfo.processInfo.environment["BADGER_WIDE_LOOKUP"] == "1"
private let lookupEnabled = ProcessInfo.processInfo.environment["BADGER_DFLASH_LOOKUP"] == "1"
private let fastVerification = ProcessInfo.processInfo.environment["BADGER_FLASH_FAST"] == "1"
private let trimDraft = ProcessInfo.processInfo.environment["BADGER_TRIM_DRAFT"] == "1"
private let confidenceRerank = ProcessInfo.processInfo.environment["BADGER_CONFIDENCE_RERANK"] == "1"
private let tiledInputs = ProcessInfo.processInfo.environment["BADGER_TILED_INPUTS"] == "1"
private let tailExperts = Int(ProcessInfo.processInfo.environment["BADGER_TAIL_EXPERTS"] ?? "10") ?? 0
private let draftMargin: Float = 1.5

private func serve(_ root: URL) throws {
  let kernels = ["BADGER_FLASH_PAIR", "BADGER_FLASH_WIDE", "BADGER_FLASH_INT8",
                 "BADGER_FLASH_M5", "BADGER_FLASH_M5_DRAFT", "BADGER_FLASH_M5_HEADS", "BADGER_FLASH_M5_MOE",
                 "BADGER_FLASH_SHORT", "BADGER_FLASH_DRAFT_Q8"]
  let enabled = kernels.filter { ProcessInfo.processInfo.environment[$0] == "1" }
  for key in kernels + ["BADGER_ADAPTIVE_MTP", "BADGER_OVERLAP_ROWS", "BADGER_FLASH_COPY",
                        "BADGER_COMPACT_DELTA", "BADGER_Q4_CONTIGUOUS", "BADGER_DFLASH_LOOKUP",
                        "BADGER_DFLASH_TREE", "BADGER_DFLASH_OVERLAP", "BADGER_PRUNE_TREE",
                        "BADGER_BEST_TREE", "BADGER_SHARED_BRANCH", "BADGER_GPU_PLAN", "BADGER_COST_TREE", "BADGER_FUSED_RESIDUAL", "BADGER_REPLAY",
                        "BADGER_VECTOR_Q4", "BADGER_DRAFT_TOPK", "BADGER_RANK_TREE", "BADGER_FULLK_MOE",
                        "BADGER_STREAM_Q4", "BADGER_TRIM_DRAFT", "BADGER_TILED_INPUTS", "BADGER_CONFIDENCE_RERANK",
                        "BADGER_AGENT_RESUME", "BADGER_BLOCKED_QSA", "BADGER_DRAFT_KV", "BADGER_WIDE_LOOKUP", "BADGER_BLEND_LOOKUP", "BADGER_ADAPTIVE_FORK",
                        "BADGER_PACKED_Q4", "BADGER_PACKED_EXACT", "BADGER_COMPACT_THREE", "BADGER_TILED_HEAD",
                        "BADGER_DRAFT_QKV", "BADGER_WIDE_SHORTLIST", "BADGER_ADAPTIVE_SHORTLIST", "BADGER_COLUMN_COST",
                        "BADGER_ROUTER_REUSE", "BADGER_TUNE_ROWS", "BADGER_COLUMN_MOE", "BADGER_EXPERT_BUDGET", "BADGER_FUSE_RECURRENT", "BADGER_DRAFT_LOOKAHEAD", "BADGER_PERSISTENT", "BADGER_DENSITY"] {
    if let setting = ProcessInfo.processInfo.environment[key], !["0", "1"].contains(setting) {
      log("\(key) must be 0 or 1")
      throw AdapterError.request
    }
  }
  let draftPath = ProcessInfo.processInfo.environment["BADGER_FLASH_DFLASH2_FILE"]
  if ProcessInfo.processInfo.environment["BADGER_DFLASH_TREE_ROWS"] != nil,
     !treeEnabled || !(4...16).contains(treeBudget ?? 0) {
    log("BADGER_DFLASH_TREE_ROWS requires tree mode and a row budget from 4 through 16")
    throw AdapterError.request
  }
  let env = ProcessInfo.processInfo.environment
  guard (1...10).contains(tailExperts), (env["BADGER_TAIL_EXPERTS"] ?? "10") == String(tailExperts) else {
    log("BADGER_TAIL_EXPERTS must be an integer from 1 to 10")
    throw AdapterError.request
  }
  if compactFork && !adaptiveFork {
    log("BADGER_COMPACT_FORK requires BADGER_ADAPTIVE_FORK")
    throw AdapterError.request
  }
  if adaptiveFork {
    let required = ["BADGER_COMPACT_DELTA", "BADGER_DRAFT_TOPK", "BADGER_FLASH_PAIR",
                    "BADGER_HYBRID_MOE", "BADGER_COLUMN_MOE", "BADGER_DIRECT_METAL"]
    guard trimDraft, tiledInputs, required.allSatisfy({ env[$0] == "1" }),
          env["BADGER_SHARED_BRANCH"] != "1", env["BADGER_STREAM_Q4"] != "1",
          env["BADGER_PACKED_Q4"] != "1", env["BADGER_FLASH_Q8_SLOTS"] == nil,
          env["BADGER_EXPERTS", default: "grouped"] == "grouped",
          !treeCheck || treeDiagnostic == "isolated" else {
      log("BADGER_ADAPTIVE_FORK requires trimmed, tiled DFlash2 with compact state, ranked drafts and direct paired hybrid Q4 columns")
      throw AdapterError.request
    }
  }
  if blendLookup {
    guard lookupEnabled, copyEnabled, trimDraft, env["BADGER_DRAFT_TOPK"] == "1" else {
      log("BADGER_BLEND_LOOKUP requires Q4, draft trimming, ranked candidates and history lookup")
      throw AdapterError.request
    }
    log("Flash blended history enabled")
  }
  if wideLookup {
    guard lookupEnabled, trimDraft, tiledInputs, env["BADGER_COMPACT_DELTA"] == "1" else {
      log("BADGER_WIDE_LOOKUP requires lookup, draft trimming, tiled inputs and compact delta")
      throw AdapterError.request
    }
    log("Flash history verification up to 16 rows")
  }
  if tiledInputs {
    guard draftPath != nil, env["BADGER_FLASH_M5_HEADS"] == "1",
          env["BADGER_FLASH_INT8"] != "1", !treeEnabled else {
      log("BADGER_TILED_INPUTS requires single-path DFlash2 and --m5-matmul heads without INT8 activations")
      throw AdapterError.request
    }
  }
  if trimDraft || tailExperts < 10 || confidenceRerank {
    guard draftPath != nil, env["BADGER_REQUIRE_AUTO_ROWS"] == "1", !treeEnabled,
          !fastVerification, !gpuPlan, !tuneRows, !overlapEnabled,
          env["BADGER_CYCLE_MS"] == nil, env["BADGER_EXPERT_BUDGET"] != "1",
          env["BADGER_DRAFT_LOOKAHEAD"] != "1", env["BADGER_CALIBRATE"] != "1" else {
      log("BADGER_TRIM_DRAFT, BADGER_TAIL_EXPERTS and BADGER_CONFIDENCE_RERANK require single-path DFlash2 auto without another scheduler")
      throw AdapterError.request
    }
    if trimDraft { log("Flash draft trimming enabled") }
    if confidenceRerank { log("Flash confidence reranking enabled") }
  }
  if tailExperts < 10 {
    guard ["1","2","3"].contains(env["BADGER_HYBRID_MOE"] ?? ""),
          env["BADGER_STREAM_Q4"] != "1", env["BADGER_PACKED_Q4"] != "1" else {
      log("BADGER_TAIL_EXPERTS requires hybrid resident Q4 columns without packing")
      throw AdapterError.request
    }
    log("Approximate DFlash2 verification with 10 anchor experts and \(tailExperts) per later row. Output can change.")
  }
  if rankTree && !costTree {
    log("BADGER_RANK_TREE requires BADGER_COST_TREE=1")
    throw AdapterError.request
  }
  if env["BADGER_DRAFT_TOPK"] == "1" {
    guard draftPath != nil, env["BADGER_TILED_HEAD"] == "1", env["BADGER_REQUIRE_AUTO_ROWS"] == "1" else {
      log("BADGER_DRAFT_TOPK requires the tiled head and automatic DFlash2 rows")
      throw AdapterError.request
    }
    log("Flash ranked FP32 draft candidates enabled")
  }
  if env["BADGER_VECTOR_Q4"] == "1" {
    guard ["1","2","3"].contains(env["BADGER_HYBRID_MOE"] ?? "") else {
      log("BADGER_VECTOR_Q4 requires BADGER_HYBRID_MOE=1, 2 or 3")
      throw AdapterError.request
    }
    log("Flash vector Q4 experts enabled")
  }
  if rankTree { log("Flash calibrated tree ranking enabled") }
  if costTree {
    guard bestTree, sharedBranch, !gpuPlan, !tuneRows, !lookupEnabled, draftPath != nil,
          env["BADGER_REQUIRE_AUTO_ROWS"] == "1", env["BADGER_CALIBRATE"] != "1" else {
      log("BADGER_COST_TREE requires shared best-first DFlash2 with automatic rows and no other scheduler")
      throw AdapterError.request
    }
  }
  if bestTree && (!treeEnabled || pruneTree || env["BADGER_DRAFT_LOOKAHEAD"] == "1") {
    log("BADGER_BEST_TREE requires BADGER_DFLASH_TREE without pruning or lookahead")
    throw AdapterError.request
  }
  if sharedBranch && !treeEnabled && !adaptiveFork {
    log("BADGER_SHARED_BRANCH requires BADGER_DFLASH_TREE")
    throw AdapterError.request
  }
  let packed = env["BADGER_PACKED_Q4"] == "1"
  let streamQ4 = env["BADGER_STREAM_Q4"] == "1"
  if streamQ4 && (!["1","2","3"].contains(env["BADGER_HYBRID_MOE"] ?? "") || packed) {
    log("BADGER_STREAM_Q4 requires BADGER_HYBRID_MOE=1, 2 or 3 without BADGER_PACKED_Q4")
    throw AdapterError.request
  }
  let fullK = env["BADGER_FULLK_MOE"] == "1"
  if fullK && (!packed || env["BADGER_PACKED_EXACT"] == "1") {
    log("BADGER_FULLK_MOE requires BADGER_PACKED_Q4=1 without BADGER_PACKED_EXACT")
    throw AdapterError.request
  }
  if env["BADGER_FUSED_RESIDUAL"] == "1" {
    guard draftPath != nil else {
      log("BADGER_FUSED_RESIDUAL requires --dflash2")
      throw AdapterError.request
    }
    log("Flash fused recurrent residual enabled")
  }
  if let hybrid = env["BADGER_HYBRID_MOE"], hybrid != "0" {
    guard ["1","2","3"].contains(hybrid), env["BADGER_COLUMN_MOE"] == "1",
          !packed, env["BADGER_FLASH_Q8_SLOTS"] == nil else {
      log("BADGER_HYBRID_MOE requires 1, 2 or 3 and resident Q4 columns without BADGER_PACKED_Q4")
      throw AdapterError.request
    }
    log("Flash hybrid Q4 experts mode=\(hybrid)")
  }
  if env["BADGER_CYCLE_MS"] != nil {
    guard let cycleMS, (1...1000).contains(cycleMS), draftPath != nil,
          env["BADGER_REQUIRE_AUTO_ROWS"] == "1", !fastVerification, !treeEnabled,
          !gpuPlan, !tuneRows, !lookupEnabled, env["BADGER_CALIBRATE"] != "1",
          env["BADGER_EXPERT_BUDGET"] != "1", env["BADGER_DRAFT_LOOKAHEAD"] != "1" else {
      log("BADGER_CYCLE_MS requires 1–1000 ms, strict single-path DFlash2 and --verify-rows auto without other schedulers")
      throw AdapterError.request
    }
  }
  if env["BADGER_COLUMN_COST"] == "1" &&
     ((!packed && env["BADGER_COLUMN_MOE"] != "1") || env["BADGER_REQUIRE_AUTO_ROWS"] == nil) {
    log("BADGER_COLUMN_COST requires adaptive rows and column experts")
    throw AdapterError.request
  }
  if (env["BADGER_WIDE_SHORTLIST"] == "1" || env["BADGER_ADAPTIVE_SHORTLIST"] == "1")
      && env["BADGER_FLASH_SHORT"] != "1" {
    log("BADGER_WIDE_SHORTLIST and BADGER_ADAPTIVE_SHORTLIST require --draft-shortlist")
    throw AdapterError.request
  }
  if env["BADGER_DRAFT_QKV"] == "1" && draftPath == nil {
    log("BADGER_DRAFT_QKV requires --dflash2")
    throw AdapterError.request
  }
  if env["BADGER_PACKED_EXACT"] == "1" && !packed {
    log("BADGER_PACKED_EXACT requires BADGER_PACKED_Q4=1")
    throw AdapterError.request
  }
  if env["BADGER_COMPACT_THREE"] == "1" && env["BADGER_COMPACT_DELTA"] != "1" {
    log("BADGER_COMPACT_THREE requires BADGER_COMPACT_DELTA=1")
    throw AdapterError.request
  }
  if (packed || streamQ4) && (env["BADGER_FLASH_Q8_SLOTS"] != nil || (env["BADGER_EXPERTS"] ?? "grouped") != "grouped") {
    log("BADGER_PACKED_Q4 and BADGER_STREAM_Q4 require resident grouped Q4 experts")
    throw AdapterError.request
  }
  if (packed || env["BADGER_COLUMN_MOE"] == "1") &&
     (draftPath == nil || fastVerification || env["BADGER_CHAIN_EXPERTS"] == "1" ||
      env["BADGER_DENSITY"] == "1" ||
      !["BADGER_FLASH_M5", "BADGER_FLASH_M5_HEADS", "BADGER_FLASH_M5_MOE"].contains(where: { env[$0] == "1" })) {
    log("BADGER_COLUMN_MOE and BADGER_PACKED_Q4 require DFlash2 and M5 without fast, chain or density mode")
    throw AdapterError.request
  }
  if gpuPlan || tuneRows {
    guard draftPath != nil, !fastVerification, env["BADGER_REQUIRE_AUTO_ROWS"] == "1",
          !treeEnabled || bestTree, !tuneRows || gpuPlan || bestTree,
          env["BADGER_DRAFT_LOOKAHEAD"] != "1", env["BADGER_EXPERT_BUDGET"] != "1",
          env["BADGER_CALIBRATE"] != "1" else {
      log("GPU plans and row tuning require --verify-rows auto with strict DFlash2, no competing scheduler and BADGER_BEST_TREE for branching. Single-path tuning needs BADGER_GPU_PLAN.")
      throw AdapterError.request
    }
  }
  if env["BADGER_EXPERT_BUDGET"] == "1" &&
     (draftPath == nil || env["BADGER_REQUIRE_AUTO_ROWS"] != "1" || treeEnabled ||
      fastVerification || env["BADGER_DRAFT_LOOKAHEAD"] == "1" || env["BADGER_CALIBRATE"] == "1") {
    log("BADGER_EXPERT_BUDGET requires strict single-path DFlash2 with --verify-rows auto and no lookahead or calibration")
    throw AdapterError.request
  }
  if env["BADGER_DRAFT_LOOKAHEAD"] == "1" && !["1", "measured"].contains(env["BADGER_REQUIRE_AUTO_ROWS"] ?? "") {
    log("BADGER_DRAFT_LOOKAHEAD requires adaptive DFlash2")
    throw AdapterError.request
  }
  if env["BADGER_DENSITY"] == "1" &&
     (draftPath == nil || fastVerification || env["BADGER_CHAIN_EXPERTS"] == "1" ||
      !["BADGER_FLASH_M5", "BADGER_FLASH_M5_HEADS", "BADGER_FLASH_M5_MOE"].contains(where: { env[$0] == "1" })) {
    log("BADGER_DENSITY requires strict M5 verification without chained experts")
    throw AdapterError.request
  }
  if pruneTree && !treeEnabled {
    log("BADGER_PRUNE_TREE requires BADGER_DFLASH_TREE=1")
    throw AdapterError.request
  }
  if !["0", "1", "isolated"].contains(treeDiagnostic) {
    log("BADGER_TREE_CHECK must be 0, 1 or isolated")
    throw AdapterError.request
  }
  if ((treeEnabled || overlapEnabled) && draftPath == nil) || (treeEnabled && fastVerification)
      || (treeCheck && !treeEnabled && !adaptiveFork) {
    log("Overlap requires DFlash2. Tree checking requires strict DFlash2 tree verification.")
    throw AdapterError.request
  }
  if let value = ProcessInfo.processInfo.environment["BADGER_DFLASH_POWER"] {
    guard let power = Double(value), (0.5...2.0).contains(power) else {
      log("BADGER_DFLASH_POWER must be between 0.5 and 2.0")
      throw AdapterError.request
    }
    log("Flash DFlash2 confidence exponent=\(power)")
  }
  if ProcessInfo.processInfo.environment["BADGER_Q4_CONTIGUOUS"] == "1" {
    guard enabled.contains("BADGER_FLASH_PAIR") else {
      log("BADGER_Q4_CONTIGUOUS requires --paired-experts")
      throw AdapterError.request
    }
    log("Flash contiguous Q4 expert rows enabled for blocks of five or more")
  }
  let compactDelta = ProcessInfo.processInfo.environment["BADGER_COMPACT_DELTA"] == "1"
  log("Flash compact recurrent checkpoints enabled=\(compactDelta)")
  if adaptiveFork {
    let frozen = treeCheck || env["BADGER_GPU_TRACE"] != nil
    log("Flash adaptive fork enabled, cycle cost " + (frozen ? "fixed for diagnostics" : "measured"))
  }
  log("Flash DFlash2 tree=\(treeEnabled) check=\(treeDiagnostic) overlap=\(overlapEnabled)")
  log("Flash DFlash2 lookup enabled=\(draftPath != nil && copyEnabled && lookupEnabled)")
  log("Flash prompt copy enabled=\(draftPath == nil && copyEnabled)")
  log("Flash adaptive MTP enabled=\(draftPath == nil && adaptive)")
  let configuredStep = ProcessInfo.processInfo.environment["BADGER_PREFILL_STEP"] ?? "2048"
  guard let step = Int(configuredStep), (512...2048).contains(step) else {
    log("BADGER_PREFILL_STEP must be an integer from 512 to 2048")
    throw AdapterError.request
  }
  log("Flash prefill step \(step)")
  let experts = ProcessInfo.processInfo.environment["BADGER_EXPERTS"] ?? "grouped"
  guard ["original", "grouped"].contains(experts) else {
    log("BADGER_EXPERTS must be original or grouped")
    throw AdapterError.request
  }
  if !enabled.isEmpty {
    guard draftPath != nil, experts == "grouped" else {
      log("Experimental verification kernels require DFlash2 and grouped experts")
      throw AdapterError.request
    }
    log("Experimental Flash kernels " + enabled.joined(separator: ", ") + ". Output can change.")
  }
  let fast = ProcessInfo.processInfo.environment["BADGER_FLASH_FAST"] ?? "0"
  guard ["0", "1"].contains(fast), !fastVerification || experts == "grouped" else {
    log("BADGER_FLASH_FAST must be 0 or 1. Fast mode requires BADGER_EXPERTS=grouped")
    throw AdapterError.request
  }
  if fastVerification {
    log("Approximate Flash Next verification enabled, 5 of 10 experts, draft margin \(draftMargin). Output can change.")
  }
  log("Expert execution: " + experts)
  let mode = ProcessInfo.processInfo.environment["BADGER_DRAFT_HEAD"] ?? "original"
  guard ["original", "shortlist"].contains(mode) else {
    log("BADGER_DRAFT_HEAD must be original or shortlist")
    throw AdapterError.request
  }
  if draftPath == nil { log("Draft head: \(mode)") }
  let data = try Data(contentsOf: root.appendingPathComponent("config.json"))
  let base = try JSONDecoder().decode(BaseConfiguration.self, from: data)
  guard base.modelType == "qwen4_exp", let quant = base.perLayerQuantization else {
    throw AdapterError.checkpoint
  }
  let config = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: data)
  try config.validateModelConfiguration()
  Memory.cacheLimit = 512 * 1024 * 1024
  let paging = ProcessInfo.processInfo.environment["BADGER_FLASH_Q8_SLOTS"]
  let meta = try JSONSerialization.jsonObject(with: data) as? [String:Any]
  let bits = (meta?["quantization"] as? [String:Any])?["bits"] as? Int
  guard bits == (paging == nil ? 4 : 8), paging == nil || !fastVerification
  else { throw AdapterError.checkpoint }
  let model = Qwen4ExpModel(config)
  // Tell the weight loader to skip PLE tensors before loading the target.
  model.badgerBack(try FlashRows(root, preload: false).gather)
  try loadWeights(
    modelDirectory: root, model: model, perLayerQuantization: quant,
    excludedComponents: [.vision], embeddingStorage: .resident)
  model.apply { $0.dtype == .bfloat16 ? $0.asType(.float16) : $0 }
  eval(model)
  Memory.clearCache()
  let prepareStart = ProcessInfo.processInfo.systemUptime
  try model.prepare()
  if tiledInputs {
    let start = ProcessInfo.processInfo.systemUptime
    let count = model.badgerPrepareInputs()
    guard count == 48 else {
      log("Flash tiled Q8 inputs unavailable for \(48 - count) layers")
      throw AdapterError.checkpoint
    }
    log("Flash tiled Q8 inputs layers=\(count) seconds=\(ProcessInfo.processInfo.systemUptime - start)")
  }
  if packed || streamQ4 {
    let seconds = ProcessInfo.processInfo.systemUptime - prepareStart
    if streamQ4 {
      log("Flash interleaved Q4 experts prepare=\(seconds)s peak=\(Memory.peakMemory)")
    } else if fullK {
      log("Flash full-K Q4 tensor experts prepare=\(seconds)s peak=\(Memory.peakMemory)")
    } else {
      log("Flash packed Q4 columns=64 exact=\(env["BADGER_PACKED_EXACT"] == "1") prepare=\(seconds)s peak=\(Memory.peakMemory)")
    }
  }
  if model.badgerSplitActive { log("Flash split Q8 target head active") }
  if env["BADGER_TILED_HEAD"] == "1" {
    guard model.badgerTiledActive else { throw AdapterError.checkpoint }
    log("Flash tiled Q8 vocabulary head active")
  }
  eval(model)
  Memory.clearCache()
  // Zero defers all work to the final logits read. A positive stride lets
  // Metal execute a group while Swift constructs the following layers.
  let setting = ProcessInfo.processInfo.environment["BADGER_VERIFY_STRIDE"] ?? "4"
  guard let stride = Int(setting), (0...48).contains(stride) else {
    log("BADGER_VERIFY_STRIDE must be an integer from 0 to 48")
    throw AdapterError.request
  }
  model.badgerSchedule(stride)
  log("Verification submission stride \(stride)")
  model.train(false)
  log("Flash Next loaded target \(Memory.activeMemory)")
  let dflash: DFlash2?
  let head: Qwen4ExpMTPDraftModel?
  if let path = draftPath {
    guard paging == nil, !fastVerification else { throw AdapterError.checkpoint }
    model.enableDFlash2()
    dflash = try DFlash2(path)
    head = nil
    let verification = tailExperts == 10 ? "full verification" : "approximate verification"
    log("Flash Next with DFlash2, seven proposals, \(verification), active \(Memory.activeMemory)")
  } else {
    dflash = nil
    let mtp = Qwen4ExpMTPDraftModel(config)
    try loadWeights(modelDirectory: root, model: mtp, perLayerQuantization: quant)
    mtp.apply { $0.dtype == .bfloat16 ? $0.asType(.float16) : $0 }
    eval(mtp)
    mtp.train(false)
    try mtp.validateCompatibility(with: model)
    log("Flash Next with MTP \(Memory.activeMemory), peak \(Memory.peakMemory)")
    head = mtp
  }
  let rows = try FlashRows(root)
  log("Flash PLE RAM shards \(rows.preloadCount)/128, bytes \(rows.preloadCount * 250_001_200)")
  model.badgerBack(rows.gather)
  var pager: FlashPager?
  if let paging {
    guard let slots = Int(paging) else { throw AdapterError.checkpoint }
    let cache = try FlashPager(root, slots)
    model.installPaging { cache.banks[$0].project($1,$2) }
    pager = cache
    log("Flash Q8 ready: \(slots)/512 experts per layer, \(slots * 48 * 5222400) bytes")
  }
  let prefix = FlashPrefix(step: step, root: root, dflash: dflash)
  log("Flash prefix cache enabled=\(prefix.enabled)")
  // Preserve the original handshake for direct worker clients.
  if ProcessInfo.processInfo.environment["BADGER_FLASH_REPORT_LIMITS"] == "1" {
    let extra = paging.map { " q8=\($0)" } ?? (rows.preloadCount > 0 ? " ple=\(rows.preloadCount)" : "")
    let mode = ProcessInfo.processInfo.environment["BADGER_REQUIRE_AUTO_ROWS"]
    let suffix = mode == "measured" ? " measured" : (mode == "1" ? " auto" : "")
    let flags = enabled.isEmpty ? "" : " kernels=" + enabled.joined(separator: ",")
    let work = (trimDraft ? " trim" : "") + (tailExperts < 10 ? " tail=\(tailExperts)" : "")
    let options = (tiledInputs ? " tiled-inputs" : "") + (confidenceRerank ? " rerank" : "")
      + (blendLookup ? " blend" : "") + (adaptiveFork ? " adaptive-fork" : "")
      + (compactFork ? " compact-fork" : "")
    emit("ready \(contextLimit) \(outputLimit)\(extra)" + (dflash == nil ? "" : " dflash2" + suffix) + work + options + flags)
  } else {
    emit("ready")
  }
  while let line = readLine() {
    if line == "cancel" { continue }
    let req = try JSONDecoder().decode(Command.self, from: Data(line.utf8))
    guard !req.prompt.isEmpty, req.count > 0, req.count <= outputLimit,
      (!trimDraft && tailExperts == 10 && !confidenceRerank) || req.adaptiveRows == true,
      req.prompt.count <= contextLimit - req.count, (dflash == nil ? (0...6).contains(req.depth) : (2...7).contains(req.depth)),
      req.prompt.allSatisfy({ $0 >= 0 && $0 < model.vocabularySize })
    else { throw AdapterError.request }
    if let reference = req.replay {
      guard env["BADGER_REPLAY"] == "1", !prefix.enabled, dflash != nil,
            req.adaptiveRows == true, req.stops.isEmpty, reference.count == req.count,
            !gpuPlan, !lookupEnabled, !overlapEnabled, !treeCheck,
            reference.allSatisfy({ $0 >= 0 && $0 < model.vocabularySize })
      else { throw AdapterError.request }
    }
    let params = GenerateParameters(maxTokens: req.count, temperature: 0)
    if req.depth <= 1 { prefix.reset() }
    if req.depth > 1 {
      try speculate(model, head, req, prefix, rows)
      if !prefix.enabled { prefix.reset() }
    } else if req.depth == 0 {
      var it = try TokenIterator(prompt: MLXArray(req.prompt), model: model, parameters: params)
      stream(&it, req)
    } else {
      guard let head else { throw AdapterError.request }
      var it = try MTPSpeculativeTokenIterator(
        input: LMInput(tokens: MLXArray(req.prompt)),
        mainModel: model, drafter: head, parameters: params, blockSize: 2)
      stream(&it, req)
      log(
        "MTP accepted \(it.acceptedCount)/\(it.proposedCount) fallback=\(it.passthroughReason ?? "none")"
      )
    }
    if let pager {
      let misses = pager.banks.reduce(0) { $0 + $1.misses }
      let hits = pager.banks.reduce(0) { $0 + $1.hits }
      log("Q8 expert cache cumulative hits \(hits), loads \(misses)")
    }
    emit("done")
    if req.depth > 1 { prefix.persist(req.prompt) }
  }
}
private func main() async throws {
  if CommandLine.arguments.count == 2 && CommandLine.arguments[1] == "--limits" {
    emit("context=\(contextLimit) chunk=\(outputLimit)")
    return
  }
  guard let gpu = MTLCreateSystemDefaultDevice(), CommandLine.arguments.count == 2 else {
    throw AdapterError.device
  }
  let env = ProcessInfo.processInfo.environment
  let tensorModes = ["BADGER_FLASH_M5", "BADGER_FLASH_M5_DRAFT", "BADGER_FLASH_M5_HEADS"]
    .filter { env[$0] == "1" }
  if env["BADGER_TILED_HEAD"] == "1"
      && !tensorModes.contains("BADGER_FLASH_M5_HEADS") && !tensorModes.contains("BADGER_FLASH_M5") {
    log("BADGER_TILED_HEAD requires M5 heads or full mode")
    throw AdapterError.request
  }
  if env["BADGER_TILED_HEAD"] == "1" && env["BADGER_SPLIT_HEAD"] == "1" {
    log("BADGER_TILED_HEAD and BADGER_SPLIT_HEAD are mutually exclusive")
    throw AdapterError.request
  }
  if env["BADGER_FLASH_SHORT"] == "1" && tensorModes.isEmpty {
    log("Draft shortlist requires an M5 matmul mode")
    throw AdapterError.request
  }
  if !tensorModes.isEmpty || env["BADGER_FLASH_M5_MOE"] == "1" {
    guard #available(macOS 26.0, *), gpu.supportsFamily(.apple10) else {
      log("M5 tensor matmul requires macOS 26 and an Apple family 10 GPU")
      throw AdapterError.device
    }
    if tensorModes.count > 1 || (env["BADGER_FLASH_M5"] == "1" && env["BADGER_FLASH_INT8"] == "1") {
      throw AdapterError.request
    }
    log("Metal 4 tensor matmul on " + gpu.name)
  }
  let target = env["BADGER_FLASH_Q8_SLOTS"] == nil
    ? (Int(env["BADGER_FLASH_Q4_TARGET_BYTES"] ?? "") ?? 90_000_000_000)
    : 96_000_000_000
  let ticket = WiredMemoryTicket(
    size: min(target, Int(gpu.recommendedMaxWorkingSetSize)), policy: WiredMaxPolicy())
  _ = await ticket.start()
  do { try serve(URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)) } catch {
    _ = await ticket.end()
    throw error
  }
  _ = await ticket.end()
}
do { try await main() } catch {
  log("Flash Next: \(error)")
  exit(1)
}
