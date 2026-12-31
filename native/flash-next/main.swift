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

  func start(_ prompt: [Int32], model: Qwen4ExpModel, head: Qwen4ExpMTPDraftModel?) throws -> Point? {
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
  private static let minimum = 16
  private var cooldown = 0
  private(set) var attempts = 0
  private(set) var proposed = 0
  private(set) var accepted = 0

  init(_ prompt: [Int32]) {
    ids.reserveCapacity(prompt.count)
    links.reserveCapacity(prompt.count)
    record(prompt[...])
  }

  mutating func record(_ verified: ArraySlice<Int32>, copied: Int = 0) {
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

  mutating func propose(limit: Int) -> [Int32]? {
    guard cooldown == 0 else { cooldown -= 1; return nil }
    let n = ids.count
    guard n >= Self.minimum, limit >= 2, ids.suffix(4).allSatisfy({ $0 < 248044 }) else { return nil }
    let best = resume ?? matchEnd()
    resume = nil
    let width = min(FlashCopy.width, limit)
    guard best > 0, best + width <= n else { return nil }
    let path = ids[best..<(best + width)]
    guard path.allSatisfy({ $0 < 248044 }) else { return nil }
    resume = best + width + 1
    return Array(path)
  }

  private func matchEnd() -> Int {
    let n = ids.count
    var end = links[n - 1]
    var best = 0
    var longest = Self.minimum - 1
    // Bound both chain traversal and comparisons on repetitive code.
    for _ in 0..<12 {
      guard end >= Self.minimum else { break }
      var length = 4
      while length < min(end, 64), ids[end-length-1] < 248044,
            ids[end-length-1] == ids[n-length-1] { length += 1 }
      if length > longest && ids[end] < 248044 {
        longest = length
        best = end
      }
      end = links[end - 1]
    }
    return best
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

  func selected(_ winners: [Int32], block: [Int32]) -> Bool {
    winners.prefix(common-1).elementsEqual(block[1..<common]) && winners[common-1] == suffix[0]
  }
}

private let treeEnabled = ProcessInfo.processInfo.environment["BADGER_DFLASH_TREE"] == "1"
private let treeBudget = ProcessInfo.processInfo.environment["BADGER_DFLASH_TREE_ROWS"].flatMap(Int.init)
private let treeDiagnostic = ProcessInfo.processInfo.environment["BADGER_TREE_CHECK"] ?? "0"
private let treeCheck = treeDiagnostic != "0"
private let overlapEnabled = ProcessInfo.processInfo.environment["BADGER_DFLASH_OVERLAP"] == "1"
private let copyEnabled = !fastVerification
  && ProcessInfo.processInfo.environment["BADGER_FLASH_Q8_SLOTS"] == nil
  && ProcessInfo.processInfo.environment["BADGER_FLASH_COPY"] != "0"

// At round start, current is the target's next token. The draft cache
// ends immediately before the shifted tokens in pending.
private func speculate(
  _ model: Qwen4ExpModel, _ head: Qwen4ExpMTPDraftModel?,
  _ req: Command, _ prefix: FlashPrefix, _ rows: FlashRows
) throws {
  let startTime = ProcessInfo.processInfo.systemUptime
  let point = try prefix.start(req.prompt, model: model, head: head)
  var target = prefix.target
  let dflash = prefix.dflash
  let confidence = dflash != nil && req.adaptiveRows == true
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
      boundary: boundary, onChunk: { end, streams in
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
  if req.stops.contains(Int(current)) { return }
  emit("prefill \(req.prompt.count)")
  emit(String(current))
  var count = 1
  var accepted = 0
  var relaxed = 0
  var proposed = 0
  var rounds = 0
  var pending = MLXArray(Array(req.prompt.dropFirst(max(n, 1))) + [current]).reshaped(1, -1)
  var lastSaved = req.prompt.count
  var fd = pollfd(fd: STDIN_FILENO, events: Int16(POLLIN), revents: 0)
  let profile = ProcessInfo.processInfo.environment["BADGER_PROFILE"] == "1"
  let measured = confidence && ProcessInfo.processInfo.environment["BADGER_REQUIRE_AUTO_ROWS"] == "measured"
  guard !treeEnabled || confidence else {
    log("BADGER_DFLASH_TREE requires --verify-rows auto or measured")
    throw AdapterError.request
  }
  let tree = treeEnabled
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
  var history = dflash != nil && copyEnabled && lookupEnabled ? FlashHistory(req.prompt) : nil
  history?.record([current])
  var nextLookup = history?.propose(limit: min(plan.current, req.count - count))
  // Copied rounds still produce target features needed by future drafts.
  // Project these in batches before the next draft or prefix snapshot.
  var deferred = [MLXArray]()
  func flushFeatures() {
    if !deferred.isEmpty {
      dflash?.append(deferred.count == 1 ? deferred[0] : concatenated(deferred, axis: 1))
      deferred.removeAll(keepingCapacity: true)
    }
  }
  var widths = [Int](repeating: 0, count: max(req.depth, FlashCopy.width) + 1)
  var acceptedBins = [Int](repeating: 0, count: max(req.depth, FlashCopy.width) + 1)
  let started = ProcessInfo.processInfo.systemUptime
  var draftTime = 0.0
  var verifyTime = 0.0
  defer {
    let elapsed = ProcessInfo.processInfo.systemUptime - started
    if profile && rounds > 0 {
      if let history {
        log("Flash lookup attempts=\(history.attempts) accepted=\(history.accepted)/\(history.proposed)")
      }
      if let copy {
        log("Flash copy attempts=\(copy.attempts) accepted=\(copy.accepted)/\(copy.proposed)")
      }
      log("Flash forks=\(forks) selected=\(selected) rescued=\(rescued) prelaunches=\(launches) maxTreeRows=\(maxRows)")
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
    let lookup = nextLookup
    let copied = lookup ?? copy?.propose(remaining: req.count - count, mtp: plan.current)
    var depth = copied?.count ?? min(plan.current, req.count - count)
    let proposals: MLXArray?
    if lookup != nil {
      proposals = nil
    } else if let dflash {
      flushFeatures()
      let path = ready ?? dflash.propose(model, anchor: current, confidence: confidence, tree: tree)
      ready = nil
      if overlapEnabled && !confidence { asyncEval(path) }
      proposals = confidence ? path : path[0...depth]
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
    var block: [Int32]
    let lazyTarget = overlapEnabled && dflash != nil && !confidence && copied == nil
    if let copied {
      block = [current] + copied
    } else if lazyTarget {
      block = [] // Submit the target graph before reading draft IDs on the host.
    } else if let proposals {
      let values = proposals.asArray(Int32.self)
      if confidence {
        scores = values[8..<15]
        // Keep the calibrated primary depth. The row budget only caps
        // verification work and never forces a longer primary path.
        depth = DFlash2.depth(scores, limit: depth, schedule: schedule)
        if let treeBudget, tree { depth = min(depth, treeBudget - 2) }
        block = Array(values.prefix(depth + 1))
        if tree { branches = FlashFork.plan(values, depth: depth, stops: req.stops, budget: treeBudget) }
      } else {
        block = values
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
        caches.append(target.map { $0.copy() })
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
            let copies = ends.map { _ in reference.map { $0.copy() } }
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
      if let i = branches.firstIndex(where: { $0.selected(all, block: block) }) {
        let fork = branches[i]
        commitPath(i + 1)
        sibling = (fork.common, ends[i])
        selected += 1
        target = caches[i+1]
        prefix.adopt(target)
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
    verifyTime += ProcessInfo.processInfo.systemUptime - verify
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
    if let sibling { rescued += kept - sibling.common }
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
    if profile { widths[depth] += 1 }
    rounds += 1
    if profile { acceptedBins[kept - 1] += 1 }
    accepted += kept - 1
    proposed += depth + branches.reduce(0) { $0 + $1.suffix.count }
    history?.record(predicted.prefix(kept), copied: lookup?.count ?? 0)
    nextLookup = history?.propose(limit: min(plan.current, req.count - count - kept))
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
      let path = dflash.propose(model, anchor: predicted[kept-1], confidence: confidence, tree: tree)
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
    for id in predicted.prefix(kept) {
      if count >= req.count || req.stops.contains(Int(id)) { return }
      emit(String(id))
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
    pending = MLXArray(Array(predicted.prefix(kept))).reshaped(1, -1)
  }
}

private let lookupEnabled = ProcessInfo.processInfo.environment["BADGER_DFLASH_LOOKUP"] == "1"
private let fastVerification = ProcessInfo.processInfo.environment["BADGER_FLASH_FAST"] == "1"
private let draftMargin: Float = 1.5

private func serve(_ root: URL) throws {
  let kernels = ["BADGER_FLASH_PAIR", "BADGER_FLASH_WIDE", "BADGER_FLASH_INT8",
                 "BADGER_FLASH_M5", "BADGER_FLASH_M5_DRAFT", "BADGER_FLASH_M5_HEADS", "BADGER_FLASH_M5_MOE",
                 "BADGER_FLASH_SHORT", "BADGER_FLASH_DRAFT_Q8"]
  let enabled = kernels.filter { ProcessInfo.processInfo.environment[$0] == "1" }
  for key in kernels + ["BADGER_ADAPTIVE_MTP", "BADGER_OVERLAP_ROWS", "BADGER_FLASH_COPY",
                        "BADGER_COMPACT_DELTA", "BADGER_Q4_CONTIGUOUS", "BADGER_DFLASH_LOOKUP",
                        "BADGER_DFLASH_TREE", "BADGER_DFLASH_OVERLAP"] {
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
  if !["0", "1", "isolated"].contains(treeDiagnostic) {
    log("BADGER_TREE_CHECK must be 0, 1 or isolated")
    throw AdapterError.request
  }
  if ((treeEnabled || overlapEnabled) && draftPath == nil) || (treeEnabled && fastVerification)
      || (treeCheck && !treeEnabled) {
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
  try model.prepare()
  if model.badgerSplitActive { log("Flash split Q8 target head active") }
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
    log("Flash Next with DFlash2, seven proposals, full verification, active \(Memory.activeMemory)")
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
    emit("ready \(contextLimit) \(outputLimit)\(extra)" + (dflash == nil ? "" : " dflash2" + suffix) + flags)
  } else {
    emit("ready")
  }
  while let line = readLine() {
    if line == "cancel" { continue }
    let req = try JSONDecoder().decode(Command.self, from: Data(line.utf8))
    guard !req.prompt.isEmpty, req.count > 0, req.count <= outputLimit,
      req.prompt.count <= contextLimit - req.count, (dflash == nil ? (0...6).contains(req.depth) : (2...7).contains(req.depth)),
      req.prompt.allSatisfy({ $0 >= 0 && $0 < model.vocabularySize })
    else { throw AdapterError.request }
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
