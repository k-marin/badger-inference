import Darwin
import Foundation
import MLX
import MLXLLM
import MLXLMCommon

private struct Request: Decodable {
  let prompt: [Int32]
  let count: Int
  let stops: [Int32]
  let batch: Int
  let lookup: Int?
  let pattern: Int?
  let learned: Int?
  let fusedTrial: Bool?
  let threshold: Float?
  let zero: Int32?
}

private func send(_ line: String) {
  FileHandle.standardOutput.write(Data((line + "\n").utf8))
}

// Commands are serialized. A cancellation racing with completion is harmless.
private func cancelled() -> Bool {
  var fd = pollfd(fd: STDIN_FILENO, events: Int16(POLLIN), revents: 0)
  if poll(&fd, 1, 0) > 0 { _ = readLine(); return true }
  return false
}

func serveTokens(_ model: Qwen3NextModel, decoder: Decoder) throws {
  // Keep prompt checkpoints across tool turns. No generated answer is cached.
  // Both attention and recurrent layers must match the same token prefix.
  struct Snapshot {
    let ids: [Int32]
    let state: [KVCache]
    let nextID: Int32
    let tail: MLXArray?
  }
  var snapshots: [Snapshot] = []
  var tail: MLXArray?
  func remember(_ ids: [Int32], _ cache: [KVCache], _ first: Int32) {
    // Limit retained state even on 262K-token profiles. 24 KiB per token
    // across the attention layers, plus recurrent state per checkpoint.
    guard ids.count <= 65536 else { return }
    snapshots.removeAll { $0.ids == ids }
    snapshots.append(Snapshot(ids: ids, state: cache.map { $0.copy() }, nextID: first, tail: tail))
    while snapshots.count > 6 || snapshots.reduce(0, { $0 + $1.ids.count }) > 114688 {
      snapshots.removeFirst()
    }
  }
  let file = ProcessInfo.processInfo.environment["FLASH_FILE"]!
  let flash = try Flash(file,decoder)
  send("ready")
  while let line = readLine() {
    if line == "cancel" { continue }
    let req = try JSONDecoder().decode(Request.self, from: Data(line.utf8))
    guard (0...256).contains(req.pattern ?? 0),
          (req.pattern ?? 0) == 0 || (req.zero != nil && req.zero! >= 0 && Int(req.zero!) + 9 < model.vocabularySize),
          (0...256).contains(req.lookup ?? 0), (1...2048).contains(req.batch), !req.prompt.isEmpty,
          req.count > 0, req.prompt.count + req.count <= 262144,
          req.prompt.allSatisfy({ $0 >= 0 && Int($0) < model.vocabularySize })
    else { throw Failure.invalidJob }
    let widthFlash = req.learned ?? 16
    let trace = BadgerTrace()
    if widthFlash > 0 && (req.fusedTrial ?? true) {
      let modules = Dictionary(uniqueKeysWithValues: model.namedModules())
      let weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
      for i in 0..<48 {
        let expert = try ExpertLayer(i,modules,weights)
        trace.fused.append { r in expert(r) }
      }
    }
    model.model.badgerTrace = widthFlash > 0 ? trace : nil
    tail = nil
    flash.cache = (0..<8).map { _ in KVCacheSimple() }
    let started = ProcessInfo.processInfo.systemUptime
    let hit = snapshots.filter { req.prompt.starts(with: $0.ids) }
      .max { $0.ids.count < $1.ids.count }
    // Repeated tool follow-ups must not evict a reused workspace prefix.
    if let hit, let i = snapshots.firstIndex(where: { $0.ids == hit.ids }) {
      snapshots.remove(at: i)
      snapshots.append(hit)
    }
    let offset = hit?.ids.count ?? 0
    var cache = hit?.state.map { $0.copy() } ?? model.makeCache()
    tail = hit?.tail
    var nextID = hit?.nextID
    if offset > 0 { send("prefill \(offset)") }
    var aborted = false
    for start in stride(from: offset, to: req.prompt.count, by: req.batch) {
      if cancelled() { aborted = true; break }
      let end = min(start + req.batch, req.prompt.count)
      trace.clear()
      let input = MLXArray(Array(req.prompt[start..<end])).reshaped(1, -1)
      let logits = model(input, cache: cache)
      nextID = argMax(logits[0, -1], axis: -1).asType(.int32).item(Int32.self)
      if widthFlash > 0 && (end == 4096 || end == 12288 || req.prompt.count - end <= req.batch) {
        let raw = concatenated(trace.features,axis:-1)
        let all = tail.map { concatenated([$0,raw],axis:1) } ?? raw
        tail = contiguous(all[0...,max(0,all.dim(1)-512)...])
        eval(tail!)
      }
      send("prefill \(end)")
      if end < req.prompt.count && (end == 4096 || end == 12288 || req.prompt.count - end <= req.batch),
         let first = nextID {
        remember(Array(req.prompt.prefix(end)), cache, first)
      }
    }
    if !aborted, let first = nextID {
      let elapsed = ProcessInfo.processInfo.systemUptime - started
      let timing = "Swift prefill: reused \(offset)/\(req.prompt.count) tokens, \(Int(elapsed*1000)) ms\n"
      FileHandle.standardError.write(Data(timing.utf8))
      remember(req.prompt, cache, first)
      var token = MLXArray(first)
      let width = req.lookup ?? 0
      // Index only the current request. Never import prior completions or tools.
      let match = 10
      var index = [[Int32]: Int]()
      if width > 0 && req.prompt.count > match {
        for i in match..<req.prompt.count {
          index[Array(req.prompt[(i-match)..<i])] = i
        }
      }
      let patternWidth = req.pattern ?? 0
      var pattern = PatternDraft(zero: req.zero ?? 0)
      var resumeAt = 0
      var verification = 0.0, replayTime = 0.0
      let decodeStart = ProcessInfo.processInfo.systemUptime
      var output = [Int32]()
      var attempts = 0, accepted = 0, proposed = 0
      var draftTime = 0.0
      var visits = [Int](repeating:0,count:17), matches = visits
      var totals = [Double](repeating:0,count:17)
      let profile = ProcessInfo.processInfo.environment["BADGER_PROFILE"] == "1"
      var features: MLXArray? = widthFlash > 0 ? tail : nil
      trace.record = true
      generation: while output.count < req.count {
        if cancelled() { eval(token); break }
        let remaining = req.count - output.count
        var block = [Int32]()
        if patternWidth > 0 && output.count >= resumeAt {
          block = pattern.propose(limit: min(patternWidth,remaining - 1))
        }
        if block.isEmpty && remaining >= 10 && !index.isEmpty && output.count >= match,
           let start = index[Array(output.suffix(match))],
           req.prompt.count - start >= 10 {
          let n = min(width, remaining - 1, req.prompt.count - start)
          block = Array(req.prompt[start..<(start+n)])
        }
        if block.isEmpty, let features, remaining > 2, widthFlash >= 2 {
          let current = token.item(Int32.self)
          if req.stops.contains(current) { break }
          let startDraft = now()
          block = flash.predict(current,min(widthFlash,remaining-1),features,req.learned == nil ? 0.70 : req.threshold)
          draftTime += now() - startDraft
          trace.clear()
        }
        if block.count > 1 {
          let id = token.item(Int32.self)
          if req.stops.contains(id) { break }
          if id == block[0] {
            let n = block.count
            let beforeVerify = ProcessInfo.processInfo.systemUptime
            // Verify all proposals causally, including one bonus prediction.
            // Never trim recurrent state after a rejection. Replay only the
            // accepted inputs from the untouched pre-verification checkpoint.
            let repairEnabled = widthFlash > 0 && ProcessInfo.processInfo.environment["FLASH_REPLAY"] == nil
            let trial = cache.map { entry in
              repairEnabled && entry.isTrimmable && !(entry is MambaCache) ? entry : entry.copy()
            }
            let logits = model(MLXArray(block).reshaped(1, -1), cache: trial)
            let predictions = argMax(logits[0], axis: -1).asType(.int32).asArray(Int32.self)
            let duration = ProcessInfo.processInfo.systemUptime - beforeVerify
            verification += duration
            var used = 1
            while used < n && predictions[used - 1] == block[used] { used += 1 }
            if profile && n <= 16 {
              visits[n] += 1
              matches[n] += used
              totals[n] += duration
            }
            attempts += 1
            proposed += n - 1
            accepted += used - 1
            for value in block.prefix(used) {
              if req.stops.contains(value) { break generation }
              output.append(value)
              if patternWidth > 0 { pattern.append(value) }
              send(String(value))
            }
            if req.stops.contains(predictions[used-1]) { break generation }
            if used < n/3 { resumeAt = output.count + 8 }
            if widthFlash > 0 {
              features = concatenated(trace.features,axis:-1)[0...,0..<used]
            }
            if used == n {
              cache = trial
              token = MLXArray(predictions[n - 1])
            } else if repairEnabled {
              let repairStart = now()
              cache = trace.restore(used,n,cache,trial)
              token = MLXArray(predictions[used-1])
              // Schedule only repaired recurrent tensors. The next target
              // pass depends on them, the independent drafter does not.
              asyncEval(cache.compactMap { $0 as? MambaCache }.flatMap { $0.state })
              replayTime += now()-repairStart
            } else {
              let replayStart = ProcessInfo.processInfo.systemUptime
              let replay = MLXArray(Array(block.prefix(used))).reshaped(1, -1)
              let scores = model(replay, cache: cache)
              token = argMax(scores[0, -1], axis: -1).asType(.int32)
              eval(token)
              replayTime += ProcessInfo.processInfo.systemUptime - replayStart
            }
            continue
          }
        }
        let current = token
        if remaining > 1 {
          token = argMax(decoder.next(current, cache)[0, -1], axis: -1).asType(.int32)
          asyncEval(token)
        }
        let id = current.item(Int32.self)
        if req.stops.contains(id) { eval(token); break }
        output.append(id)
        if patternWidth > 0 { pattern.append(id) }
        send(String(id))
      }
      if attempts > 0 || patternWidth > 0 {
        let dt = ProcessInfo.processInfo.systemUptime - decodeStart
        if profile {
          for j in 2...16 where visits[j] > 0 {
            let msg = "Verify width \(j) count \(visits[j]) emitted \(matches[j]) micros \(Int(totals[j]*1e6))\n"
            FileHandle.standardError.write(Data(msg.utf8))
          }
        }
        let stats = "Draft \(Int(draftTime*1000)) ms. Speculative: \(accepted)/\(proposed) accepted in \(attempts) blocks, verify \(Int(verification*1000)) ms, replay \(Int(replayTime*1000)) ms, total \(Int(dt*1000)) ms, \(output.count) tokens\n"
        FileHandle.standardError.write(Data(stats.utf8))
      }
    }
    send("done")
  }
}
