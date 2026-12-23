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
  }
  var snapshots: [Snapshot] = []
  func remember(_ ids: [Int32], _ cache: [KVCache], _ first: Int32) {
    // Limit retained state even on 262K-token profiles. 24 KiB per token
    // across the attention layers, plus recurrent state per checkpoint.
    guard ids.count <= 65536 else { return }
    snapshots.removeAll { $0.ids == ids }
    snapshots.append(Snapshot(ids: ids, state: cache.map { $0.copy() }, nextID: first))
    while snapshots.count > 6 || snapshots.reduce(0, { $0 + $1.ids.count }) > 114688 {
      snapshots.removeFirst()
    }
  }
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
    var nextID = hit?.nextID
    if offset > 0 { send("prefill \(offset)") }
    // A new conversation may differ just before the last question. Learn
    // the exact shared boundary once, then restore it on subsequent turns.
    // Recompute the suffix causally. Never trim recurrent state in place.
    var boundary = offset
    if offset >= 4096 && offset < 65536 && req.prompt.count - offset >= 512 {
      for snapshot in snapshots where snapshot.ids.count > boundary {
        let limit = min(65536, snapshot.ids.count, req.prompt.count)
        guard limit > boundary, req.prompt.starts(with: snapshot.ids.prefix(boundary)) else { continue }
        while boundary < limit && req.prompt[boundary] == snapshot.ids[boundary] {
          boundary += 1
        }
      }
      if boundary - offset < 512 { boundary = offset }
    }
    // Prime one near-tail checkpoint on long cold prompts so a changed
    // question need not replay an entire prefill batch.
    if offset == 0 && req.prompt.count >= 8192 && req.prompt.count <= 49152 {
      let tail = (req.prompt.count - 128) / 256 * 256
      if tail % req.batch >= 512 { boundary = tail }
    }
    var aborted = false
    var start = offset
    while start < req.prompt.count {
      if cancelled() { aborted = true; break }
      let end = min(start + req.batch, start < boundary ? boundary : req.prompt.count)
      let input = MLXArray(Array(req.prompt[start..<end])).reshaped(1, -1)
      let logits = model(input, cache: cache)
      nextID = argMax(logits[0, -1], axis: -1).asType(.int32).item(Int32.self)
      send("prefill \(end)")
      start = end
      if end < req.prompt.count && (end == boundary || end == 4096 || end == 12288 || req.prompt.count - end <= req.batch),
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
        if block.count > 1 {
          let id = token.item(Int32.self)
          if req.stops.contains(id) { break }
          if id == block[0] {
            let n = block.count
            let beforeVerify = ProcessInfo.processInfo.systemUptime
            // Verify all proposals causally, including one bonus prediction.
            // Never trim recurrent state after a rejection. Replay only the
            // accepted inputs from the untouched pre-verification checkpoint.
            let trial = cache.map { $0.copy() }
            let logits = model(MLXArray(block).reshaped(1, -1), cache: trial)
            let predictions = argMax(logits[0], axis: -1).asType(.int32).asArray(Int32.self)
            verification += ProcessInfo.processInfo.systemUptime - beforeVerify
            var used = 1
            while used < n && predictions[used - 1] == block[used] { used += 1 }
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
            if used == n {
              cache = trial
              token = MLXArray(predictions[n - 1])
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
        let stats = "Speculative: \(accepted)/\(proposed) accepted in \(attempts) blocks, verify \(Int(verification*1000)) ms, replay \(Int(replayTime*1000)) ms, total \(Int(dt*1000)) ms, \(output.count) tokens\n"
        FileHandle.standardError.write(Data(stats.utf8))
      }
    }
    send("done")
  }
}
