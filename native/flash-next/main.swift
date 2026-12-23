import Darwin
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Metal

private struct Command: Decodable {
  let prompt: [Int32]
  let count: Int
  let stops: [Int]
  let depth: Int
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
// At round start, current is the target's next token. The draft cache
// ends immediately before the shifted tokens in pending.
private func speculate(
  _ model: Qwen4ExpModel, _ head: Qwen4ExpMTPDraftModel,
  _ req: Command, _ ids: MLXArray
) throws {
  let target = try model.newCache(parameters: nil)
  let draft = head.badgerCache()
  let (first, features) = try model.badgerForward(ids.reshaped(1, -1), target, prefill: true)
  var current = first.item(Int32.self)
  if req.stops.contains(Int(current)) { return }
  emit("prefill \(req.prompt.count)")
  emit(String(current))
  var count = 1
  var accepted = 0
  var proposed = 0
  var rounds = 0
  var pending = MLXArray(Array(req.prompt.dropFirst()) + [current]).reshaped(1, -1)
  var hidden = features
  var fd = pollfd(fd: STDIN_FILENO, events: Int16(POLLIN), revents: 0)
  var draftTime = 0.0
  var verifyTime = 0.0
  defer {
    log("rounds=\(rounds) accepted=\(accepted)/\(proposed) draft=\(draftTime) verify=\(verifyTime)")
  }
  while count < req.count {
    if poll(&fd, 1, 0) > 0 {
      _ = readLine()
      break
    }
    let begin = ProcessInfo.processInfo.systemUptime
    let depth = min(req.depth, req.count - count)
    var guesses = [MLXArray(current).reshaped(1, 1)]
    // Teacher-force the accepted prefix on the MTP head, then chain
    // its own hidden streams only for the speculative suffix.
    var prediction: (MLXArray, MLXArray)?
    for start in stride(from: 0, to: pending.dim(1), by: 512) {
      let range = start..<min(start + 512, pending.dim(1))
      prediction = head.badgerPredict(model, pending[0..., range], hidden[0..., range], draft)
      if range.upperBound < pending.dim(1) { eval(draft) }
    }
    var (token, h) = prediction!
    for i in 0..<depth {
      guesses.append(token.reshaped(1, 1))
      if i + 1 < depth { (token, h) = head.badgerPredict(model, token.reshaped(1, 1), h, draft) }
    }
    let block = concatenated(guesses, axis: 1).asArray(Int32.self)
    if depth > 1 {
      for layer in draft where layer.trim(depth - 1) != depth - 1 { throw AdapterError.request }
    }
    let verify = ProcessInfo.processInfo.systemUptime
    let (logits, streams) = try model.badgerForward(
      MLXArray(block).reshaped(1, -1), target, prefill: false)
    let predicted = logits.asArray(Int32.self)
    draftTime += verify - begin
    verifyTime += ProcessInfo.processInfo.systemUptime - verify
    var kept = 1
    while kept < block.count && predicted[kept - 1] == block[kept] { kept += 1 }
    rounds += 1
    accepted += kept - 1
    proposed += depth
    for layer in target {
      if let rec = layer as? MambaCache {
        guard rec.badgerCommit(kept, width: block.count) else { throw AdapterError.checkpoint }
      } else if kept < block.count && layer.trim(block.count - kept) != block.count - kept {
        throw AdapterError.request
      }
    }
    for id in predicted.prefix(kept) {
      if count >= req.count || req.stops.contains(Int(id)) { return }
      emit(String(id))
      count += 1
    }
    current = predicted[kept - 1]
    hidden = streams[0..., 0..<kept]
    pending = MLXArray(Array(predicted.prefix(kept))).reshaped(1, -1)
  }
}

private func serve(_ root: URL) throws {
  let data = try Data(contentsOf: root.appendingPathComponent("config.json"))
  let base = try JSONDecoder().decode(BaseConfiguration.self, from: data)
  guard base.modelType == "qwen4_exp", let quant = base.perLayerQuantization else {
    throw AdapterError.checkpoint
  }
  let config = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: data)
  try config.validateModelConfiguration()
  Memory.cacheLimit = 512 * 1024 * 1024
  let model = Qwen4ExpModel(config)
  let rows = try FlashRows(root)
  model.badgerBack(rows.gather)
  try loadWeights(
    modelDirectory: root, model: model, perLayerQuantization: quant,
    excludedComponents: [.vision], embeddingStorage: .resident)
  model.apply { $0.dtype == .bfloat16 ? $0.asType(.float16) : $0 }
  eval(model)
  Memory.clearCache()
  try model.prepare()
  eval(model)
  Memory.clearCache()
  model.train(false)
  log("Flash Next loaded target \(Memory.activeMemory)")
  let head = Qwen4ExpMTPDraftModel(config)
  try loadWeights(modelDirectory: root, model: head, perLayerQuantization: quant)
  head.apply { $0.dtype == .bfloat16 ? $0.asType(.float16) : $0 }
  eval(head)
  head.train(false)
  try head.validateCompatibility(with: model)
  log("Flash Next with MTP \(Memory.activeMemory), peak \(Memory.peakMemory)")
  emit("ready")
  while let line = readLine() {
    if line == "cancel" { continue }
    let req = try JSONDecoder().decode(Command.self, from: Data(line.utf8))
    guard !req.prompt.isEmpty, req.count > 0, req.count <= 8192,
      req.prompt.count + req.count <= 32768, (0...6).contains(req.depth),
      req.prompt.allSatisfy({ $0 >= 0 && $0 < model.vocabularySize })
    else { throw AdapterError.request }
    let params = GenerateParameters(maxTokens: req.count, temperature: 0)
    let prompt = MLXArray(req.prompt)
    if req.depth > 1 {
      try speculate(model, head, req, prompt)
    } else if req.depth == 0 {
      var it = try TokenIterator(prompt: prompt, model: model, parameters: params)
      stream(&it, req)
    } else {
      var it = try MTPSpeculativeTokenIterator(
        input: LMInput(tokens: prompt),
        mainModel: model, drafter: head, parameters: params, blockSize: 2)
      stream(&it, req)
      log(
        "MTP accepted \(it.acceptedCount)/\(it.proposedCount) fallback=\(it.passthroughReason ?? "none")"
      )
    }
    emit("done")
  }
}
private func main() async throws {
  guard let gpu = MTLCreateSystemDefaultDevice(), CommandLine.arguments.count == 2 else {
    throw AdapterError.device
  }
  let ticket = WiredMemoryTicket(
    size: min(90_000_000_000, Int(gpu.recommendedMaxWorkingSetSize)), policy: WiredMaxPolicy())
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
