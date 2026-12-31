import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Metal

struct Job: Decodable {
  let directory: String
  let prompt: [Int32]
  let count: Int
  let repeats: Int
  let wired: Int
  let fp16: Bool?
  let fused: Bool?
  let profile: Bool?
  let compareMetal: Bool?
  let stops: [Int32]?
}

struct Sample: Encodable {
  let first: Double
  let decode: Double
  let tokens: [Int32]
  var metalRows: Int? = nil
  var depth: Int? = nil
  var graph: Double? = nil
  var submit: Double? = nil
  var read: Double? = nil
  var cpu: Double? = nil
}

enum Failure: Error { case invalidJob, unsupportedModel, projectionMismatch, swiftMetalUnavailableOrInvalidRows }

func now() -> Double { ProcessInfo.processInfo.systemUptime }

func benchmark(_ job: Job, worker: Bool) throws {
  let root = URL(fileURLWithPath: job.directory, isDirectory: true)
  let config = try Data(contentsOf: root.appendingPathComponent("config.json"))
  let base = try JSONDecoder().decode(BaseConfiguration.self, from: config)
  guard base.modelType == "qwen3_next", base.perLayerQuantization != nil else {
    throw Failure.unsupportedModel
  }
  if job.fused == true {
    guard job.fp16 == true else { throw Failure.unsupportedModel }
    try Decoder.validate(config)
  }
  Memory.cacheLimit = 512 * 1024 * 1024
  let model = Qwen3NextModel(try JSONDecoder().decode(Qwen3NextConfiguration.self, from: config))
  try loadWeights(
    modelDirectory: root, model: model, perLayerQuantization: base.perLayerQuantization)
  if job.fp16 == true {
    model.apply { $0.dtype == .bfloat16 ? $0.asType(.float16) : $0 }
    eval(model)
    Memory.clearCache()
  }
  model.train(false)
  let compare = job.compareMetal == true
  let setting = ProcessInfo.processInfo.environment["BADGER_SWIFT_METAL_ROWS"] ?? "0"
  let variants = compare ? [0, 2, 4, 8] : [Int(setting) ?? -1]
  if compare { try verifyProjections(model, variants: variants) }
  let decoders = try variants.map { rows in
    job.fused == true ? try Decoder(model, rows: rows) : nil
  }
  if worker {
    guard let decoder = decoders[0] else { throw Failure.unsupportedModel }
    return try serveTokens(model, decoder: decoder)
  }
  // Keep a one-token dependency chain on the GPU. Only read the previous ID
  // after submitting the next step. Drain the final step before stopping time.
  let depths = job.profile == true ? [1, 2, 4, 0] : [1]
  // Warm every variant once, then rotate the first variant each round.
  for iteration in 0..<((1 + job.repeats * depths.count) * variants.count) {
    let index = (iteration + iteration / variants.count) % variants.count
    let decoder = decoders[index]
    let depth = depths[max(0, iteration - 1) % depths.count]
    let cache = model.makeCache()
    var prefill = true
    func next(_ ids: MLXArray) -> MLXArray {
      let logits: MLXArray
      if !prefill, let decoder {
        logits = decoder.next(ids, cache)
      } else {
        logits = model(ids.reshaped(1, -1), cache: cache)
        prefill = false
      }
      return argMax(logits[0, -1], axis: -1).asType(.int32)
    }
    if let stops = job.stops {
      var token = next(MLXArray(job.prompt))
      for step in 0..<job.count {
        let current = token
        if step + 1 < job.count {
          token = next(current)
          asyncEval(token)
        }
        let id = current.item(Int32.self)
        if stops.contains(id) {
          eval(token)
          break
        }
        FileHandle.standardOutput.write(Data("\(id)\n".utf8))
      }
      return
    }
    let begin = now()
    var token = next(MLXArray(job.prompt))
    var ids = [token.item(Int32.self)]
    let first = now()
    var graph = 0.0
    var submit = 0.0
    var read = 0.0
    let cpuStart = clock()
    var queue: [MLXArray] = []
    for _ in 1..<job.count {
      let t0 = now()
      token = next(token)
      let t1 = now()
      asyncEval(token)
      let t2 = now()
      queue.append(token)
      if queue.count > depth {
        ids.append(queue.removeFirst().item(Int32.self))
      }
      graph += t1 - t0
      submit += t2 - t1
      read += now() - t2
    }
    let drain = now()
    for id in queue { ids.append(id.item(Int32.self)) }
    let end = now()
    let cpu = Double(clock() - cpuStart) / Double(CLOCKS_PER_SEC)
    var sample = Sample(first: first - begin, decode: end - first, tokens: ids)
    if compare { sample.metalRows = variants[index] }
    if job.profile == true {
      sample.depth = depth
      sample.graph = graph
      sample.submit = submit
      sample.read = read + end - drain
      sample.cpu = cpu
    }
    var output = try JSONEncoder().encode(sample)
    output.append(10)
    FileHandle.standardOutput.write(output)
  }
}

func run() async throws {
  let worker = CommandLine.arguments.dropFirst().first == "--worker"
  let data = worker ? Data((readLine() ?? "").utf8) : FileHandle.standardInput.readDataToEndOfFile()
  let job = try JSONDecoder().decode(Job.self, from: data)
  guard worker || ((2...512).contains(job.count) && (1...20).contains(job.repeats) &&
    (1...2048).contains(job.prompt.count)), job.wired > 0,
    let device = MTLCreateSystemDefaultDevice()
  else { throw Failure.invalidJob }
  let ticket = WiredMemoryTicket(
    size: min(job.wired, Int(device.recommendedMaxWorkingSetSize)), policy: WiredMaxPolicy())
  _ = await ticket.start()
  do {
    try benchmark(job, worker: worker)
  } catch {
    _ = await ticket.end()
    throw error
  }
  _ = await ticket.end()
}

do {
  try await run()
} catch {
  FileHandle.standardError.write(Data("BadgerSwift: \(error)\n".utf8))
  exit(1)
}
