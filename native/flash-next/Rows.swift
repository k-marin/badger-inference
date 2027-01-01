import Foundation
import MLX
import Metal
import Synchronization

// Gather only the selected PLE rows. The 128 on-disk shards are partitions of
// one logical table, not one shard per hash head.
final class FlashRows: Sendable {
  // Valid only inside withUnsafeMutableBytes. Each iteration writes a
  // disjoint token and head range in all three planes. concurrentPerform joins
  // all readers before the closure returns or MLX consumes the buffer.
  private struct Output: @unchecked Sendable {
    let base: UnsafeMutableRawPointer
  }
  private let scheduled = ProcessInfo.processInfo.environment["BADGER_GPU_PLAN"] == "1"
  private let parallel = ProcessInfo.processInfo.environment["BADGER_PARALLEL_ROWS"] != "0"

  enum Failure: Error { case unsupportedLayout }
  private struct Span {
    let file: Data
    let offset: Int
  }
  private let banks: [[Span]]
  private let rows: Int
  let preloadCount: Int
  let widthBytes: Int

  private static func readShard(_ device: MTLDevice, _ url: URL, offset: Int, length: Int) throws -> Data {
    // Read once into the final backing storage without adding a second copy
    // of the preloaded planes to the filesystem cache.
    let fd = open(url.path, O_RDONLY)
    guard fd >= 0 else { throw Failure.unsupportedLayout }
    defer { close(fd) }
    _ = fcntl(fd, F_NOCACHE, 1)
    guard let buffer = device.makeBuffer(length: length, options: .storageModeShared)
    else { throw Failure.unsupportedLayout }
    let dst = buffer.contents()
    do {
      var done = 0
      while done < length {
        let n = pread(fd, dst.advanced(by: done), min(8 << 20, length - done),
                      off_t(offset + done))
        if n < 0 && errno == EINTR { continue }
        guard n > 0 else { throw Failure.unsupportedLayout }
        done += n
      }
    }
    // Retain shared storage for the lifetime of the CPU gather view.
    return Data(bytesNoCopy: dst, count: length, deallocator: .custom { [buffer] _, _ in
      withExtendedLifetime(buffer) {}
    })
  }

  init(_ root: URL, preload: Bool = true) throws {
    guard let count = Int(ProcessInfo.processInfo.environment["BADGER_FLASH_PLE_SHARDS"] ?? "0"),
      (0...128).contains(count) else { throw Failure.unsupportedLayout }
    let bytes = ProcessInfo.processInfo.environment["BADGER_FLASH_Q8_SLOTS"] == nil ? 80 : 160
    widthBytes = bytes
    preloadCount = preload ? count : 0
    let device = preloadCount > 0 ? MTLCreateSystemDefaultDevice() : nil
    let index = try Data(contentsOf: root.appendingPathComponent("model.safetensors.index.json"))
    guard let metadata = try JSONSerialization.jsonObject(with: index) as? [String: Any],
      let map = metadata["weight_map"] as? [String: String]
    else { throw Failure.unsupportedLayout }
    var files = [String: (Data, Int, [String: Any])]()
    var table = [[Span]]()
    let height = 2_500_012
    for shard in 0..<128 {
      var spans = [Span]()
      for (part, columns, dtype, stride) in [
        ("weight", bytes/4, "U32", bytes), ("scales", 5, "BF16", 10), ("biases", 5, "BF16", 10),
      ] {
        let key =
          "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.\(shard).\(part)"
        guard let name = map[key], !name.contains("/"), name.hasSuffix(".safetensors") else {
          throw Failure.unsupportedLayout
        }
        if files[name] == nil {
          let file = try Data(contentsOf: root.appendingPathComponent(name), options: .alwaysMapped)
          guard file.count > 8 else { throw Failure.unsupportedLayout }
          let length = file.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
          guard length < 100_000_000, length <= file.count - 8 else {
            throw Failure.unsupportedLayout
          }
          let start = Int(length) + 8
          guard
            let header = try JSONSerialization.jsonObject(with: file[8..<start]) as? [String: Any]
          else { throw Failure.unsupportedLayout }
          files[name] = (file, start, header)
        }
        guard let (file, start, header) = files[name], let item = header[key] as? [String: Any],
          item["shape"] as? [Int] == [height, columns], item["dtype"] as? String == dtype,
          let offsets = item["data_offsets"] as? [Int], offsets.count == 2,
          offsets[0] >= 0, offsets[1] <= file.count - start, offsets[1] >= offsets[0],
          offsets[1] - offsets[0] == height * stride
        else { throw Failure.unsupportedLayout }
        let offset = start + offsets[0]
        // Spread the selected shards across all hash heads. Copy actual packed
        // data before readiness, so gathers hit owned RAM instead of the mapping.
        if preload && (shard + 1) * count / 128 > shard * count / 128 {
          guard let device else { throw Failure.unsupportedLayout }
          let owned = try Self.readShard(device, root.appendingPathComponent(name),
                                         offset: offset, length: height * stride)
          spans.append(Span(file: owned, offset: 0))
        } else {
          spans.append(Span(file: file, offset: offset))
        }
      }
      table.append(spans)
    }
    banks = table
    rows = height
  }

  func gather(_ history: MLXArray, _ mul: [Int64], _ sizes: [Int], _ eos: Int) -> MLXArray {
    // For a short Q4 verification, MLX schedules the host lookup after
    // the history is ready. No Swift-side evaluation of the draft here.
    let count = history.size - 2
    if scheduled, widthBytes == 80, history.dim(0) == 1, (1...16).contains(count),
       let packed = MLXFast.badgerGather(history: history, words: count * 400, fill: { [self] ids, dst in
         let data = pack(Array(ids), mul, sizes, eos)
         data.withUnsafeBytes { src in
           dst.copyMemory(from: src.baseAddress!, byteCount: data.count)
         }
       }) {
      let len = count * 16
      let weights = packed[0..<(len*20)].reshaped(len, 20)
      let meta = packed[(len*20)...].view(dtype: .bfloat16).reshaped(2, len, 5)
      return dequantized(weights, scales: meta[0], biases: meta[1],
        groupSize: 32, bits: 4).asType(.float16).reshaped(1, count, 2560)
    }
    let ids = history.asArray(Int32.self)
    let n = ids.count - 2
    precondition(history.dim(0) == 1)
    return unpack(pack(ids, mul, sizes, eos), n)
  }

  fileprivate func pack(_ ids: [Int32], _ mul: [Int64], _ sizes: [Int], _ eos: Int) -> Data {
    precondition(ids.count > 2 && mul.count >= 3 && sizes.count == 16
      && sizes.reduce(0, +) <= rows * banks.count)
    let n = ids.count - 2
    var packed = Data(count: n * 16 * (widthBytes + 20))
    packed.withUnsafeMutableBytes { (dest: UnsafeMutableRawBufferPointer) in
      let output = Output(base: dest.baseAddress!)
      // Verification touches up to 48 scattered ranges per token. Split a
      // short block by hash head too, so cold mapped pages can fault in
      // concurrently. Large prompt chunks already have enough token jobs.
      let stripes = parallel && (2...8).contains(n) ? 4 : 1
      let chunks = parallel ? (n < 64 ? max(1, min(n, 8)) : min(64, (n + 7) / 8)) : 1
      let jobs = chunks * stripes
      let copy: @Sendable (Int) -> Void = { [self] job in
        let chunk = job / stripes
        let range = (n * chunk / chunks)..<(n * (chunk + 1) / chunks)
        let heads = 16 / stripes
        let first = (job % stripes) * heads
        let initialBase = sizes.prefix(first).reduce(0, +)
        for t in range {
          let pair = (Int64(ids[t + 2]) &* mul[0]) ^ (Int64(ids[t + 1]) &* mul[1])
          let older = ids[t + 1] == eos ? Int64(eos) : Int64(ids[t])
          let triple = pair ^ (older &* mul[2])
          var base = initialBase
          for i in first..<(first + heads) {
            let h = i < 8 ? pair : triple
            let row = base + Int(UInt64(bitPattern: h) % UInt64(sizes[i]))
            base += sizes[i]
            let bank = banks[row / rows]
            let j = t * 16 + i
            for k in 0..<3 {
              let width = k == 0 ? widthBytes : 10
              let offset = bank[k].offset + (row % rows) * width
              let dst = (k == 0 ? 0 : (widthBytes + 10 * (k-1)) * 16 * n) + j * width
              bank[k].file.withUnsafeBytes { (src: UnsafeRawBufferPointer) in
                output.base.advanced(by: dst).copyMemory(
                  from: src.baseAddress!.advanced(by: offset), byteCount: width)
              }
            }
          }
        }
      }
      if jobs == 1 {
        copy(0)
      } else {
        DispatchQueue.concurrentPerform(iterations: jobs, execute: copy)
      }
    }
    return packed
  }

  fileprivate func unpack(_ packed: Data, _ n: Int) -> MLXArray {
    let len = n * 16
    let w = MLXArray(packed[..<(widthBytes * len)], [len, widthBytes/4], dtype: .uint32)
    let s = MLXArray(packed[(widthBytes * len)..<((widthBytes + 10) * len)], [len, 5], dtype: .bfloat16)
    let b = MLXArray(packed[((widthBytes + 10) * len)...], [len, 5], dtype: .bfloat16)
    return dequantized(w, scales: s, biases: b, groupSize: 32, bits: widthBytes/20).asType(.float16).reshaped(
      1, n, 2560)
  }
}

// Single-flight target paging. The MTP layer remains independently resident.
// MLX sees the same shared Metal storage that pread fills. Publish slots only
// after all nine planes are present and finish each group before any reuse.
final class FlashPager {
  enum Failure: Error { case layout }
  final class Source {
    let fd: Int32
    let base: Int
    let metadata: [String:Any]
    init(_ url: URL) throws {
      let file = try Data(contentsOf: url, options: .alwaysMapped)
      guard file.count >= 8 else { throw Failure.layout }
      let length = file.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
      guard length <= file.count-8, length < 100_000_000,
        let meta = try JSONSerialization.jsonObject(with: file[8..<(8+Int(length))]) as? [String:Any]
      else { throw Failure.layout }
      metadata = meta
      base = 8 + Int(length)
      fd = open(url.path, O_RDONLY)
      guard fd >= 0 else { throw Failure.layout }
      _ = fcntl(fd, F_NOCACHE, 1)
    }
    deinit { if fd >= 0 { close(fd) } }
  }

  final class Plane: @unchecked Sendable {
    let source: Source
    let offset, stride: Int
    let storage: Data
    let array: MLXArray
    let packed: Bool
    init(_ src: Source, _ key: String, _ slots: Int,
         _ output: Int, _ input: Int) throws {
      let weight = key.hasSuffix(".weight")
      let cols = input / (weight ? 4 : 64)
      let bytes = cols * output * (weight ? 4 : 2)
      guard let meta = src.metadata[key] as? [String:Any],
        meta["shape"] as? [Int] == [512, output, cols],
        meta["dtype"] as? String == (weight ? "U32" : "BF16"),
        let bounds = meta["data_offsets"] as? [Int], bounds.count == 2,
        bounds[0] >= 0, bounds[1] >= bounds[0], bounds[1]-bounds[0] == bytes*512
      else { throw Failure.layout }
      source = src
      offset = src.base + bounds[0]
      stride = bytes
      packed = weight
      // MLX wires its own buffers under the worker ticket. External pointers
      // bypass that allocator and can cause swap during every GPU dispatch.
      let owned = MLXArray(Data(count: slots*bytes), [slots,output,cols],
                           dtype: weight ? .uint32 : .float16)
      array = owned
      storage = owned.asData(access: .noCopy).data
      precondition(storage.count == slots*bytes)
    }
    func read(_ id: Int, _ slot: Int, _ count: Int = 1) {
      // Only this plane writes its retained, contiguous allocation.
      storage.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
        fill(UnsafeMutableRawPointer(mutating: raw.baseAddress!).advanced(by: slot*stride), id, count)
      }
    }
    private func fill(_ dst: UnsafeMutableRawPointer, _ id: Int, _ count: Int) {
      var done = 0
      while done < count*stride {
        let n = pread(source.fd, dst.advanced(by: done), min(8<<20, count*stride-done),
                      off_t(offset + id*stride + done))
        if n < 0 && errno == EINTR { continue }
        guard n > 0 else { fatalError("Short Q8 expert read. Stopping before dispatch.") }
        done += n
      }
      if !packed {
        let values = dst.assumingMemoryBound(to: UInt16.self)
        for i in 0..<(count*stride/2) {
          values[i] = Float16(Float(bitPattern: UInt32(values[i]) << 16)).bitPattern
        }
      }
    }
  }

  final class Bank {
    let planes: [Plane]
    var resident: [Int:Int]
    var age: [Int]
    var clock = 0
    var misses = 0
    var hits = 0
    init(_ spans: [Plane], _ slots: Int) {
      planes = spans
      age = Array(repeating: 0, count: slots)
      resident = Dictionary(uniqueKeysWithValues: (0..<slots).map { ($0,$0) })
      DispatchQueue.concurrentPerform(iterations: 9) { spans[$0].read(0,0,slots) }
    }

    func load(_ ids: Set<Int>) {
      clock += 1
      let missing = ids.filter { resident[$0] == nil }
      hits += ids.count - missing.count
      misses += missing.count
      if !missing.isEmpty {
        let victims = resident.filter { !ids.contains($0.key) }.sorted { age[$0.value] < age[$1.value] }
        precondition(victims.count >= missing.count)
        let jobs = Array(zip(missing, victims))
        let spans = planes
        DispatchQueue.concurrentPerform(iterations: jobs.count*9) { i in
          let (id, victim) = jobs[i/9]
          spans[i%9].read(id, victim.value)
        }
        for (id, victim) in jobs {
          resident.removeValue(forKey: victim.key)
          resident[id] = victim.value
        }
      }
      for id in ids { age[resident[id]!] = clock }
    }

    func project(_ input: MLXArray, _ indices: MLXArray) -> MLXArray {
      let ids = indices.asArray(Int32.self).map { Int($0) }
      precondition(ids.allSatisfy { (0..<512).contains($0) } && indices.dim(-1) == 10)
      let x = input.reshaped(-1,2560)
      let needed = Set(ids)
      // For a wide prompt compute already resident rows first, then the misses.
      // Each selected expert is loaded at most once per layer per prompt chunk.
      let groups: [Set<Int>]
      if needed.count <= age.count {
        groups = [needed]
      } else {
        let ordered = needed.sorted { (resident[$0] != nil ? $0 : 512+$0) <
                                     (resident[$1] != nil ? $1 : 512+$1) }
        groups = stride(from: 0, to: ordered.count, by: age.count).map {
          Set(ordered[$0..<min($0+age.count,ordered.count)])
        }
      }
      var inverse = Array(repeating: Int32(0), count: ids.count)
      var position = 0
      var parts = [MLXArray]()
      for group in groups {
        load(group)
        var order = ids.indices.filter { group.contains(ids[$0]) }
        if order.count >= 64 { order.sort { resident[ids[$0]]! < resident[ids[$1]]! } }
        for j in order { inverse[j] = Int32(position); position += 1 }
        let slots = MLXArray(order.map { UInt32(resident[ids[$0]]!) })
        let rows = MLXArray(order.map { UInt32($0/10) })
        func mm(_ a: MLXArray, _ i: Int, _ lhs: MLXArray?) -> MLXArray {
          gatherQuantizedMM(a, planes[i].array, scales: planes[i+1].array, biases: planes[i+2].array,
            lhsIndices: lhs, rhsIndices: slots, transpose: true, groupSize: 64, bits: 8)
        }
        let expanded = x.reshaped(-1,1,2560)
        let gate = mm(expanded,0,rows)
        let up = mm(expanded,3,rows)
        let out = mm(gate * sigmoid(gate) * up,6,nil).reshaped(-1,2560)
        eval(out)
        parts.append(out)
      }
      precondition(position == ids.count)
      let flat = parts.count == 1 ? parts[0] : concatenated(parts, axis: 0)
      let result = ids.count < 64 && groups.count == 1 ? flat : take(flat, MLXArray(inverse), axis: 0)
      return result.reshaped(indices.shape + [2560])
    }
  }

  var banks = [Bank]()
  init(_ root: URL, _ slots: Int) throws {
    let data = try Data(contentsOf: root.appendingPathComponent("model.safetensors.index.json"))
    guard (10...512).contains(slots),
      let index = try JSONSerialization.jsonObject(with: data) as? [String:Any],
      let names = index["weight_map"] as? [String:String] else { throw Failure.layout }
    var sources = [String:Source]()
    for i in 0..<48 {
      var spans = [Plane]()
      for proj in ["gate","up","down"] {
        for kind in ["weight","scales","biases"] {
          let key = "language_model.model.layers.\(i).mlp.switch_mlp.\(proj)_proj.\(kind)"
          guard let name = names[key], !name.contains("/"), name.hasSuffix(".safetensors")
          else { throw Failure.layout }
          if sources[name] == nil { sources[name] = try Source(root.appendingPathComponent(name)) }
          spans.append(try Plane(sources[name]!,key,slots,
                                 proj == "down" ? 2560 : 640,proj == "down" ? 640 : 2560))
        }
      }
      banks.append(Bank(spans,slots))
    }
  }
}

// Request-local, single-consumer PLE lookahead. Only the CPU packing job
// runs on the background queue. MLX arrays stay on the worker thread.
final class FlashRowPipeline {
  private final class Job: Sendable {
    let ids: [Int32]
    let mul: [Int64]
    let sizes: [Int]
    let eos: Int
    let result = Mutex<Data?>(nil)
    let ready = DispatchGroup()
    init(_ ids: [Int32], rows: FlashRows, mul: [Int64], sizes: [Int], eos: Int) {
      self.ids = ids
      self.mul = mul
      self.sizes = sizes
      self.eos = eos
      DispatchQueue.global(qos: .userInitiated).async(group: ready) { [self] in
        let data = rows.pack(ids, mul, sizes, eos)
        result.withLock { $0 = data }
      }
    }
  }
  let rows: FlashRows
  private let prompt: [Int32]
  private let boundary: Int
  private let width: Int
  private var cursor = 0
  private var job: Job?
  private(set) var hits = 0
  private(set) var wait = 0.0
  private let ahead: Bool

  init(_ rows: FlashRows, prompt: [Int32], boundary: Int, width: Int, ahead: Bool) {
    self.rows = rows
    self.prompt = prompt
    self.boundary = boundary
    self.width = width
    self.ahead = ahead
  }

  func gather(_ history: MLXArray, _ mul: [Int64], _ sizes: [Int], _ eos: Int) -> MLXArray {
    precondition(history.dim(0) == 1)
    let ids = history.asArray(Int32.self)
    let n = ids.count - 2
    let start = ProcessInfo.processInfo.systemUptime
    let data: Data
    // Always join, even on a changed chunk boundary, to bound outstanding work.
    job?.ready.wait()
    if let job, job.ids == ids, job.mul == mul, job.sizes == sizes, job.eos == eos,
       let packed = job.result.withLock({ $0 }) {
      data = packed
      hits += 1
    } else {
      data = rows.pack(ids, mul, sizes, eos)
    }
    job = nil
    wait += ProcessInfo.processInfo.systemUptime - start
    cursor += n
    if ahead && cursor >= 2 && cursor < prompt.count - 64 {
      var end = min(prompt.count - 1, (cursor / width + 1) * width)
      if cursor < boundary { end = min(end, boundary) }
      // The single PLE layer uses the preceding two token IDs. Check them
      // against the actual cache history before trusting any packed bytes.
      job = Job(Array(prompt[(cursor - 2)..<end]), rows: rows, mul: mul, sizes: sizes, eos: eos)
    }
    return rows.unpack(data, n)
  }
}
