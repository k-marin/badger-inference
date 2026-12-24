import Foundation
import MLX

// Gather only the selected PLE rows. The 128 on-disk shards are partitions of
// one logical table, not one shard per hash head.
final class FlashRows: Sendable {
  // Valid only inside withUnsafeMutableBytes. Each iteration writes a
  // disjoint token and head range in all three planes. concurrentPerform joins
  // all readers before the closure returns or MLX consumes the buffer.
  private struct Output: @unchecked Sendable {
    let base: UnsafeMutableRawPointer
  }
  private let parallel = ProcessInfo.processInfo.environment["BADGER_PARALLEL_ROWS"] != "0"

  enum Failure: Error { case unsupportedLayout }
  private struct Span {
    let file: Data
    let offset: Int
  }
  private let banks: [[Span]]
  private let rows: Int

  init(_ root: URL) throws {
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
        ("weight", 20, "U32", 80), ("scales", 5, "BF16", 10), ("biases", 5, "BF16", 10),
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
        spans.append(Span(file: file, offset: start + offsets[0]))
      }
      table.append(spans)
    }
    banks = table
    rows = height
  }

  func gather(_ history: MLXArray, _ mul: [Int64], _ sizes: [Int], _ eos: Int) -> MLXArray {
    let ids = history.asArray(Int32.self)
    let n = ids.count - 2
    precondition(
      history.dim(0) == 1 && mul.count >= 3 && sizes.count == 16
        && sizes.reduce(0, +) <= rows * banks.count)
    var packed = Data(count: n * 16 * 100)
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
              let width = k == 0 ? 80 : 10
              let offset = bank[k].offset + (row % rows) * width
              let dst = (k == 0 ? 0 : (70 + 10 * k) * 16 * n) + j * width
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
    let len = n * 16
    let w = MLXArray(packed[..<(80 * len)], [len, 20], dtype: .uint32)
    let s = MLXArray(packed[(80 * len)..<(90 * len)], [len, 5], dtype: .bfloat16)
    let b = MLXArray(packed[(90 * len)...], [len, 5], dtype: .bfloat16)
    return dequantized(w, scales: s, biases: b, groupSize: 32, bits: 4).asType(.float16).reshaped(
      1, n, 2560)
  }
}
