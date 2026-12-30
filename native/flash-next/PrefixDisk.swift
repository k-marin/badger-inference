import CryptoKit
import Foundation
import MLX
import MLXLMCommon

// One private checkpoint per worker profile. Store the attention history once,
// with separate recurrent snapshots for shorter exact token prefixes.
final class PrefixDisk {
  struct Key: Codable {
    let length: Int
    let hash: String
  }
  struct Manifest: Codable {
    let model: String
    let keys: [Key]
    let checksum: String
  }
  struct Restored {
    let target: [KVCache]
    let draft: [KVCache]
    let last: MLXArray
  }
  private let directory: URL
  private let model: String
  private var manifest: Manifest?
  private var staged: Data?
  private let fm = FileManager.default
  private var weights: URL { directory.appendingPathComponent("state.safetensors") }
  private var index: URL { directory.appendingPathComponent("index.json") }
  private static func digest(_ data: Data) -> String {
    Data(SHA256.hash(data: data)).base64EncodedString()
  }
  // Bind positions and token hashes to the payload, including the short branches.
  private func checksum(_ data: Data, _ keys: [Key]) -> String {
    var sha = SHA256()
    sha.update(data: Data(model.utf8))
    for key in keys { sha.update(data: Data("/\(key.length)/\(key.hash)".utf8)) }
    sha.update(data: data)
    return Data(sha.finalize()).base64EncodedString()
  }
  private func hash(_ ids: [Int32], _ n: Int) -> String {
    ids.prefix(n).withUnsafeBytes { Self.digest(Data($0)) }
  }

  init?(root: URL, step: Int) {
    let env = ProcessInfo.processInfo.environment
    guard env["BADGER_PREFIX_CACHE"] != "0", env["BADGER_FLASH_FAST"] != "1",
      (env["BADGER_FLASH_DISK_PREFIX"] ?? env["BADGER_FLASH_REPORT_LIMITS"]) == "1"
    else { return nil }
    let namespace = env["BADGER_FLASH_Q8_SLOTS"] == nil ? "flash-next-v1" : "flash-next-q8-v1"
    // Offline regression tests can use a unique temporary directory.
    if let test = env["BADGER_FLASH_TEST_CACHE"], env["BADGER_FLASH_REPORT_LIMITS"] == nil {
      directory = URL(fileURLWithPath: test).appendingPathComponent(namespace)
    } else {
      directory = fm.homeDirectoryForCurrentUser
        .appendingPathComponent("Library/Caches/BadgerInference").appendingPathComponent(namespace)
    }
    do {
      let files = try fm.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)
        .filter { ["safetensors", "json"].contains($0.pathExtension) }
        .sorted { $0.path < $1.path }
      var stamp = "v1/\(step)/\(env["BADGER_EXPERTS"] ?? "grouped")/\(env["BADGER_DRAFT_HEAD"] ?? "original")"
      for url in files + [URL(fileURLWithPath: CommandLine.arguments[0])] {
        let path = url.resolvingSymlinksInPath().path
        let attr = try fm.attributesOfItem(atPath: path)
        guard let date = attr[.modificationDate] as? Date, let size = attr[.size] as? NSNumber,
          let inode = attr[.systemFileNumber] as? NSNumber else { return nil }
        stamp += "/\(path)/\(inode)/\(size)/\(date.timeIntervalSince1970)"
      }
      model = Self.digest(Data(stamp.utf8))
      try fm.createDirectory(at: directory, withIntermediateDirectories: true,
                             attributes: [.posixPermissions: 0o700])
      let a = try fm.attributesOfItem(atPath: directory.path)
      guard a[.type] as? FileAttributeType == .typeDirectory,
        a[.ownerAccountID] as? UInt32 == getuid(), a[.posixPermissions] as? Int == 0o700
      else { return nil }
      if let data = try? Data(contentsOf: index),
         let m = try? JSONDecoder().decode(Manifest.self, from: data), m.model == model,
         let modified = try? index.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate,
         modified.timeIntervalSinceNow > -86400 {
        // Sequential read before the ready handshake avoids cold mmap page
        // faults on the first request. Release after first use or replacement.
        let start = ProcessInfo.processInfo.systemUptime
        if let bytes = try? Data(contentsOf: weights), checksum(bytes, m.keys) == m.checksum {
          staged = bytes
          manifest = m
          let msg = "Flash disk staged \(bytes.count) bytes in \(ProcessInfo.processInfo.systemUptime - start)s\n"
          FileHandle.standardError.write(Data(msg.utf8))
        }
      } else {
        try? fm.removeItem(at: weights)
        try? fm.removeItem(at: index)
      }
    } catch { return nil }
  }

  func match(_ ids: [Int32], above: Int) -> Int? {
    manifest?.keys.first { $0.length > above && $0.length < ids.count &&
      $0.length <= 32768 && hash(ids, $0.length) == $0.hash }?.length
  }

  private func attention(_ caches: [KVCache], _ n: Int, _ name: String,
                         _ tensors: inout [String: MLXArray]) throws {
    for (i, layer) in caches.enumerated() where !(layer is MambaCache) {
      guard let pair = layer as? CacheList, pair[0].offset >= n, pair[1].offset >= n,
        pair[0].state.count == 2, pair[1].state.count == 1 else { throw Failure.invalid }
      for (j, a) in pair[0].state.enumerated() {
        tensors["\(name).\(i).\(j)"] = a[.ellipsis, ..<n, 0...]
      }
      tensors["\(name).\(i).idx"] = pair[1].state[0][0..., ..<n, 0...]
    }
  }
  enum Failure: Error { case invalid }
  typealias Snapshot = (n: Int, layers: [(Int, KVCache)], last: MLXArray)
  func save(_ ids: [Int32], points: [Snapshot], target: [KVCache], draft: [KVCache]) throws {
    guard let top = points.first, match(ids, above: 0) == nil else { return }
    var arrays = [String: MLXArray]()
    try attention(target, top.n, "t", &arrays)
    try attention(draft, top.n - 1, "d", &arrays)
    for point in points {
      arrays["last.\(point.n)"] = point.last
      for (i, layer) in point.layers {
        guard layer.state.count == Int(layer.metaState[0]) else { throw Failure.invalid }
        for (j, a) in layer.state.enumerated() {
          arrays["r.\(point.n).\(i).\(j)"] = a
        }
      }
    }
    guard arrays.values.reduce(0, { $0 + $1.nbytes }) < 3_000_000_000 else { throw Failure.invalid }
    let tmp = directory.appendingPathComponent("pending.safetensors")
    defer { try? fm.removeItem(at: tmp) }
    try MLX.save(arrays: arrays, url: tmp)
    let keys = points.map { Key(length: $0.n, hash: hash(ids, $0.n)) }
    let m = Manifest(model: model, keys: keys,
                     checksum: checksum(try Data(contentsOf: tmp, options: .alwaysMapped), keys))
    guard rename(tmp.path, weights.path) == 0 else { throw Failure.invalid }
    try JSONEncoder().encode(m).write(to: index, options: .atomic)
    staged = nil
    manifest = m
  }

  func restore(_ n: Int, target: [KVCache], draft: [KVCache]) throws -> Restored {
    let data: Data
    if let staged {
      data = staged
      self.staged = nil
    } else {
      data = try Data(contentsOf: weights)
      guard let manifest, checksum(data, manifest.keys) == manifest.checksum else { throw Failure.invalid }
    }
    let arrays = try MLX.loadArrays(data: data)
    func get(_ key: String) throws -> MLXArray {
      guard let x = arrays[key] else { throw Failure.invalid }
      return x
    }
    for (caches, name, length) in [(target, "t", n), (draft, "d", n - 1)] {
      for (i, layer) in caches.enumerated() {
        if let pair = layer as? CacheList {
          let kv = try (0..<2).map { try get("\(name).\(i).\($0)") }
          let idx = try get("\(name).\(i).idx")
          guard kv.allSatisfy({ $0.ndim == 4 && $0.dim(2) >= length }),
                idx.ndim == 3, idx.dim(1) >= length else { throw Failure.invalid }
          var keyValues = pair[0], indexer = pair[1]
          keyValues.state = kv.map { $0[.ellipsis, ..<length, 0...] }
          indexer.state = [idx[0..., ..<length, 0...]]
        } else if let layer = layer as? MambaCache, let count = Int(layer.metaState[0]) {
          layer.state = try (0..<count).map { try get("r.\(n).\(i).\($0)") }
        } else { throw Failure.invalid }
      }
    }
    return Restored(target: target, draft: draft, last: try get("last.\(n)"))
  }
  func invalidate() { manifest = nil }
}
