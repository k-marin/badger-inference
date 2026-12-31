"""Run the actual Swift depth and prompt-copy controllers independently of the model on macOS."""
from pathlib import Path
import subprocess
import tempfile


source = Path(__file__).with_name("main.swift").read_text()
controller = source[source.index("struct FlashDepth"):source.index("private let adaptive =")]
controller += source[source.index("struct FlashCopy"):source.index("private let copyEnabled")]
draft = Path(__file__).with_name("DFlash2.swift").read_text()
controller = "import Foundation\n" + controller + "struct Width {\n" + draft[
    draft.index("  struct Schedule"):draft.index("  // One SIMD group")
] + "}\n"
checks = """
var packed = [Int32](repeating: 0, count: 71)
packed[0...3] = [1, 2, 3, 4]
packed[8] = 9000
packed[16] = 9
packed[23] = 4000
packed[38] = 10
packed[59] = 9000
func plan(_ depth: Int, stops: [Int] = [], budget: Int? = nil) -> [FlashFork] {
    FlashFork.plan(packed, depth: depth, stops: stops, budget: budget)
}
let fork = plan(3)[0]
precondition(fork.common == 2 && fork.suffix == [9, 10])
precondition(fork.selected([2, 9, 5, 6, 10, 11], block: [1, 2, 3, 4]))
precondition(!fork.selected([6, 9, 5, 6, 10, 11], block: [1, 2, 3, 4]))
precondition(!fork.selected([2, 3, 5, 6, 10, 11], block: [1, 2, 3, 4]))
precondition(plan(6,budget: 8).first?.suffix == [9])
precondition(plan(7,budget: 8).isEmpty)
precondition(plan(3, stops: [9]).isEmpty)
precondition(plan(3, stops: [2]).isEmpty)
packed[8] = 1000
precondition(plan(3).isEmpty)
packed[8] = 8000
packed[9] = 8000
packed[15] = 20
packed[17] = 21
packed[22] = 2000
packed[24] = 4000
for i in 50..<71 { packed[i] = 8000 }
for width in 8...16 {
    let branches = plan(7, budget: width)
    precondition(branches.reduce(8) { $0+$1.suffix.count } == width)
    precondition(branches.allSatisfy { $0.common+$0.suffix.count <= 8 })
}
precondition(plan(7,budget: 16).count == 3)
print("Tree selection, prefix rejection, stop handling and row bounds passed")

for limit in 1...7 {
    precondition(Width.depth(ArraySlice(repeating: 10000, count: 7), limit: limit) == limit)
    precondition(Width.depth(ArraySlice(repeating: 0, count: 7), limit: limit) == min(limit, 2))
}
precondition(Width.depth([10000,10000,10000,0,10000,10000,10000], limit: 7) == 3)

var fit = Width.Schedule()
let low = fit.probability(3000)
let high = fit.probability(9000)
let unseen = fit.probability(7000)
for _ in 0..<64 {
    fit.observe([3000,9000,7000], accepted: 1, ms: 25)
    fit.observe([3000,9000,7000,7000,7000,7000,7000], accepted: 1, ms: 41)
}
precondition(fit.probability(3000) > low && fit.probability(9000) < high)
precondition(fit.probability(7000) == unseen)
precondition(fit.slope > 3 && fit.overhead > 0)
var calibrated = Width.Schedule()
let prior = calibrated.cost(8)
calibrated.record(rows: 8, scores: [8000,8000,8000], accepted: 1, ms: 9999)
precondition(calibrated.cost(8) == prior)
for _ in 0..<20 {
    calibrated.record(rows: 8, scores: [8000,8000,8000], accepted: 1, ms: 40)
}
precondition(calibrated.cost(8) > prior && calibrated.samples == 21)
precondition(calibrated.chance(8000, depth: 0) > calibrated.chance(8000, depth: 1))
precondition(calibrated.chance(8000, depth: 2) == calibrated.probability(8000))
let before = fit.slope
fit.observe([3000,9000], accepted: 0, ms: .nan)
precondition(fit.slope == before)
print("Measured verification costs and acceptance calibration passed")
let source = (1...50).map(Int32.init)
var copy = FlashCopy(source)
copy.record(source.prefix(7), copied: nil)
precondition(copy.propose(remaining: 10, mtp: 4) == nil)
copy.record([8], copied: nil)
precondition(copy.propose(remaining: 4, mtp: 4) == nil)
precondition(copy.propose(remaining: 20, mtp: 4) == Array(source[8..<15]))
copy.record(source[8..<16], copied: 7)
precondition(copy.propose(remaining: 6, mtp: 4) == Array(source[16..<22]))
// Only the accepted token and target correction may advance the suffix.
copy.record([17, 99], copied: 6)
precondition(copy.accepted == 8 && copy.proposed == 13)
copy.record(source.prefix(8), copied: nil)
for _ in 0..<3 { precondition(copy.propose(remaining: 20, mtp: 4) == nil) }
precondition(copy.propose(remaining: 20, mtp: 4) == Array(source[8..<15]))
var stop = FlashCopy(Array(source.prefix(10)) + [248044] + source.suffix(20))
stop.record(source.prefix(8), copied: nil)
precondition(stop.propose(remaining: 40, mtp: 4) == nil)
var repeated = FlashCopy(source + [100] + source[2..<10] + [99,99,99,99,99,99,99])
repeated.record(source.prefix(10), copied: nil)
precondition(repeated.propose(remaining: 40, mtp: 4) == Array(source[10..<17]))
print("Copy matching, limits, partial rejection, cooldown and control boundary passed")

var history = FlashHistory(source)
history.record(source.prefix(15))
precondition(history.propose(limit: 7) == nil)
history.record([16])
precondition(history.propose(limit: 1) == nil)
precondition(history.propose(limit: 7) == Array(source[16..<23]))
history.record(source[16..<24], copied: 7)
precondition(history.propose(limit: 5) == Array(source[24..<29]))
history.record([25, 99], copied: 5)
precondition(history.attempts == 2 && history.accepted == 8 && history.proposed == 12)
history.record(source.prefix(16))
for _ in 0..<3 { precondition(history.propose(limit: 7) == nil) }
precondition(history.propose(limit: 7) == Array(source[16..<23]))
// A disagreeing target bonus invalidates the saved continuation.
history.record(source[16..<23] + [999], copied: 7)
precondition(history.propose(limit: 7) == nil)
var generated = FlashHistory([])
generated.record(source[...])
generated.record(source.prefix(16))
precondition(generated.propose(limit: 7) == Array(source[16..<23]))
var boundary = FlashHistory(Array(source.prefix(19)) + [248044] + source.suffix(20))
boundary.record(source.prefix(16))
precondition(boundary.propose(limit: 7) == nil)
var isolated = FlashHistory([])
isolated.record(source.prefix(16))
precondition(isolated.propose(limit: 7) == nil)
print("DFlash2 prompt and output history, continuation, rejection and isolation passed")

for cap in 2...6 {
    var d = FlashDepth(maximum: cap)
    d.observe(proposed: cap, accepted: 0)
    precondition(d.current == cap)
    d.observe(proposed: cap, accepted: cap)
    d.observe(proposed: cap, accepted: 0)
    precondition(d.current == cap)
    for _ in 0..<10 { d.observe(proposed: d.current, accepted: 0) }
    precondition(d.current == 2)
    d.observe(proposed: 1, accepted: 1)
    d.observe(proposed: 2, accepted: 2)
    precondition(d.current == 2)
    for _ in 0..<10 { d.observe(proposed: d.current, accepted: d.current) }
    precondition(d.current == cap)
}
print("Depth limits, hysteresis, backoff and recovery passed")
"""
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "main.swift"
    path.write_text(controller + checks)
    subprocess.run(["swift", "-module-cache-path", tmp, str(path)], check=True)
