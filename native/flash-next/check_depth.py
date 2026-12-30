"""Run the actual Swift depth and prompt-copy controllers independently of the model on macOS."""
from pathlib import Path
import subprocess
import tempfile


source = Path(__file__).with_name("main.swift").read_text()
controller = source[source.index("struct FlashDepth"):source.index("private let adaptive =")]
controller += source[source.index("struct FlashCopy"):source.index("private let copyEnabled")]
checks = """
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
