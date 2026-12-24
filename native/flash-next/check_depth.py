"""Run the actual Swift depth controller independently of the model on macOS."""
from pathlib import Path
import subprocess
import tempfile


source = Path(__file__).with_name("main.swift").read_text()
controller = source[source.index("struct FlashDepth"):source.index("private let adaptive =")]
checks = """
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
