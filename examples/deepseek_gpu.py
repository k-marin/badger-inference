"""Sample the system-wide AGX counter or summarize a Badger benchmark leg."""
import argparse
import json
from pathlib import Path
import re
import statistics
import subprocess
import time


def watch(path):
    with path.open("x") as output:
        while True:
            raw = subprocess.check_output(["ioreg", "-r", "-c", "AGXAccelerator", "-d", "1"])
            value = re.search(rb'"Device Utilization %"=(\d+)', raw)
            if not value:
                raise SystemExit("AGX Device Utilization % unavailable")
            print(time.time(), int(value[1]), file=output, flush=True)
            time.sleep(.49)


def window(samples, request):
    # Keep a one-second guard at either end of the first main decode.
    start = request["at"] + request["ttft"]
    end = start + request["decode"]
    values = [v for t, v in samples if start + 1 < t < end - 1]
    mean = round(statistics.mean(values), 2) if len(values) >= 9 else None
    return dict(samples=len(values), system_gpu_busy_percent=mean)


def report(path, root):
    samples = []
    for line in path.read_text().splitlines():
        stamp, value = map(float, line.split())
        if not 0 <= value <= 100:
            raise ValueError("Expected GPU utilization between 0 and 100")
        samples.append((stamp, value))
    legs = sorted((root / "badger").glob("*/samples.json"))
    if not legs:
        raise SystemExit("No Badger sample files under the requested suite root")
    for file in legs:
        # The standard OpenCode suite has ~10k main inputs and <2k title inputs.
        calls = json.loads(file.read_text())
        main = next((r for r in calls if r["inputs"] > 2048), None)
        if not main or main.get("failed") or main.get("ttft") is None:
            print(json.dumps(dict(case=file.parent.name, warning="Missing first main timing")))
            continue
        print(json.dumps(dict(case=file.parent.name, **window(samples, main))))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("samples", type=Path)
    cli.add_argument("--report", type=Path, metavar="SUITE_ROOT")
    args = cli.parse_args()
    if args.report:
        report(args.samples, args.report)
    else:
        try:
            watch(args.samples)
        except KeyboardInterrupt:
            pass
