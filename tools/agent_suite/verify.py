"""Shared offline checks for the coding suite. Run generated code only in a trusted test environment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
PROMPTS = HERE.parents[1] / "docs/agent-cases"
CASES = {
    "swift-cache": ("Cache.swift",),
    "js-pool": ("pool.mjs",),
    "python-ledger": ("ledger.py", "report.py"),
    "sql-retention": ("retention.sql",),
}


def casespec(case):
    fixture = HERE / "fixtures" / case
    files = {p.name: p.read_bytes() for p in fixture.glob("*") if p.is_file()}
    prompt = (PROMPTS / (case + ".txt")).read_bytes()
    checks = [Path(__file__), *sorted(HERE.glob("check-*"))]
    digest = hashlib.sha256()
    for name, data in [*sorted(files.items()), *((p.name, p.read_bytes()) for p in checks)]:
        digest.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
    return files, dict(case=case, prompt_sha256=hashlib.sha256(prompt).hexdigest(),
                       suite_sha256=digest.hexdigest())


def run(folder, args, marker=None):
    p = subprocess.run(args, cwd=folder, capture_output=True, text=True, timeout=60,
                       env=dict(os.environ, PWD=str(folder)))
    if p.returncode or (marker and p.stdout.strip() != marker):
        raise ValueError((p.stderr or p.stdout or f"exit {p.returncode}")[:750])
    return p.stdout.strip()


def check_sql(folder):
    query = (folder / "retention.sql").read_text()
    db = sqlite3.connect(":memory:")
    db.executescript((folder / "schema.sql").read_text())
    db.executemany("INSERT INTO accounts VALUES (?, ?, ?)", [
        (1, "2023-12-31 23:59:59", 0), (2, "2024-01-01 00:00:00", 0),
        (3, "2024-01-31 23:59:59", 0), (4, "2024-01-10 00:00:00", 0),
        (5, "2024-01-15 00:00:00", 1), (6, "2024-02-29 12:00:00", 0),
        (7, "2024-04-01 00:00:00", 0), (8, "2023-09-01 00:00:00", 1)])
    db.executemany("INSERT INTO events(account_id, occurred_at, kind) VALUES (?,?,?)", [
        (1, "2024-01-01 00:00:00", "active"), (2, "2024-02-29 23:59:59", "active"),
        (2, "2024-02-29 23:59:59", "active"), (3, "2024-03-01 00:00:00", "active"),
        (4, "2024-02-01 00:00:00", "inactive"), (4, "2024-01-30 00:00:00", "active"),
        (5, "2024-02-01 00:00:00", "active"), (99, "2024-02-01 00:00:00", "active"),
        (7, "2024-05-01 00:00:00", "active")])
    db.execute("PRAGMA query_only=ON")
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
    db.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY)
    deadline = time.monotonic() + 5
    db.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
    rows = [("2023-12", 1, 1, 100), ("2024-01", 3, 1, 33.33),
            ("2024-02", 1, 0, 0), ("2024-04", 1, 1, 100)]
    for date, count in [("2024-01-01", 0), ("2024-02-01", 1), ("2024-03-01", 2),
                        ("2024-04-01", 3), ("2024-06-01", 4)]:
        cursor = db.execute(query, {"as_of": date})
        if [c[0] for c in cursor.description or []] != ["cohort", "signups", "retained", "retention_pct"]:
            raise ValueError("wrong result columns")
        actual = cursor.fetchmany(6)
        if actual != rows[:count] or any(type(r[i]) is not int for r in actual for i in (1, 2)):
            raise ValueError(f"cohort mismatch for {date}: {actual!r}")


def check(case, root):
    fixture, _ = casespec(case)
    names = set(fixture) | set(CASES[case])
    if {p.name for p in root.iterdir() if p.name not in {".git", ".DS_Store", "__pycache__"}} != names:
        raise ValueError("expected only " + ", ".join(sorted(names)))
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)
        for name in names:
            src = root / name
            if src.is_symlink() or not src.is_file():
                raise ValueError("expected a regular file: " + name)
            if name not in CASES[case] and src.read_bytes() != fixture[name]:
                raise ValueError("protected fixture changed: " + name)
            shutil.copyfile(src, target / name)
        if case == "swift-cache":
            shutil.copyfile(HERE / "check-cache.swift", target / "main.swift")
            run(target, ["swiftc", "Cache.swift", "Consumer.swift", "main.swift", "-o", "check"])
            run(target, ["./check"], "CACHE_OK")
        elif case == "js-pool":
            shutil.copyfile(HERE / "check-pool.mjs", target / "check.mjs")
            run(target, ["node", "--unhandled-rejections=strict", "check.mjs"], "POOL_OK")
        elif case == "python-ledger":
            shutil.copyfile(HERE / "check-ledger.py", target / "check.py")
            run(target, [sys.executable, "-B", "check.py"], "LEDGER_OK")
        else:
            check_sql(target)


def preflight():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        versions = dict(python=sys.version.split()[0], sqlite=sqlite3.sqlite_version,
                        node=run(p, ["node", "--version"]), swift=run(p, ["swiftc", "--version"]))
        (p / "main.swift").write_text('print("ready")')
        run(p, ["swiftc", "main.swift", "-o", "ready"])
        run(p, ["./ready"], "ready")
        print(json.dumps(dict(versions=versions, cases=[casespec(c)[1] for c in CASES])))


def prepare(case, parent):
    """Keep verifier links outside the editable workspace, even for empty tasks."""
    folder = Path(tempfile.mkdtemp(prefix="agent-", dir=parent))
    subscription = case == "subscription"
    verifier = HERE.parent / "pricing/verify.cjs" if subscription else HERE / "verify.py"
    link = folder / "tools" / verifier.parent.name / verifier.name
    link.parent.mkdir(parents=True)
    link.symlink_to(verifier.resolve(strict=True))
    root = folder / ("pricing-page" if subscription else case)
    root.mkdir()
    if not subscription:
        for name, data in casespec(case)[0].items():
            (root / name).write_bytes(data)
    return root


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--preflight", action="store_true")
    group.add_argument("--prepare", choices=[*CASES, "subscription"])
    group.add_argument("--retry", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        preflight()
        return 0
    if args.prepare:
        print(prepare(args.prepare, Path.cwd()))
        return 0
    root = Path.cwd()
    case = root.name
    if case not in CASES:
        raise ValueError("use the directory printed by --prepare")
    _, record = casespec(case)
    reports = root.parent
    n = len(list(reports.glob("round-*.json")))
    if bool(n) != args.retry or n > 2:
        raise ValueError("fresh workspace required or invalid retry")
    digest = hashlib.sha256()
    for name in sorted(CASES[case]):
        file = root / name
        if not file.is_symlink() and file.is_file():
            digest.update(name.encode() + hashlib.sha256(file.read_bytes()).digest())
    if n:
        previous = json.loads((reports / f"round-{n-1}.json").read_text())
        if (previous["result"] != "FAIL" or previous["output"] == digest.hexdigest()
                or any(previous[k] != v for k, v in record.items())):
            raise ValueError("retry requires a failed run, unchanged suite and repaired files")
    record.update(output=digest.hexdigest(), started=time.time(), round=n, root=str(root))
    try:
        check(case, root)
        record.update(result="PASS")
    except (ValueError, sqlite3.Error, subprocess.TimeoutExpired) as error:
        record.update(result="FAIL", reason=str(error)[:800])
    record.update(finished=time.time())
    path = reports / f"round-{n}.json"
    with path.open("x") as f:
        json.dump(record, f, indent=2)
    print(record["result"], record.get("reason", ""), path)
    return int(record["result"] != "PASS")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        print("BLOCKED", exc)
        sys.exit(2)
