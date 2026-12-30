import contextlib
import io
import json
import subprocess
import sys
from pathlib import Path


def require(condition, label):
    if not condition:
        raise AssertionError(label)


def run(text, file=False, invalid=None, expected=None):
    if file:
        Path("data file.csv").write_text(text)
    p = subprocess.run([sys.executable, "-B", "report.py", "data file.csv" if file else "-"],
                       input="" if file else text, capture_output=True, text=True, timeout=5)
    if invalid:
        import re
        require(p.returncode == 2 and not p.stdout and
                re.search(rf"\b{invalid}\b", p.stderr), f"error on record {invalid}: {p.stderr[:150]}")
    else:
        require(p.returncode == 0 and p.stdout.endswith("\n") and p.stdout.count("\n") == 1,
                f"CLI output or exit code: {p.stderr[:150]}")
        check(json.loads(p.stdout), expected)


def check(actual, expected):
    require(actual == expected, f"unexpected totals {str(actual)[:180]}")
    require(all(type(row[k]) is int for row in actual for k in ("total_cents", "count")), "integer fields")


out = io.StringIO()
with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
    import ledger
    import report
require(not out.getvalue(), "imports must be silent")
header = "id,date,currency,amount\n"
rows = ["a,2024-02-29,usd,1", " a ,2024-02-29, USD ,+1.00", "A,2024-02-01,USD,-1.0",
        "b,2024-02-01,EUR,0.09", "c,2023-12-31,GBP,9007199254740993.01"]
expected = [dict(month=m, currency=c, total_cents=v, count=n) for m, c, v, n in [
    ("2023-12", "GBP", 900719925474099301, 1), ("2024-02", "EUR", 9, 1), ("2024-02", "USD", 0, 2)]]
run(header, expected=[])
run(header + "\n".join(rows), expected=expected)
run('date,memo,amount,currency,id\n2024-02-01,"foo,bar",0.09,EUR,b\n', file=True, expected=expected[1:2])
def records(lines):
    return (dict(zip(header.strip().split(","), line.split(","))) for line in lines)
check(ledger.summarize(records(rows)), expected)
run("id,date,amount\n", invalid=1)
for bad in ["a,2024-02-29,USD,2", "d,2023-02-29,EUR,1", "d,2024-2-01,EUR,1",
            " ,2024-01-01,EUR,2", "a,2024-02-29,GBP,1", "b,2024-01-10,éur,1",
            "x,2024-01-01,USD,0.001", "x,2024-01-01,USD,1e2"]:
    run(header + rows[0] + "\n" + bad, invalid=3)
    try:
        ledger.summarize(records([rows[0], bad]))
    except ValueError:
        continue
    raise AssertionError(f"API accepted {bad}")
print("LEDGER_OK")
