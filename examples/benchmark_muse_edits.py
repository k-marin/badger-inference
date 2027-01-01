"""Measure changing small edits with a common source prefix on a local Muse server."""
import argparse
import json
import os
from pathlib import Path

from benchmark_stream import stream
from tokenizers import Tokenizer

CASES = {
    "filtered": """def collect(values):
    result = []
    for value in values:
        if value >= 0:
            result.append(value * 2)
    return result""",
    "loop": """def scale(values):
    answer = []
    for value in values:
        answer.append(value * 2)
    return answer""",
    "aggregate": """def scale(values):
    valid = [v for v in values if v >= 0]
    return sum(valid) * 2""",
    "sum": """def total(numbers):
    return sum(number for number in numbers if number > 0) * 2""",
    "compact": """def scale(values):
    return [value * 2 for value in values if value >= 0]""",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, default="filtered")
    args = parser.parse_args()
    source = CASES[args.case]
    alias = "staccs-Muse-Spark-Open-816B-A42B-lecore-mlx"
    base = Path(os.environ.get("BADGER_HOME", "~/.config/badger-inference")).expanduser()
    profile = json.loads((base / "models.json").read_text())[alias]
    tok = Tokenizer.from_file(str(Path(profile["path"]).expanduser() / "tokenizer.json"))
    key = (base / (alias + ".key")).read_text().strip()
    prefix = ("Return only the complete Python function below with the requested change, "
              "no Markdown.\n" + source + "\nChange only the multiplier from 2 to ")
    rows = []
    for k in range(3, 9):
        text, row = stream(alias, profile, key, tok, prefix + str(k) + ".", 80)
        correct = text.strip() == source.replace("* 2", f"* {k}")
        print(json.dumps(dict(case=args.case, multiplier=k, correct=correct, **row)), flush=True)
        if not correct or row["reason"] != "stop":
            raise ValueError(f"Incorrect or incomplete edit {k}: {text!r}")
        rows.append(row)
    for label, sample in (("all", rows), ("warm", rows[1:])):
        rate = sum(r["after_first"] for r in sample) / sum(r["stream_seconds"] for r in sample)
        total = sum(r["visible"] for r in sample) / sum(r["elapsed"] for r in sample)
        print(json.dumps(dict(sample=label, pooled=rate, end_to_end=total)))


if __name__ == "__main__":
    main()
