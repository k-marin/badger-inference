"""Measure local V4.1 prompt processing with two different prompt prefixes."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from benchmark_stream import stream
from tokenizers import Tokenizer


def prompts(tok, source):
    javascript = "".join(
        f"export function item{j}(x) {{ const value = x * {j+1}; return value + {j%19}; }}\n"
        for j in range(1200)
    )
    code = "".join(
        f"## Source file {p.name}\n{p.read_text()}\n"
        for p in sorted(source.glob("*.py")) if not p.is_symlink()
    )
    for n, title, text in [
        (4096, "Below are sample JavaScript functions spread across many modules. "
               "The last line has a question.\n\n", javascript),
        (8192, "Document bundle for a local test. Use the final question only.\n", code),
    ]:
        ids = tok.encode(text, add_special_tokens=False).ids
        if len(ids) < n - 65:
            raise ValueError("Insufficient source for prompt")
        yield (title + tok.decode(ids[:n - 65]) + "\n\nWhat is 14 plus 28? Reply only with the "
               "number and the name of the capital of France separated by a space.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("alias")
    parser.add_argument("--source-dir", type=Path, help="fixed copy of Badger's Python sources",
                        default=Path(__file__).resolve().parents[1] / "badger_inference")
    args = parser.parse_args()
    base = Path(os.environ.get("BADGER_HOME", "~/.config/badger-inference")).expanduser()
    profile = json.loads((base / "models.json").read_text())[args.alias]
    status = base / (args.alias + ".status.json")
    key = (base / (args.alias + ".key")).read_text().strip()
    tok = Tokenizer.from_file(str(Path(profile["path"]).expanduser() / "tokenizer.json"))
    for prompt in prompts(tok, args.source_dir):
        before = json.loads(status.read_text())
        if before.get("mode") != "deepseek_v41" or before.get("phase") != "idle":
            raise SystemExit("Select an idle local V4.1 server")
        text, row = stream(args.alias, profile, key, tok, prompt, 10)
        after = json.loads(status.read_text())
        if after["pid"] != before["pid"] or text.strip() != "42 Paris":
            raise RuntimeError("Server changed or answer did not match the expected result")
        print(json.dumps(dict(prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                              first_seconds=row["ttft"], elapsed_seconds=row["elapsed"],
                              slots=after["cap"], reads=after["reads"] - before["reads"],
                              answer=text)), flush=True)


if __name__ == "__main__":
    main()
