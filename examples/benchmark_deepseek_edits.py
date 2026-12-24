"""Compare a greedy and a verified full-file edit on one running local V4.1 server."""
import argparse
import json
import os
from pathlib import Path

from benchmark_stream import stream
from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("alias")
    parser.add_argument("source", type=Path, help="HTML with <title>Todo</title> and <h1>Todo</h1>")
    parser.add_argument("--depth", type=int, default=15, choices=range(1, 16))
    parser.add_argument("--reverse", action="store_true", help="measure verified first")
    args = parser.parse_args()
    source = args.source.read_text()
    if not all(tag in source for tag in ("<title>Todo</title>", "<h1>Todo</h1>")):
        parser.error("Expected the title and main heading to be Todo")
    expected = source.replace("<title>Todo</title>", "<title>Daily Tasks</title>", 1)
    expected = expected.replace("<h1>Todo</h1>", "<h1>Daily Tasks</h1>", 1)
    prompt = ("Edit this HTML file. Change the title and the main heading from Todo to Daily Tasks. "
              "Leave all other lines untouched. Return the complete updated HTML and nothing else, "
              "without Markdown fences.\n\n" + source)
    home = Path(os.environ.get("BADGER_HOME", "~/.config/badger-inference")).expanduser()
    profile = json.loads((home / "models.json").read_text())[args.alias]
    tok = Tokenizer.from_file(str(Path(profile["path"]).expanduser() / "tokenizer.json"))
    limit = len(tok.encode(expected, add_special_tokens=False).ids) + 64
    key = (home / (args.alias + ".key")).read_text().strip()
    results = {}
    for depth in ([args.depth, 0] if args.reverse else [0, args.depth]):
        text, row = stream(args.alias, profile, key, tok, prompt, limit, lookup=depth)
        correct = text.strip() == expected.strip() and row["reason"] == "stop"
        results[depth] = text
        print(json.dumps(dict(depth=depth, correct=correct, **row)), flush=True)
        if not correct:
            raise ValueError("The model changed additional code or failed to complete the edit")
    if results[0] != results[args.depth]:
        raise ValueError("The two answers differ, including surrounding whitespace")
    print("Both answers match exactly.")


if __name__ == "__main__":
    main()
