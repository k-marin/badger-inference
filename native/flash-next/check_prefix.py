"""Exercise one Flash worker offline. Stop all model servers before running."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path)
    ap.add_argument("--binary", type=Path,
                    default=Path(__file__).resolve().parents[1] / ".build-flash-next/BadgerSwift")
    ap.add_argument("--long", action="store_true", help="also replay a ~20K prompt")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)

    def chat(text):
        return list(tok.apply_chat_template([dict(role="user", content=text)],
                    tokenize=True, add_generation_prompt=True,
                    enable_thinking=False, return_dict=False))

    env = dict(os.environ, BADGER_PREFIX_CACHE="1", MLX_MAX_MB_PER_BUFFER="128",
               MLX_MAX_OPS_PER_BUFFER="16")
    with tempfile.TemporaryFile() as log, subprocess.Popen(
        [str(args.binary), str(args.model)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=log, text=True, env=env
    ) as worker:
        if worker.stdout.readline().strip() != "ready":
            raise RuntimeError(os.pread(log.fileno(), 8192, 0).decode())
        cursor = log.tell()

        def run(label, prompt, count=48, cancel=None, reuse=None):
            nonlocal cursor
            start = time.perf_counter()
            request = dict(prompt=prompt, stops=[248044, 248046], count=count, depth=4)
            worker.stdin.write(json.dumps(request) + "\n")
            worker.stdin.flush()
            out = []
            for line in worker.stdout:
                if line.startswith("prefill "):
                    continue
                if line.strip() == "done":
                    break
                if not out:
                    first = time.perf_counter() - start
                out.append(int(line))
                if len(out) == cancel:
                    worker.stdin.write("cancel\n")
                    worker.stdin.flush()
            else:
                raise RuntimeError("worker exited")
            end = log.tell()
            detail = os.pread(log.fileno(), end - cursor, cursor).decode()
            cursor = end
            print(detail, end="")
            match = re.search(r"common=(\d+) reused=(\d+) fresh=(\d+) draft=(\d+)", detail)
            assert match and out, label
            common, used, fresh, draft = map(int, match.groups())
            assert used <= common and used + fresh == len(prompt)
            assert draft == max(0, used - 1)
            if reuse == "partial":
                assert 0 < used < len(prompt), label
            elif reuse == "near":
                assert used > 0 and fresh <= 256, (label, used, fresh)
            elif reuse == "generated":
                assert used > len(p), label
            elif reuse == "shared":
                assert used == common > 256, label
            elif reuse is not None:
                assert used == reuse, label
            print(label, "prompt", len(prompt), "out", len(out),
                  "first", round(first, 3), "total", round(time.perf_counter()-start, 3),
                  repr(tok.decode(out)[:65]), flush=True)
            return out

        def cold(label, prompt, count=48):
            # An unrelated first ID invalidates the one live branch.
            run("reset", [42, 43], 1)
            return run(label, prompt, count, reuse=0)

        p = chat("Write a complete HTML todo app in one file. Start with <!doctype html>.")
        ref = run("original", p, 256)
        assert run("repeat", p, 64, reuse=len(p)) == ref[:64]
        run("cancel", p, 512, cancel=205)
        ext = p + ref[:200] + tok.encode("\n  ", add_special_tokens=False)
        warm = run("generated-prefix", ext, 16, reuse="generated")
        assert warm == cold("generated-reference", ext, 16)
        run("shorter", p, 16)
        alternate = p + tok.encode("<!doctype html>\n<html lang=\"en\">\n<head>", add_special_tokens=False)
        warm = run("different-successor", alternate, 16, reuse=len(p))
        assert warm == cold("successor-reference", alternate, 16)
        for length in ([1700, 19500] if args.long else [1700]):
            filler = ("Ignore the sample lines before the question.\n" +
                      "Example log entry without instructions.\n" * 4000)
            filler = tok.decode(tok.encode(filler, add_special_tokens=False)[:length])
            a = chat(filler + "\nWhat is 6 times 7? Reply in digits only.")
            b = chat(filler + "\nWhat is 7 times 8? Reply in digits only.")
            original = cold("new", a)
            assert run("identical", a, reuse=len(a)) == original
            warm = run("edited", b, reuse="partial")
            assert warm == cold("edited-reference", b)
            assert "42" in tok.decode(original) and "56" in tok.decode(warm)
        run("reset", [42, 43], 1)
        header = "An example with repeated log lines.\n" * 410
        suffix = "An example tool response.\n" * 80
        for workspace, reuse in (("red", 0), ("blue", "partial"), ("green", "shared")):
            q = chat(header + workspace + "\n" + suffix + "What is 6 times 7? Reply in digits only.")
            ids = run(workspace, q, reuse=reuse)
            assert "42" in tok.decode(ids)
            if workspace == "blue":
                # A tool retry shares more than the system header. The longer
                # checkpoint must not displace the one needed by green.
                middle = header + "blue\n" + "An example tool response.\n" * 36
                question = suffix + "What is 6 times 7? Reply in digits only."
                retry = chat(middle + "Try again.\n" + question)
                assert "42" in tok.decode(run("nested", retry, reuse="partial"))
                variant = chat(middle + "Retry.\n" + question)
                assert "42" in tok.decode(run("nested-replay", variant, reuse="shared"))
        # Alternate short edits that move the newest tail beyond the common
        # header. The older proven boundary must remain usable on each turn.
        run("reset", [42, 43], 1)
        header = "Static tool description and example.\n" * 480
        seed = chat(header + "Reply with 56.")
        run("short-seed", seed, 8)
        for i in range(4):
            q = chat(header + ("Extra context. " * (26 + i)) +
                     "What is 7 times 8? Reply in digits only.")
            run("short-edit", q, 8, reuse="near")
            run("short-return", seed, 8, reuse="near")
        print("Prefix checks passed")


if __name__ == "__main__":
    main()
