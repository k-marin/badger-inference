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
    ap.add_argument("--retry-only", action="store_true", help="compare system and suffix retry placement")
    ap.add_argument("--cold-input", type=Path, help="replay a UTF-8 file without prompt cache reuse")
    ap.add_argument("--idle", type=int, default=0, help="seconds to idle before the cold request")
    args = ap.parse_args()
    if args.idle < 0 or (args.idle and not args.cold_input) or (args.cold_input and (args.long or args.retry_only)):
        ap.error("use --idle with --cold-input alone")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)

    def chat(text):
        return list(tok.apply_chat_template([dict(role="user", content=text)],
                    tokenize=True, add_generation_prompt=True,
                    enable_thinking=False, return_dict=False))

    env = dict(os.environ, BADGER_PREFIX_CACHE="1", MLX_MAX_MB_PER_BUFFER="128",
               MLX_MAX_OPS_PER_BUFFER="16")
    if args.cold_input:
        prompt = chat(args.cold_input.read_text(encoding="utf-8") + "\n\nSummarize the text in one sentence.")
        if not 1 <= len(prompt) <= 131072 - 16:
            ap.error("cold input must contain 1 to 131056 tokens")
        env.update(BADGER_PROFILE="1", BADGER_FLASH_FAST="0", BADGER_FLASH_DISK_PREFIX="0")
    if args.retry_only:
        env["BADGER_FLASH_DISK_PREFIX"] = "0"
    with tempfile.TemporaryFile() as log, subprocess.Popen(
        [str(args.binary), str(args.model)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=log, text=True, env=env
    ) as worker:
        if worker.stdout.readline().strip() != "ready":
            raise RuntimeError(os.pread(log.fileno(), 8192, 0).decode())
        cursor = log.tell()

        def run(label, prompt, count=48, cancel=None, reuse=None, allow_eos=False, agent=False, minimum=0):
            nonlocal cursor
            start = time.perf_counter()
            request = dict(prompt=prompt, stops=[248044, 248046], count=count, depth=4, agent=agent)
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
            assert match and (out or allow_eos), label
            common, used, fresh, draft = map(int, match.groups())
            assert used >= minimum, (label, used, minimum)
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
                  "first", round(first, 3) if out else "EOS", "total", round(time.perf_counter()-start, 3),
                  repr(tok.decode(out)[:65]), flush=True)
            return out

        def cold(label, prompt, count=48):
            # An unrelated first ID invalidates the one live branch.
            run("reset", [42, 43], 1)
            return run(label, prompt, count, reuse=0)

        if args.cold_input:
            time.sleep(args.idle)
            output = run("cold", prompt, count=16, reuse=0, agent=True)
            print("Continuation IDs", output)
            return

        if args.retry_only:
            from badger_inference.adapters import qwen

            # Use the same feedback text at each position. Only the suffix
            # trial uses the actual revised adapter retry template.
            class Capture:
                def apply_chat_template(self, messages, **kwargs):
                    self.messages = messages
                    self.options = kwargs
                    return tok.apply_chat_template(messages, **kwargs)

            spec = dict(name="view", parameters=dict(type="object", required=["path"],
                        properties=dict(path=dict(type="string"))))
            body = dict(tools=[dict(type="function", function=spec)], messages=[
                dict(role="user", content="Read the log and reply with its last number only."),
                dict(role="assistant", tool_calls=[dict(id="one", function=dict(
                    name="view", arguments=dict(path="log")))]),
                dict(role="tool", tool_call_id="one", content="sample " * 18000 + "42"),
            ])
            capture = Capture()
            base = qwen.prepare(capture, body, flash=True, compact=True)[0]
            suffix = qwen.prepare(capture, body, flash=True, compact=True, retry=True)[0]
            header = capture.messages[:-1]
            header[0]["content"] += "\n\n" + capture.messages[-1]["content"]
            control = list(tok.apply_chat_template(header, **capture.options))
            cold("prime-header", base, 8)
            run("header-retry", control, 8)
            cold("prime-suffix", base, 8)
            warm = run("suffix-retry", suffix, 8, reuse="partial")
            assert warm == cold("suffix-reference", suffix, 8)
            print("Retry prefix checks passed")
            return

        if os.environ.get("BADGER_FLASH_COPY") == "1":
            source = "".join(
                f"def scale_{i}(value: int) -> int:\n    return value * {i} + {i + 1}\n\n"
                for i in range(1, 24)
            )
            p = chat("Change only scale_5 to add 900 instead of 6. Return all the source code "
                     "starting with the first def, without Markdown or explanations.\n\n" + source)
            edited = run("copy-edit", p, 256)
            text = tok.decode(edited)
            assert " * 5 + 900" in text and source.replace(" * 5 + 6", " * 5 + 900").startswith(text)
            assert run("copy-replay", p, 256, reuse=len(p)) == edited
            run("copy-cancel", p, 512, cancel=214)
            ext = p + edited[:211]
            warm = run("after-copy-cancel", ext, 16, reuse="generated")
            assert warm == edited[211:227] == cold("copy-reference", ext, 16)
            # The inserted comment can produce immediate EOS. Compare that
            # decision against a cold request too, without requiring content.
            variant = ext + tok.encode("\n# comment", add_special_tokens=False)
            warm = run("copy-comment", variant, 16, reuse=len(ext), allow_eos=True)
            run("reset", [42, 43], 1)
            assert warm == run("comment-reference", variant, 16, reuse=0, allow_eos=True)

        p = chat("Write a complete HTML todo app in one file. Start with <!doctype html>.")
        ref = run("original", p, 256)
        assert run("repeat", p, 64, reuse=len(p)) == ref[:64]
        # A short agent turn may be reserialized just before the newest
        # snapshot. Both the newest and preceding point must be reusable.
        for length, minimum in ((150, 128), (95, 64)):
            extension = p + ref[:length]
            run("ordinary-seed", p, 165)
            reference = run("ordinary-extension", extension, 12, reuse=len(p))
            assert run("agent-seed", p, 165, agent=True) == ref[:165]
            warm = run("agent-extension", extension, 12, agent=True, minimum=len(p) + minimum)
            assert warm == reference
            assert warm == ref[length:length+12] == cold("agent-reference", extension, 12)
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
