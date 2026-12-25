"""Offline integration check. Requires the full Flash Next model and one free GPU."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--binary", type=Path, default=Path(__file__).resolve().parents[1]
                        / ".build-flash-next/BadgerSwift")
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)

    def prompt(length, question):
        sample = tok.decode(tok.encode("Sample text for context.\n" * 5000)[:length])
        text = sample + "\n" + question + " Reply with the number only."
        return list(tok.apply_chat_template([dict(role="user", content=text)], tokenize=True,
                    add_generation_prompt=True, enable_thinking=False, return_dict=False))

    def run(worker, ids):
        req = dict(prompt=ids, count=15, stops=[248044, 248046], depth=4)
        worker.stdin.write(json.dumps(req) + "\n")
        worker.stdin.flush()
        out = []
        for line in worker.stdout:
            if line.startswith("prefill "):
                continue
            if line.strip() == "done":
                return out
            out.append(int(line))
        raise RuntimeError("worker exited")

    a = prompt(14200, "What is 7 times 8?")
    b = prompt(14200, "What is 6 times 7?")
    c = prompt(12610, "What is 6 times 7?")
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, BADGER_FLASH_DISK_PREFIX="1", BADGER_PREFIX_CACHE="1",
                   BADGER_FLASH_FAST="0", BADGER_FLASH_PLE_SHARDS="0",
                   BADGER_PREFILL_STEP="2048", BADGER_FLASH_TEST_CACHE=tmp,
                   MLX_MAX_MB_PER_BUFFER="128", MLX_MAX_OPS_PER_BUFFER="16")
        env.pop("BADGER_FLASH_REPORT_LIMITS", None)
        state = Path(tmp) / "flash-next-v1/state.safetensors"
        log = Path(tmp) / "worker.log"
        for restart in (False, True):
            with log.open("w") as err, subprocess.Popen(
                [args.binary, args.model], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=err, text=True, env=env
            ) as worker:
                try:
                    assert worker.stdout.readline().strip() == "ready"
                    if not restart:
                        original = run(worker, a)
                        assert "56" in tok.decode(original)
                    else:
                        assert run(worker, a) == original
                        run(worker, [42, 43])
                        assert "42" in tok.decode(run(worker, b))
                        run(worker, [42, 43])
                        assert "42" in tok.decode(run(worker, c))
                        run(worker, [42, 43])
                        with state.open("r+b") as f:
                            f.truncate(4096)
                        assert run(worker, a) == original
                finally:
                    worker.stdin.close()
            text = log.read_text()
            print(text)
            assert worker.returncode == 0 and state.is_file()
            if restart:
                assert text.count("Flash disk restored") >= 3
                assert "Flash disk miss" in text
        print("Disk prefix checks passed")


if __name__ == "__main__":
    main()
