"""Build a deterministic macOS source distribution from the reviewed Git index."""
import gzip
import hashlib
import io
from pathlib import Path
import subprocess
import tarfile

VERSION = "0.1.0-alpha"
ROOT = Path(__file__).resolve().parents[1]
NAME = "badger-inference-" + VERSION
SUFFIXES = set(".md .swift .py .cpp .h .c .zsh .js .css .txt .json .metal .patch .toml "
               ".resolved .cjs .html .mjs .sql .ts .sh .mm .csv .yaml .yml .jsonl .lock".split())
PLAIN = {"LICENSE", "NOTICE", "badger", "install", "test", "native/bench", "native/build",
         "native/dflash/build", "native/flash-next/build", "native/muse/build"}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def build():
    entries = {}
    for entry in git("ls-files", "--stage", "-z").split(b"\0"):
        if not entry:
            continue
        meta, name = entry.decode().split("\t", 1)
        mode, blob, stage = meta.split()
        path = Path(name)
        if (mode not in ("100644", "100755") or stage != "0" or path.is_absolute()
                or ".." in path.parts or any(part in (".badger", ".venv", ".git", "node_modules")
                                             or part.startswith(".env") for part in path.parts)
                or (name not in PLAIN and name != "assets/badger.svg"
                    and path.name != ".gitignore" and path.suffix not in SUFFIXES)):
            raise SystemExit(f"Review unexpected index entry: {name}")
        entries[name] = (mode, blob)
    required = PLAIN | {"THIRD_PARTY.md", "README.md", "requirements-macos-arm64-py312.lock",
                        "badger_inference/adapters/tower.py", "CHANGELOG.md",
                        "requirements-bootstrap.lock", "licenses/Muse.md", "licenses/Muse-Usage.md"}
    if required - entries.keys():
        raise SystemExit(f"Missing from index: {sorted(required - entries.keys())}")
    buffer = io.BytesIO()
    with tarfile.open(mode="w", fileobj=buffer) as tar:
        for name, (mode, blob) in sorted(entries.items()):
            data = git("cat-file", "blob", blob)
            if len(data) > 2**20 or b"\0" in data:
                raise SystemExit(f"Review large or binary file: {name}")
            item = tarfile.TarInfo(f"{NAME}/{name}")
            item.mode = int(mode, 8) & 0o777
            item.size = len(data)
            tar.addfile(item, io.BytesIO(data))
    out = ROOT / "dist" / (NAME + ".tar.gz")
    out.parent.mkdir(exist_ok=True)
    payload = gzip.compress(buffer.getvalue(), compresslevel=9, mtime=0)
    out.write_bytes(payload)
    checksum = hashlib.sha256(payload).hexdigest()
    out.with_suffix(".gz.sha256").write_text(f"{checksum}  {out.name}\n")
    print(f"{out.name} | {len(entries)} files | SHA256 {checksum}")


if __name__ == "__main__":
    build()
