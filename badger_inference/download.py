"""Explicit network operation. Never import Python from model repositories."""
import re
import tempfile
from pathlib import Path

from .config import ROOT


def download(repo, revision=None):
    parts = repo.split("/")
    if len(parts) != 2 or not all(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", p)
                                  and not p.endswith(".") and ".." not in p for p in parts):
        raise ValueError("Expected publisher/model")
    from huggingface_hub import snapshot_download

    publisher = ROOT / parts[0]
    if publisher.is_symlink():
        raise ValueError("Publisher directory must not be a symlink")
    publisher.mkdir(parents=True, exist_ok=True)
    target = publisher / parts[1]
    if target.exists() or target.is_symlink():
        raise ValueError(f"Destination already exists. Use ./badger auto-add {target}")
    with tempfile.TemporaryDirectory(dir=publisher, prefix=".fetch-") as temp:
        folder = Path(temp) / "snapshot"
        try:
            snapshot_download(repo_id=repo, revision=revision, local_dir=folder,
                              allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.model",
                                              "*.txt", "*.tiktoken", "*.vocab", "*.bpe", "*.md"])
        except Exception as exc:
            raise RuntimeError(f"Download failed for {repo} ({type(exc).__name__}). Check access, revision and disk space.") from exc
        if not (folder / "config.json").is_file() or not any(folder.glob("*.safetensors")):
            raise ValueError("Expected config.json and safetensors at the repository root")
        folder.rename(target)
    return target
