"""User settings live outside the checkout. No secrets belong in profiles."""

import json
import os
import re
import tempfile
from pathlib import Path

HOME = Path(os.environ.get("BADGER_HOME", "~/.config/badger-inference")).expanduser()
PROFILES = HOME / "models.json"
EXAMPLES = Path(__file__).resolve().parents[1] / "examples/models.json"
ROOT = Path(os.environ.get("BADGER_MODELS", "~/.local/share/badger-inference/models")).expanduser().resolve()
OMLX_ROOT = (Path.home() / ".omlx/models").resolve()


FLASH_Q4 = "Jundot-Qwen3.8-Flash-Next-oQ4e-mtp"


LEGACY_ALIASES = {
    "flash-next": FLASH_Q4,
    "qwen-coder": "NexVeridian-Qwen3-Coder-Next-8bit",
    "muse-spark": "staccs-Muse-Spark-Open-816B-A42B-lecore-mlx",
}


def resolve_alias(name, available):
    if isinstance(name, str) and name not in available:
        target = LEGACY_ALIASES.get(name)
        if target and target in available:
            return target
    return name


def libraries():
    return (ROOT,) if os.getenv("BADGER_INCLUDE_OMLX") == "0" else (ROOT, OMLX_ROOT)


def save(path, obj):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(obj, f, indent=2)
        f.write("\n")
    os.replace(f.name, path)


def validate_id(alias):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", alias):
        raise ValueError("Use a short model ID with letters, digits, dash, dot or underscore")
    return alias


def profiles():
    data = json.loads((PROFILES if PROFILES.exists() else EXAMPLES).read_text())
    if not PROFILES.exists():
        data = {k: p for k, p in data.items()
                if path_of(p).is_dir() and any(path_of(p).is_relative_to(r) for r in libraries())}
    return validate_profiles(data)


MODES = ("auto", "resident", "hybrid")


def validate_profiles(data):
    ports = set()
    for alias, p in data.items():
        validate_id(alias)
        if p.get("mode", "auto") not in MODES:
            raise ValueError(f"Invalid mode in {alias}, expected one of {MODES}")
        for key, lo, hi in [
            ("port", 1024, 65535),
            ("ram_gb", 4, 4096),
            ("input", 1, 1048576),
            ("output", 1, 131072),
            ("batch", 1, 20480),
        ]:
            if type(p.get(key)) is not int or not lo <= p[key] <= hi:
                raise ValueError(f"Invalid {key} in {alias}, expected {lo}..{hi}")
        if p["port"] in ports:
            raise ValueError("Use a distinct port for each model")
        ports.add(p["port"])
    return data


def path_of(p):
    return Path(p["path"]).expanduser().resolve()


def config(path):
    return json.loads((path / "config.json").read_text())


def discover(root=None):
    seen = set()
    if root is None:
        for library in libraries():
            for path in discover(library):
                real = path.resolve()
                if real not in seen:
                    seen.add(real)
                    yield path
        return
    for folder, dirs, files in os.walk(root, followlinks=True):
        real = Path(folder).resolve()
        if real in seen:
            dirs.clear()
            continue
        seen.add(real)
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        if "config.json" in files or any(f.endswith(".safetensors") for f in files):
            dirs.clear()
            yield Path(folder)


def resolve(value):
    data = profiles()
    value = resolve_alias(value, data)
    if value in data:
        return path_of(data[value])
    p = Path(value).expanduser()
    if p.is_dir():
        return p.resolve()
    hits = [d for d in discover() if d.name == value]
    if len(hits) != 1:
        raise ValueError("Use an exact model ID or full directory path")
    return hits[0]
