"""User settings live outside the checkout. No secrets belong in profiles."""

import json
import os
import re
import tempfile
from pathlib import Path

HOME = Path(os.environ.get("BADGER_HOME", "~/.config/badger-inference")).expanduser()
PROFILES = HOME / "models.json"
EXAMPLES = Path(__file__).resolve().parents[1] / "examples/models.json"
ROOT = Path.home() / ".omlx/models"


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


def discover(root=ROOT):
    seen = set()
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
    if value in profiles():
        return path_of(profiles()[value])
    p = Path(value).expanduser()
    if p.is_dir():
        return p.resolve()
    hits = [d for d in discover() if d.name == value]
    if len(hits) != 1:
        raise ValueError("Use an exact model ID or full directory path")
    return hits[0]
