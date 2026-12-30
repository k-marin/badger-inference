"""Independent local credentials and reversible VS Code registration."""

import json
import os
import secrets
import tempfile
from pathlib import Path

from .config import HOME, save

CODE = Path.home() / "Library/Application Support/Code/User/chatLanguageModels.json"


def token(alias):
    path = HOME / (alias + ".key")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not path.exists():
        with open(path, "x", opener=lambda p, flags: os.open(p, flags, 0o600)) as f:
            f.write(secrets.token_hex(32))
    value = path.read_text().strip()
    if len(value) < 32:
        raise ValueError("Invalid Badger key file")
    return value


def register(alias, p, tools, remove=False, dry=False, path=CODE, *, family=None):
    if path.is_symlink():
        raise ValueError("Refusing to replace a symlink")
    original = path.read_bytes() if path.exists() else None
    groups = json.loads(original) if original is not None else []
    if not isinstance(groups, list):
        raise ValueError("Expected VS Code JSON array")
    label = "Badger / " + alias
    matches = [g for g in groups if g.get("name") == label]
    if len(matches) > 1:
        raise ValueError("Duplicate provider name")
    if matches:
        old = matches[0]
        if old.get("vendor") != "customendpoint" or [m["id"] for m in old["models"]] != [alias]:
            raise ValueError("Existing provider name belongs to a different configuration")
    if remove:
        if not matches:
            return "Already absent"
        groups.remove(matches[0])
    else:
        key = "preview" if dry else token(alias)
        max_input = p["input"]
        if family == "qwen4_exp":
            from .adapters.flash_next import editor_input

            max_input = editor_input(max_input, p["output"])
        entry = dict(
            id=alias,
            name=alias + " (Badger)",
            url=f"http://127.0.0.1:{p['port']}/v1/chat/completions",
            vision=False,
            toolCalling=tools,
            streaming=True,
            maxInputTokens=max_input,
            maxOutputTokens=p["output"],
            requestHeaders={"X-Badger-Key": key},
        )
        new = dict(
            name=label,
            vendor="customendpoint",
            apiType="chat-completions",
            apiKey=key,
            models=[entry],
        )
        if matches:
            if matches[0] == new:
                return "Already registered"
            groups[groups.index(matches[0])] = new
        else:
            groups.append(new)
    action = ("Remove " if remove else "Register ") + label
    if dry:
        return "Preview only: " + action
    if original is not None:
        folder = HOME / "backups"
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=folder, suffix=".json", delete=False) as f:
            f.write(original)
            print("Backup", f.name)
    if (path.read_bytes() if path.exists() else None) != original:
        raise ValueError("VS Code settings changed. Retry.")
    save(path, groups)
    if json.loads(path.read_text()) != groups:
        raise ValueError("Verification failed")
    return action
