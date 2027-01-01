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


def _group(groups, alias):
    """Merge Badger's old one-model providers, preserving per-server headers and limits."""
    provider = dict(name="Badger", vendor="customendpoint", apiType="chat-completions",
                    apiKey="badger-local", models=[])
    rows = {}
    shared = False
    kept = []
    for group in groups:
        name = group.get("name", "")
        legacy = name.startswith("Badger / ")
        if not legacy and name != "Badger":
            kept.append(group)
            continue
        models = group.get("models", [])
        owned = (group.get("vendor") == "customendpoint"
                 and group.get("apiType") == "chat-completions"
                 and models and all(m.get("requestHeaders", {}).get("X-Badger-Key")
                                    and m.get("url", "").startswith("http://127.0.0.1:")
                                    for m in models))
        if legacy:
            owned = owned and len(models) == 1 and models[0]["id"] == name[len("Badger / "):]
        if not owned:
            if name in ("Badger", "Badger / " + alias):
                raise ValueError("Existing provider name belongs to a different configuration")
            kept.append(group)
            continue
        if not legacy:
            if shared:
                raise ValueError("Duplicate Badger provider")
            shared = True
            provider.update(group)
        if not rows:
            kept.append(provider)
        for model in models:
            if model["id"] in rows:
                raise ValueError("Duplicate Badger model ID")
            rows[model["id"]] = model
    if not rows:
        kept.append(provider)
    return kept, provider, rows


def register(alias, p, tools, remove=False, dry=False, path=CODE, *, family=None):
    if path.is_symlink():
        raise ValueError("Refusing to replace a symlink")
    original = path.read_bytes() if path.exists() else None
    groups = json.loads(original) if original is not None else []
    if not isinstance(groups, list):
        raise ValueError("Expected VS Code JSON array")
    previous = groups
    groups, provider, rows = _group(groups, alias)
    if remove:
        if alias not in rows:
            return "Already absent"
        del rows[alias]
    else:
        key = "preview" if dry else token(alias)
        max_input = p["input"]
        if family in ("qwen4_exp", "qwen4_moe"):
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
        rows[alias] = entry
    if rows:
        provider["models"] = list(rows.values())
    else:
        groups.remove(provider)
    if groups == previous:
        return "Already registered"
    action = ("Remove " if remove else "Register ") + "Badger / " + alias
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
