"""Show commands by profile ID, keeping unconfigured downloads separate."""

import json
import shlex
import struct

import psutil

from .adapters import ADAPTERS
from .budget import status_file
from .checkpoint import Store
from .config import ROOT, config, discover, path_of, profiles


def server_state(alias):
    try:
        state = json.loads(status_file(alias).read_text())
        proc = psutil.Process(state["pid"])
        if proc.create_time() == state["started"] and proc.is_running():
            return "running" if state["phase"] == "idle" else "busy"
    except (OSError, KeyError, TypeError, ValueError, psutil.Error):
        pass
    return "stopped"


def precision(cfg):
    q = cfg.get("quantization") or cfg.get("quantization_config") or {}
    if isinstance(q, dict):
        bits = sorted(
            {
                item["bits"]
                for item in [q, *q.values()]
                if isinstance(item, dict) and type(item.get("bits")) is int
            }
        )
        if bits:
            return "/".join(map(str, bits)) + "b"
    dtype = cfg.get("dtype") or cfg.get("torch_dtype")
    return {"bfloat16": "BF16", "float16": "FP16", "float32": "FP32"}.get(dtype, "?")


def describe(path):
    size = quant = "?"
    if not (path / "config.json").exists():
        return size, quant, "missing", "Missing config.json"
    try:
        cfg = config(path)
        quant = precision(cfg)
        files = list(path.glob("*.safetensors"))
        if files:
            size = f"{sum(f.stat().st_size for f in files) / 1e9:.1f}"
        if cfg["model_type"] not in ADAPTERS:
            return size, quant, "inspect only", ""
        store = Store(path)
        try:
            size = f"{store.total / 1e9:.1f}"
            store.validate()
            return size, quant, "compatible" if store.adapter.tested else "experimental", ""
        finally:
            store.close()
    except (OSError, KeyError, ValueError, TypeError, AttributeError, struct.error) as exc:
        return size, quant, "incomplete", str(exc)


def table(headers, rows):
    widths = [max(map(len, column)) for column in zip(headers, *rows)]
    for row in [headers, *rows]:
        print("  ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip())


def show(root=None, configured=False):
    data = profiles()
    library = (root or ROOT).expanduser().resolve()
    configured_paths = set()
    rows = []
    hints = []
    errors = []
    for alias, p in sorted(data.items()):
        path = path_of(p)
        if root is not None and not path.is_relative_to(library):
            continue
        configured_paths.add(path)
        size, quant, check, reason = describe(path)
        state = server_state(alias)
        rows.append((alias, state, check, size, quant, path.name))
        if reason:
            errors.append(f"{alias}: {reason}")
        if check in ("compatible", "experimental"):
            if state == "stopped":
                hints.append(f"  ./badger serve {alias} --vscode")
            else:
                hints.append(f"  {alias} is {state}. Select {alias} (Badger) in VS Code.")
                hints.append(f"  ./badger status {alias}")
                hints.append(f"  ./badger vscode {alias}  (register or refresh the picker)")
    print("Configured models — use the ALIAS column in Badger commands")
    if rows:
        table(("ALIAS", "SERVER", "ADAPTER", "GB", "BITS", "CHECKPOINT"), rows)
    else:
        print("  No profiles here.")
    if hints:
        print("\n" + "\n".join(hints))
    for msg in errors:
        print("  " + msg)
    if configured:
        return
    downloads = []
    for path in discover(library):
        if path.resolve() in configured_paths:
            continue
        size, quant, check, reason = describe(path)
        label = "can add" if check == "compatible" else check
        downloads.append((label, size, quant, str(path.relative_to(library))))
        if reason:
            downloads[-1] = (*downloads[-1][:-1], downloads[-1][-1] + f" ({reason})")
    if downloads:
        print("\nOther downloads — no alias yet")
        table(("SUPPORT", "GB", "BITS", "PUBLISHER / CHECKPOINT"), sorted(downloads))
        print(
            "\nFor 'can add', choose a short alias with ./badger add ALIAS /full/path --port PORT"
        )
        print("Inspect only = no adapter. GB = weight size. BITS = configured bit widths.")
    print("Use ./badger list --configured to hide unconfigured downloads.")


def unknown(alias, data):
    hits = [
        key
        for key, p in data.items()
        if alias
        in (
            path_of(p).name,
            str(path_of(p)),
            str(path_of(p).relative_to(path_of(p).parent.parent)),
        )
    ]
    if hits:
        return (
            "Use the configured alias: "
            + ", ".join(hits)
            + ". Run ./badger list --configured for commands."
        )
    choices = ", ".join(sorted(data))
    return f"Unknown alias {shlex.quote(alias)}. Configured aliases: {choices or 'none'}. Run ./badger list."
