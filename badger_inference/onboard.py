"""Match a local checkpoint to a reviewed adapter and suggest a profile."""

import errno
import re
import socket

from .adapters import flash_next
from .config import ROOT, OMLX_ROOT, path_of, validate_id, validate_profiles


def next_port(data):
    reserved = {p["port"] for p in data.values()}
    for port in range(18101, 65536):
        if port in reserved:
            continue
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE:
                    raise
                continue
            return port
    raise ValueError("No available loopback port")


def default_alias(root):
    """Keep the oMLX publisher or the OBadger conversion name visible."""
    library = ROOT.resolve() if root.is_relative_to(ROOT.resolve()) else OMLX_ROOT
    if root.is_relative_to(library) and len(root.relative_to(library).parts) >= 2:
        name = "-".join(root.relative_to(library).parts)
    elif root.name.startswith("OBadger-"):
        name = root.name
    else:
        # A standalone directory's parent may be an arbitrary local folder.
        return re.sub("[^a-z0-9]+", "-", root.name.lower()).strip("-")[:96]
    alias = re.sub(r"[^A-Za-z0-9_.-]+", "-", name).lstrip("._-")
    if len(alias) > 96:
        raise ValueError("Use --alias with a shorter publisher and model name (96 characters max)")
    return validate_id(alias)


def suggest(store, data, alias=None, gb=100):
    for existing, p in data.items():
        if path_of(p) == store.root:
            raise ValueError(f"Already configured as {existing}")
    if not store.adapter.tested:
        raise ValueError("Experimental adapter. Use add and verify manually.")
    if alias is None:
        alias = default_alias(store.root)
    validate_id(alias)
    if alias in data:
        raise ValueError("Alias already in use. Choose --alias NAME.")
    if getattr(store, "family", None) == "deepseek_v41":
        window = store.cfg["text_config"]["max_position_embeddings"]
        output = min(4096, window // 4)
        input_tokens = min(45056, window - output)
    elif getattr(store, "family", None) == "inkling_mm_model":
        input_tokens, output = 28672, 4096
    elif getattr(store, "family", None) in ("qwen4_exp", "qwen4_moe"):
        input_tokens, output = flash_next.profile_limits(store.cfg)
    else:
        cfg = store.cfg.get("text_config", store.cfg)
        window = cfg.get("max_position_embeddings") or 10240
        output = min(2048, window // 4)
        input_tokens = min(8192, window - output)
    p = dict(
        path=str(store.root),
        mode="auto",
        ram_gb=gb,
        port=next_port(data),
        input=input_tokens,
        output=output,
        batch=store.adapter.batch,
    )
    validate_profiles({**data, alias: p})
    return alias, p
