"""Match a local checkpoint to a reviewed adapter and suggest a profile."""

import errno
import re
import socket

from .adapters import flash_next
from .config import path_of, validate_id, validate_profiles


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


def suggest(store, data, alias=None, gb=100):
    for existing, p in data.items():
        if path_of(p) == store.root:
            raise ValueError(f"Already configured as {existing}")
    if not store.adapter.tested:
        raise ValueError("Experimental adapter. Use add and verify manually.")
    if alias is None:
        alias = re.sub("[^a-z0-9]+", "-", store.root.name.lower()).strip("-")[:96]
    validate_id(alias)
    if alias in data:
        raise ValueError("Alias already in use. Choose --alias NAME.")
    if getattr(store, "family", None) == "qwen4_exp":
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
