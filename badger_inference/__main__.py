"""Badger Inference CLI."""

import argparse
import struct
import sys
from pathlib import Path

from .checkpoint import Store
from .config import (
    PROFILES,
    path_of,
    profiles,
    resolve,
    save,
    validate_id,
    validate_profiles,
)
from .listing import show, unknown
from .vscode import register, token


def parser():
    p = argparse.ArgumentParser(
        prog="badger", description="Local MLX expert offloading for Apple Silicon"
    )
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("init", help="initialize local profiles from examples")
    ls = sub.add_parser("list", help="discover checkpoint directories")
    ls.add_argument("--root", type=Path, help="scan only this model library")
    ls.add_argument("--configured", action="store_true", help="only show profiles with aliases")
    sub.add_parser("profiles", help="list configured endpoints")
    sub.add_parser("inspect", help="read model headers without loading MLX").add_argument(
        "model"
    )
    add = sub.add_parser("add", help="register a supported checkpoint locally")
    add.add_argument("model", type=validate_id)
    add.add_argument("path")
    add.add_argument("--port", type=int, required=True)
    add.add_argument("--ram-gb", type=int, default=48)
    add.add_argument("--input", type=int, default=32768)
    add.add_argument("--output", type=int, default=4096)
    add.add_argument("--batch", type=int)
    for cmd in ["verify", "serve", "run", "status", "set-ram", "vscode"]:
        q = sub.add_parser(cmd)
        q.add_argument("model", metavar="ALIAS", help="use the ALIAS column in ./badger list")
        if cmd in ("serve", "run"):
            q.add_argument("--ram-gb", type=int)
        if cmd == "serve":
            q.add_argument("--vscode", action="store_true", help="register after loading")
        if cmd == "set-ram":
            q.add_argument("gb", type=int)
        if cmd == "run":
            q.add_argument("prompt")
            q.add_argument("--tokens", type=int, default=128)
        if cmd == "vscode":
            q.add_argument("--remove", action="store_true")
            q.add_argument("--dry-run", action="store_true")
    return p


def inspect(root):
    s = Store(root)
    try:
        print(root, s.family, sep="\n")
        print(f"{len(s.files)} shards, {s.total / 1e9:.3f} GB indexed")
        if s.prefixes:
            print(
                f"{s.base / 1e9:.3f} GB base, {(s.total - s.base) / 1e9:.3f} GB stacked experts"
            )
        s.validate()
        n, dim, inner, row = next(iter(s.layouts.values()))
        bits = sorted(
            {
                s.quant(p + k + "_proj")["bits"]
                for p in s.prefixes
                for k in ("gate", "up", "down")
            }
        )
        print(
            f"{len(s.layouts)} banks, {n} experts/bank, {dim} → {inner} → {dim}, {row / 2**20:.3f} MiB/row, bits {bits}"
        )
        if not s.adapter.tested:
            print("Experimental adapter. No local end-to-end validation.")
        print("Header checks passed. Use verify and run for inference checks.")
    finally:
        s.close()


def context(s, p):
    window = s.cfg.get("text_config", s.cfg).get("max_position_embeddings")
    if window and p["input"] + p["output"] > window:
        raise ValueError(f"Input + output exceeds model window {window}")
    if p["batch"] > s.adapter.batch:
        raise ValueError("Choose --batch 2048 or smaller for native MLX-LM adapters")


def main():
    args = parser().parse_args()
    cmd = args.command
    if cmd == "list":
        return show(args.root, args.configured)
    if cmd == "inspect":
        return inspect(resolve(args.model))
    data = profiles()
    if cmd == "init":
        if not PROFILES.exists():
            save(PROFILES, data)
        print(PROFILES)
        return
    if cmd == "profiles":
        for alias, p in data.items():
            print(alias, p["port"], p["ram_gb"], "GB", path_of(p))
        return
    alias = args.model
    if cmd == "add":
        if alias in data or args.port in [v["port"] for v in data.values()]:
            raise ValueError("Use a new model ID and unused profile port")
        root = resolve(args.path)
        s = Store(root).validate()
        p = dict(
            path=str(root),
            ram_gb=args.ram_gb,
            port=args.port,
            input=args.input,
            output=args.output,
            batch=args.batch if args.batch is not None else s.adapter.batch,
        )
        context(s, p)
        data[alias] = p
        validate_profiles(data)
        save(PROFILES, data)
        print("Added", alias, "to", PROFILES)
        return
    if alias not in data:
        raise ValueError(unknown(alias, data))
    p = data[alias]
    if cmd == "status":
        from .budget import report

        return report(alias)
    if cmd == "set-ram":
        p["ram_gb"] = args.gb
        validate_profiles(data)
        save(PROFILES, data)
        print("Saved", alias, args.gb, "GB")
        return
    if cmd == "vscode" and args.remove:
        print(register(alias, p, False, True, args.dry_run))
        return
    s = Store(path_of(p)).validate()
    context(s, p)
    try:
        if cmd == "vscode":
            print(register(alias, p, s.adapter.tools, False, args.dry_run))
        elif cmd == "verify":
            from .engine import verify

            verify(s)
        else:
            from .server import start

            ram = args.ram_gb if args.ram_gb is not None else p["ram_gb"]
            validate_profiles({alias: dict(p, ram_gb=ram)})
            start(
                alias,
                p,
                s,
                ram,
                getattr(args, "prompt", None),
                getattr(args, "tokens", 0),
                token(alias) if cmd == "serve" else None,
                getattr(args, "vscode", False),
            )
    finally:
        s.close()


if __name__ == "__main__":
    try:
        main()
    except (
        ValueError,
        KeyError,
        OSError,
        RuntimeError,
        MemoryError,
        ImportError,
        struct.error,
    ) as exc:
        sys.exit(f"Badger: {exc}")
