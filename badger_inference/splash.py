"""Optional local Splash Metal runtime for Flash Next Q4."""
import hashlib
import json
import os
from pathlib import Path

from .adapters.flash_next import DEFAULT_DFLASH2

RELEASE = "0f6074d4fb75d46f692ba410fe993916ae7b6cec"


# Both frontends use the release's serve option syntax. The bridge converts
# it to the native engine protocol before preparing any weights.
API_OPTIONS = {
    "queue-size": "maximum queued and active requests",
    "decode-share": "decode time per unit of parallel prompt processing",
    "decode-gap": "prefill time slice in milliseconds during parallel decode",
    "request-timeout": "request timeout including time queued",
}

TUNING = {
    "ple-memory": ("RAM for PLE rows, e.g. 2G or off for full residency", None),
    "ple-file-cache": ("macOS file cache for PLE reads", ("auto", "on", "off")),
    "expert-memory": ("RAM for routed experts, e.g. 32G or off for full residency", None),
    "expert-file-cache": ("macOS file cache for expert reads", ("on", "off")),
    "state-format": ("live recurrent state precision", ("fp32", "bf16")),
    "cached-states": ("cached recurrent state precision", ("int8", "exact")),
    "max-cache-disk": ("SSD cache capacity, e.g. 8G or 0 to disable", None),
    "max-cache-disk-writes": ("average daily SSD cache write budget, e.g. 100G", None),
    "cache-history-spacing": ("tokens between earlier conversation checkpoints", None),
    "cache-dir": ("persistent prefix cache directory", None),
    "idle-release": ("idle time before releasing weights, e.g. 30m or off", None),
}


def arguments(parser, serve):
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--splash", action="store_const", dest="splash_runtime",
                         const=Path("~/.cache/badger-inference/splash-1.9.3-arm64-macos26"),
                         help="use the cached Splash Metal engine and Flash Next DFlash2 draft")
    backend.add_argument("--splash-runtime", type=Path, metavar="DIR",
                        help="use Splash 1.9.3 Metal with a local Flash Next Q4 draft")
    parser.add_argument("--kv-format", choices=("int8", "bf16"), help="Splash KV storage")
    parser.add_argument("--activations", choices=("auto", "bf16", "int8"),
                        help="Splash prefill auto/bf16 or Swift DFlash2 verification int8")
    for flag, (help_text, choices) in TUNING.items():
        parser.add_argument("--" + flag, choices=choices, help="Splash " + help_text)
    parser.add_argument("--persistent-cache", action="store_true",
                        help="retain encrypted Splash prefix data on disk across restarts")
    if serve:
        for flag, help_text in API_OPTIONS.items():
            parser.add_argument("--" + flag, help="Splash API " + help_text)
        parser.add_argument("--splash-api", action="store_true",
                            help="serve the complete upstream API instead of the Badger frontend")
        parser.add_argument("--vision", action="store_true", help="enable Splash API vision")
        parser.add_argument("--gpu-share", type=int, help="Splash GPU share percentage")


def configure(args, store, shards):
    api = getattr(args, "splash_api", False)
    if args.splash_runtime and args.activations == "int8":
        raise ValueError("Use --activations auto for Splash INT8 prefill")
    if args.splash_runtime and args.verify_rows == "measured":
        raise ValueError("Use --verify-rows auto for Splash measured costs")
    options = []
    for flag in API_OPTIONS:
        value = getattr(args, flag.replace("-", "_"), None)
        if value is not None:
            if not api:
                raise ValueError(f"--{flag} requires --splash-api")
            options.extend(["--" + flag, value])
    for flag in TUNING:
        value = getattr(args, flag.replace("-", "_"))
        if value is not None:
            if flag == "cache-dir":
                value = str(Path(value).expanduser().resolve())
            options.extend(["--" + flag, value])
    if args.cache_dir is not None and not args.persistent_cache:
        raise ValueError("--cache-dir requires --persistent-cache")
    if args.max_cache_disk == "0" and (args.persistent_cache or args.max_cache_disk_writes
                                       or args.cache_history_spacing):
        raise ValueError("SSD cache options conflict with --max-cache-disk 0")
    if args.persistent_cache:
        options.append("--persistent-cache")
    for name in ("kv_format", "activations", "verify_rows", "gpu_share"):
        if not args.splash_runtime and (name == "verify_rows" or
                                        (name == "activations" and args.activations == "int8")):
            continue
        value = getattr(args, name, None)
        if value is not None:
            options.extend(["--" + name.replace("_", "-"), str(value)])
    if getattr(args, "gpu_share", None) is not None and not 1 <= args.gpu_share <= 100:
        raise ValueError("--gpu-share must be 1..100")
    if not api and getattr(args, "vision", False):
        raise ValueError("--vision requires --splash-api")
    if not args.splash_runtime:
        if api or options:
            raise ValueError("Splash options require --splash-runtime DIR")
        return
    if args.dflash2 is None:
        args.dflash2 = DEFAULT_DFLASH2
    if (getattr(args, "swift", False) or shards
            or getattr(args, "estimate_q4", False) or getattr(args, "probe_io", False)):
        raise ValueError("Splash needs zero PLE preload and no --swift or estimates")
    if not api and getattr(args, "max_concurrent_requests", 1) > 1:
        raise ValueError("Use --splash-api for concurrent requests on the Splash runtime")
    if api and (args.compact_agent is not None or args.vscode or args.output_tokens is not None):
        raise ValueError("Splash API manages its own prompt, output limits and client configuration")
    root = args.splash_runtime.expanduser().resolve()
    if not all((root / file).is_file() for file in (
            "release.json", "engine/splash", "python/bin/python3", "install/launcher.py")):
        raise ValueError("Expected the extracted Splash macOS CLI release directory")
    release = json.loads((root / "release.json").read_text())
    if release.get("version") != "1.9.3" or release.get("commit") != RELEASE:
        raise ValueError("The native token protocol requires Splash 1.9.3")
    config = args.dflash2.expanduser() / "config.json"
    if not config.is_file():
        raise ValueError(f"Missing Splash draft config at {config}. Set --dflash2 DIR.")
    if hashlib.sha256(config.read_bytes()).hexdigest() != (
            "2409575986f9ea24d455343eb469c0e6940def5edab1d1be503bb8eb4cc3b1b9"):
        raise ValueError("Use the Flash Next DFlash2 config.json from revision 99c1a314")
    store.splash = root
    store.splash_options = options


def serve_api(args, store, alias, profile, ram, key):
    """Hand off this foreground process. No second server or exposed key in argv."""
    root = store.splash
    python = str(root / "python/bin/python3")
    command = [python, "-u", str(root / "install/launcher.py"), "serve", "--offline",
               "--model", "Jundot/Qwen3.8-Flash-Next-oQ4e-mtp",
               "--model-dir", str(store.root), "--draft-model", str(store.dflash2.parent),
               "--served-model-name", alias, "--announce-served-name", "--no-webui",
               "--host", "127.0.0.1", "--port", str(profile["port"]),
               "--max-context", str(profile["input"] + profile["output"]),
               "--max-memory", str(ram * 10**9),
               "--max-concurrent-requests", str(args.max_concurrent_requests),
               "--default-reasoning-effort", args.reasoning_effort or "none",
               "--sampling-default", "temperature=0", *store.splash_options]
    if not args.vision:
        command.append("--language-only")
    env = dict(os.environ, SPLASH_API_KEY=key)
    env.pop("PYTHONPATH", None)
    os.execve(python, command, env)
