# Configure a model

## Runtime

Use `./install` for the hash-locked macOS 26 arm64 Python 3.12 environment. Set `BADGER_BOOTSTRAP_PYTHON` to the interpreter path if needed. The launchers prefer `BADGER_PYTHON`, then the installed checkout environment, then `python3`. The oMLX server and API key are unnecessary. For an unlocked development environment, create a separate virtual environment, install `requirements.txt` and set `BADGER_PYTHON` to its absolute Python path. Older OS and package combinations have no compatibility guarantee.

### Model libraries

Downloads go to `~/.local/share/badger-inference/models/Publisher/Checkpoint`. Set `BADGER_MODELS` to an absolute path to change the first library. Badger also discovers existing `~/.omlx/models` weights without copying them. Set `BADGER_INCLUDE_OMLX=0` to disable automatic discovery there. Registered profiles and explicit paths remain usable. Use a full path to disambiguate duplicate folder names.

```sh
./badger download --help
./badger list --by-size
./badger auto-add /absolute/path/to/checkpoint --dry-run
```

Only `download` enables network access to the Hub by default. The command stages model data separately, checks for configuration and weights, then registers a supported adapter. With `--no-register` it stops after downloading. An unsupported profile can fail registration after a successful download. Existing destinations are preserved. Use the publisher's access process for gated weights and keep credentials outside the project.

### DeepSeek V4.1 backends

Badger uses its own V4.1 loader, the pinned MLX-VLM drafter and MLX Metal operations. The checkpoint must contain indexed MXFP8 Engram tables and MXFP4 routed experts. The `omlx_deepseek_v41` JSON field identifies the weight layout. Reading it requires no oMLX software. The old application backend has been retired. Remove any `BADGER_V41_BACKEND=omlx`, `PYTHONPATH` or `BADGER_PYTHON` overrides pointing to the app.

Use [standalone DSpark](standalone-dspark.md) for current commands and measurements. `--mtp-depth 5` loads the three draft stages. `--mtp-depth 0` leaves them unloaded. Use `--optimize auto --lookup 15` to add verified prompt lookup. The old CED, disk prompt snapshots, elastic slots and custom fused decode benchmark results apply to the retired backend. The current implementation reuses expert slots between requests and rebuilds prompt state.

## Profile files

`./badger init` copies available [example profiles](../examples/models.json) once to `~/.config/badger-inference/models.json`. An existing file is preserved. Set `BADGER_HOME` to an absolute directory to isolate settings, keys, status, and backups. Use the same value for all commands and clients. The VS Code user file is independent of this variable.

### Model naming and provenance

Choose the alias by who supplied the weights. Use the same spelling in the CLI, the local API, VS Code and benchmark reports. VS Code adds ` (Badger)` to the alias. That suffix identifies the server. The `OBadger-` prefix identifies weights we produced.

| Source | Alias for new profiles |
|---|---|
| `NexVeridian/Qwen3-Coder-Next-8bit` | `NexVeridian-Qwen3-Coder-Next-8bit` |
| `lmstudio-community/Qwen3-Coder-Next-MLX-8bit` | `lmstudio-community-Qwen3-Coder-Next-MLX-8bit` |
| Badger 4-bit conversion of the NexVeridian download | `OBadger-Qwen3-Coder-Next-4bit` |
| `Jundot/GLM-5.3-Flash-oQ2.5e-mtp` | `Jundot-GLM-5.3-Flash-oQ2.5e-mtp` |

- **Badger and oMLX downloads** use `<publisher>-<checkpoint-folder>`. Preserve the publisher's capitalization, model version, precision and variant tags. For a model under `~/.omlx/models/`, `auto-add` joins the relative path components with hyphens. A unique folder name works too. If two publishers use the same folder name, pass the full path.
- **Badger conversions** use `OBadger-<model>-<precision>` for both the new folder and alias. Write `4bit` to match `8bit` and the existing MLX folder convention. Q4 is fine in prose. Keep any meaningful variant tags and replace the source precision. Record the source publisher, original checkpoint, conversion command and any mixed-precision exceptions alongside the results. Using Badger to serve or offload an unchanged download keeps the original publisher.
- **Other locations** use `--alias Publisher-Checkpoint` when the publisher cannot be inferred. An `OBadger-` folder outside the oMLX library keeps its name. Other standalone folders retain the previous lowercase fallback. Preview the result with `--dry-run` and use `--alias` to resolve a collision or shorten a name over 96 characters while keeping the publisher and precision.

The CLI accepts `qwen-coder` and `muse-spark` as shortcuts for `NexVeridian-Qwen3-Coder-Next-8bit` and `staccs-Muse-Spark-Open-816B-A42B-lecore-mlx`. Explicitly configured aliases take precedence. The original `qwen-coder-fast` profile points to our 4-bit conversion of those weights. The two 78.9 GiB downloads have different publishers. The [Q8 comparison](../native/Badger-vs-oMLX.md) used NexVeridian on both engines. See the [conversion procedure](../native/README.md#fast-4-bit-profile) for the 4-bit variant.

Use `./badger list --configured` to see the registered alias beside the source. Use `./badger profiles` for the full path. Avoid registering the same folder again.

### Add an existing local model

1. Run `./badger list`. It searches the model libraries above. To scan another library, use `./badger list --root /absolute/library`.
2. Inspect the directory before allocating weights. Use an absolute path, a configured ID or a unique directory name from the default library. A directory outside that library can still be added by path.
3. Add the model under a unique ID on a free port. This example targets a second Qwen conversion found on the development Mac. Verify that particular conversion before relying on it.

```sh
MODEL="$HOME/.omlx/models/lmstudio-community/Qwen3-Coder-Next-MLX-8bit"
./badger inspect "$MODEL"
./badger auto-add "$MODEL" --ram-gb 48 --dry-run
./badger auto-add "$MODEL" --ram-gb 48
ALIAS="lmstudio-community-Qwen3-Coder-Next-MLX-8bit"
./badger verify "$ALIAS"
./badger run "$ALIAS" "Reply with OK." --tokens 8
./badger serve "$ALIAS" --vscode
```

A successful inspection means the shape and packing checks passed. Native class compatibility, tokenizer support and model quality still need a live test. To remove the profile, first run `./badger vscode "$ALIAS" --remove`, stop the server, and remove the corresponding object from models.json. Keep the rest of the JSON valid. This leaves the weights untouched.

### Finding large downloads

`./badger list --by-size` combines profiles and downloads in one numeric table, largest first. A dash in ALIAS means the download has no profile. Both default libraries are scanned. Badger searches non-hidden subfolders until it reaches a checkpoint, skipping nested sidecars. For another library use `./badger list --by-size --root /path/to/models`. Use the full path when adding from that library. `--configured` lists only profiles. An “inspect only” checkpoint needs a compatible adapter before either mode can run it.

### Settings

| Field | Meaning |
|---|---|
| `path` | Local folder with config.json, tokenizer.json and safetensors. Use an absolute path or ~/ prefix. |
| `port` | Local IPv4 loopback port between 1024 and 65535. Every profile has its own port. |
| `mode` | Optional `auto` (default), `resident` or `hybrid`. Set with `add --mode` or edit the profile. |
| `ram_gb` | Soft target for the entire process. Allow space for the base network, active experts, KV cache, GPU buffers and other applications. |
| `input` | Maximum rendered prompt tokens including roles, tools and attached files. |
| `output` | Maximum generated tokens. Input plus output must fit the configured model window. |
| `batch` | Prompt tokens per pass. Up to 20,480 on Muse, 512 on DeepSeek V4 and GLM 5.3, and 2,048 on MLX-LM adapters. Lower this for smaller temporary buffers. |

Edit models.json to change paths, ports or token settings. Restart the affected server and rerun `./badger vscode ID` after changing advertised limits or a port. Existing profiles without a mode use auto.

## Loading modes

`--mode auto` controls placement. The optional [`--optimize auto`](automatic-optimization.md) additionally selects the compute path, reserves prompt staging space for hybrid startup, and tunes supported pagers. Use `--optimize off` for a reference comparison. Omitting the flag preserves the existing family defaults.

```sh
./badger plan NexVeridian-Qwen3-Coder-Next-8bit
./badger plan NexVeridian-Qwen3-Coder-Next-8bit --mode resident --ram-gb 100
./badger plan staccs-Muse-Spark-Open-816B-A42B-lecore-mlx --mode hybrid --ram-gb 100
./badger run NexVeridian-Qwen3-Coder-Next-8bit "What is 6 times 7?" --mode auto --ram-gb 24 --tokens 16
```

`plan` reads headers by default. Adding `--probe-io` to an optimized hybrid plan also reads a bounded sample of expert rows. `plan`, `run` and `serve` accept the same mode and RAM overrides. Command flags take precedence over the profile for one invocation. The mode stays fixed until restart. `./badger set-ram staccs-Muse-Spark-Open-816B-A42B-lecore-mlx 80` saves a new target. A running hybrid server picks up a changed value and adjusts its cache. Resident servers apply it on restart.

| Mode | Startup behavior |
|---|---|
| auto | Prefer resident if it fits, then try the hybrid estimate. Stop if neither fits. |
| resident | Load every expert bank once. Reject an insufficient budget. MLX requests a process-local wired memory limit capped by Metal's recommended working set. |
| hybrid | Keep base weights loaded and read routed experts on demand. Reduce retained rows under pressure. |

Usable memory is the smallest of the decimal GB target, current available memory and physical memory minus 8 GiB. The attention cache estimate uses four bytes per KV head dimension per token across the configured input and output limits and attention layers. Qwen3-Next counts full attention at its configured interval. Sliding attention is budgeted conservatively.

- Resident requires indexed weights plus estimated KV cache plus 6 GiB.
- Hybrid requires base weights plus the largest of 12 GiB, 4% of indexed weights or estimated KV cache plus 4 GiB.
- At the example context limits Qwen needs approximately 92 GB resident or 15.40 GB hybrid. Muse needs approximately 279.18 GB resident or 27.39 GB hybrid with the original defaults. With `--optimize auto`, hybrid planning also allows for two active expert banks plus the KV estimate and 4 GiB above the base. This raises the Muse hybrid estimate to 35.45 GB.

These estimates cannot guarantee peak memory or speed. A drop in available memory can still interrupt loading. Stop idle servers before planning another launch. Use `status` for the active mode. The full model size describes loaded tensors. Process RSS can differ because of Metal accounting and macOS memory management.

## Sizing the hybrid cache

A rough capacity estimate is `(target bytes − base bytes − runtime headroom) / (number of expert banks × bytes per expert)`, rounded down and capped at the expert count. Use the output of `inspect`. On Muse each extra expert retained across all 62 layers costs 930 MiB. On Qwen each additional slot across 48 layers costs 153 MiB.

`status` displays process resident memory, logical expert bytes, the current cap and the prompt phase. macOS can compress or reclaim pages. Logical and resident sizes overlap and must not be added. The SSD still contains the complete checkpoint.

## Compatibility boundaries

A model must have a registered adapter, native tensor names and an affine stacked SwitchGLU layout. GGUF, dense networks, unconverted Hugging Face expert lists, split or fused projections with different layouts, oQh-specific formats and arbitrary multimodal checkpoints require separate implementations. Qwen4's extra n-gram table and the tested Qwen3-Next layout are different. [DeepSeek V4 and GLM 5.3](deepseek-glm.md) use the installed MLX-VLM text towers with batches up to 512. Changing model_type to force a load risks wrong results.

Only use trusted checkpoints and runtime packages. Badger disables remote code loading in AutoTokenizer, imports architecture code from its allowlist, and uses local assets. It does not execute Python files bundled in the model directory.
