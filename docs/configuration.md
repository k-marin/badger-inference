# Configure a model

## Runtime

Use macOS on Apple Silicon with a working Metal GPU and local MLX safetensors. Run commands from the checkout. The zsh launchers prefer `BADGER_PYTHON`, then the Python 3.11 interpreter and packages bundled in /Applications/oMLX.app, then `python3`. Badger uses the app's libraries directly. The oMLX server and its API key are unnecessary.

The tested distribution included MLX 0.32.5 and mlx-lm 0.32.3.dev8+g0d4d3d04f. The bundled runtime may move after an oMLX update. For an independent environment, use an absolute path to an interpreter containing the packages listed below. Exact native model support varies by mlx-lm build.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
export BADGER_PYTHON="$PWD/.venv/bin/python"
./test
./badger inspect qwen-coder
./badger verify qwen-coder
```

The independent environment is a fallback. It has not been validated against every release. Run in a regular macOS Terminal if the GPU is unavailable in a sandbox.

## Profile files

`./badger init` copies [the example profiles](../examples/models.json) once to `~/.config/badger-inference/models.json`. An existing file is preserved. Set `BADGER_HOME` to an absolute directory to isolate settings, keys, status, and backups. Use the same value for all commands and clients. The VS Code user file is independent of this variable.

### Add an existing local model

1. Run `./badger list`. It looks for publisher/model/config.json under `~/.omlx/models`. To scan another library, use `./badger list --root /absolute/library`.
2. Inspect the directory before allocating weights. Use an absolute path, a configured ID or a unique directory name from the default library. A directory outside that library can still be added by path.
3. Add the model under a unique ID on a free port. This example targets a second Qwen conversion found on the development Mac. Verify that particular conversion before relying on it.

```sh
MODEL="$HOME/.omlx/models/lmstudio-community/Qwen3-Coder-Next-MLX-8bit"
./badger inspect "$MODEL"
./badger add qwen-alt "$MODEL" --port 18103 --ram-gb 48 --input 32768 --output 4096 --batch 2048
./badger verify qwen-alt
./badger run qwen-alt "Reply with OK." --tokens 8
./badger serve qwen-alt --vscode
```

A successful inspection means the shape and packing checks passed. Native class compatibility, tokenizer support and model quality still need a live test. To remove the profile, first run `./badger vscode qwen-alt --remove`, stop the server, and remove the corresponding object from models.json. Keep the rest of the JSON valid. This leaves the weights untouched.

### Finding large downloads

`./badger list --by-size` combines profiles and downloads in one numeric table, largest first. A dash in ALIAS means the download has no profile. The default library is `~/.omlx/models`. Badger searches non-hidden subfolders until it reaches a checkpoint, skipping nested sidecars. For another library use `./badger list --by-size --root /path/to/models`. Use the full path when adding from that library. `--configured` lists only profiles. An “inspect only” checkpoint needs a compatible adapter before either mode can run it.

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

```sh
./badger plan qwen-coder
./badger plan qwen-coder --mode resident --ram-gb 100
./badger plan muse-spark --mode hybrid --ram-gb 100
./badger run qwen-coder "What is 6 times 7?" --mode auto --ram-gb 24 --tokens 16
```

`plan` reads headers without loading weights. `plan`, `run` and `serve` accept the same mode and RAM overrides. Command flags take precedence over the profile for one invocation. The mode stays fixed until restart. `./badger set-ram muse-spark 80` saves a new target. A running hybrid server picks up a changed value and adjusts its cache. Resident servers apply it on restart.

| Mode | Startup behavior |
|---|---|
| auto | Prefer resident if it fits, then try the hybrid estimate. Stop if neither fits. |
| resident | Load every expert bank once. Reject an insufficient budget. MLX requests a process-local wired memory limit capped by Metal's recommended working set. |
| hybrid | Keep base weights loaded and read routed experts on demand. Reduce retained rows under pressure. |

Usable memory is the smallest of the decimal GB target, current available memory and physical memory minus 8 GiB. The attention cache estimate uses four bytes per KV head dimension per token across the configured input and output limits and attention layers. Qwen3-Next counts full attention at its configured interval. Sliding attention is budgeted conservatively.

- Resident requires indexed weights plus estimated KV cache plus 6 GiB.
- Hybrid requires base weights plus the largest of 12 GiB, 4% of indexed weights or estimated KV cache plus 4 GiB.
- At the example context limits Qwen needs approximately 92 GB resident or 15.40 GB hybrid. Muse needs approximately 279.18 GB resident or 27.39 GB hybrid.

These estimates cannot guarantee peak memory or speed. A drop in available memory can still interrupt loading. Stop idle servers before planning another launch. Use `status` for the active mode. The full model size describes loaded tensors. Process RSS can differ because of Metal accounting and macOS memory management.

## Sizing the hybrid cache

A rough capacity estimate is `(target bytes − base bytes − runtime headroom) / (number of expert banks × bytes per expert)`, rounded down and capped at the expert count. Use the output of `inspect`. On Muse each extra expert retained across all 62 layers costs 930 MiB. On Qwen each additional slot across 48 layers costs 153 MiB.

`status` displays process resident memory, logical expert bytes, the current cap and the prompt phase. macOS can compress or reclaim pages. Logical and resident sizes overlap and must not be added. The SSD still contains the complete checkpoint.

## Compatibility boundaries

A model must have a registered adapter, native tensor names and an affine stacked SwitchGLU layout. GGUF, dense networks, unconverted Hugging Face expert lists, split or fused projections with different layouts, oQh-specific formats and arbitrary multimodal checkpoints require separate implementations. Qwen4's extra n-gram table and the tested Qwen3-Next layout are different. [DeepSeek V4 and GLM 5.3](deepseek-glm.md) use the installed MLX-VLM text towers with batches up to 512. Changing model_type to force a load risks wrong results.

Only use trusted checkpoints and runtime packages. Badger disables remote code loading in AutoTokenizer, imports architecture code from its allowlist, and uses local assets. It does not execute Python files bundled in the model directory.
