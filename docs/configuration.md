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

### Settings

| Field | Meaning |
|---|---|
| `path` | Local folder with config.json, tokenizer.json and safetensors. Use an absolute path or ~/ prefix. |
| `port` | Local IPv4 loopback port between 1024 and 65535. Every profile has its own port. |
| `ram_gb` | Soft target for the entire process. Allow space for the base network, active experts, KV cache, GPU buffers and other applications. |
| `input` | Maximum rendered prompt tokens including roles, tools and attached files. |
| `output` | Maximum generated tokens. Input plus output must fit the configured model window. |
| `batch` | Prompt tokens per pass. Up to 20,480 on Muse and 2,048 on the native adapters. Lower this for smaller temporary buffers. |

Edit models.json to change paths, ports or token settings. Restart the affected server and rerun `./badger vscode ID` after changing advertised limits or a port. Live RAM changes use `./badger set-ram ID GB`. A launch-only override such as `./badger serve muse-spark --ram-gb 70` lasts until restart or a different saved target is detected.

## Sizing the cache

The startup guard checks both the requested target and current available memory against base weights plus the larger of 12 GiB or 4% of the indexed checkpoint. This is an estimate. During inference, the loader tracks allocation, available memory, pressure and swap growth. It can reduce the cache below the requested size. A hard low-memory guard can abort a request rather than keep allocating.

A rough capacity estimate is `(target bytes − base bytes − runtime headroom) / (number of expert banks × bytes per expert)`, rounded down and capped at the expert count. Use the output of `inspect`. On Muse each extra expert retained across all 62 layers costs 930 MiB. On Qwen each additional slot across 48 layers costs 153 MiB.

`status` displays process resident memory, logical expert bytes, the current cap and the prompt phase. macOS can compress or reclaim pages. Logical and resident sizes overlap and must not be added. The SSD still contains the complete checkpoint.

## Compatibility boundaries

A model must have a registered adapter, native tensor names and an affine stacked SwitchGLU layout. GGUF, dense networks, unconverted Hugging Face expert lists, split or fused projections with different layouts, oQh-specific formats and arbitrary multimodal checkpoints require separate implementations. Qwen4's extra n-gram table and the tested Qwen3-Next layout are different. DeepSeek V4 is not registered. Changing model_type to force a load risks wrong results.

Only use trusted checkpoints and runtime packages. Badger disables remote code loading in AutoTokenizer, imports architecture code from its allowlist, and uses local assets. It does not execute Python files bundled in the model directory.
