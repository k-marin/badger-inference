# Badger Inference

Run large mixture-of-experts language models on Apple Silicon with a configurable RAM cache and SSD-backed expert weights. Badger reads your existing local MLX checkpoints in place. It runs as a separate, single-model server with a local chat API.

**Built with Muse Spark Open.** The Muse adapter derives from the staccs lecore text tower. See [license](licenses/Muse.md) and [usage policy](licenses/Muse-Usage.md).

## Start here

On the Mac where this was built, the models and the Python environment bundled with oMLX are already available. Start with Qwen for a quick test.

```sh
cd ~/dev/badger-inference
./badger init
./badger profiles
./badger inspect qwen-coder
./badger serve qwen-coder --vscode
```

Wait for **Badger ready**. Keep Terminal open. In Visual Studio Code, open Chat, select **Ask**, then choose **qwen-coder (Badger)**. Try “What is 6 times 7? Reply in digits.” If the picker is stale, open the Command Palette with ⌘⇧P and run **Developer: Reload Window**.

Stop the foreground server with Control-C. For Muse, first check the older standalone server with `muse-spark --status`. Once any active request finishes, stop that server with `muse-spark --stop` if you want to free its memory. Then run the following from the repository.

```sh
./badger serve muse-spark --vscode
```

Select **muse-spark (Badger)**. Use Ask for chat or Agent for a tool-assisted task. Keep manual permissions enabled. The original **Muse Spark SSD (Local)** points to the earlier server on port 18081 and is independent of Badger.

## Which name do I type?

Run `./badger list --configured` and copy the **ALIAS** column. For instance, the checkpoint `Qwen3-Coder-Next-8bit` has alias `qwen-coder`. Use `./badger status qwen-coder` in Terminal and select **qwen-coder (Badger)** in VS Code. If the server is already running, do not launch a second copy. Refresh the provider with `./badger vscode qwen-coder` if needed.

`./badger list` also shows unconfigured downloads. **can add** means the layout passed inspection and still needs an alias. **inspect only** means there is no registered adapter. **incomplete** shows a specific validation error. The size column uses indexed weight bytes for supported models and safetensors file sizes otherwise. BITS shows configured precisions including mixed-bit projections.

## What works

| Profile | Checkpoint | Indexed weights | Base weights | RAM target | Port | Client |
|---|---|---:|---:|---:|---:|---|
| `qwen-coder` | NexVeridian Qwen3-Coder-Next-8bit | 84.66 GB | 2.51 GB | 48 GB | 18102 | Ask and Qwen3-Coder function calls |
| `muse-spark` | staccs Muse Spark Open 816B A42B lecore | 260.26 GB | 10.62 GB | 100 GB | 18101 | Ask and function calls |

These exact checkpoints passed live inference tests. Qwen3 MoE, Mixtral and GLM4 MoE have experimental MLX-LM adapter entries and still require checkpoint-level validation. A shared family name alone cannot establish compatibility.

## Everyday commands

Run these in another Terminal from the project directory while serving.

```sh
./badger status muse-spark
./badger set-ram muse-spark 80
./badger set-ram muse-spark 100
python3 examples/client.py muse-spark --stream
```

The RAM target is in decimal GB and persists across restarts. The cache fills on demand and contracts under memory pressure. Expect the first large Agent request to take minutes. Each process handles one request at a time. Running multiple servers can exhaust unified memory. Budget each process separately.

| Goal | Guide |
|---|---|
| Add a checkpoint, size RAM, change runtime or troubleshoot | [Configuration](docs/configuration.md) |
| Register a picker entry, undo changes or use HTTP | [VS Code and API](docs/vscode.md) |
| Understand row reads, prompt reuse and model adapters | [Engine design](docs/architecture.md) |
| Review the Muse experiments, measurements and limitations | [Engineering record](docs/experiments.md) |

## Quick verification

```sh
./test
./badger verify qwen-coder
./badger run qwen-coder "What is the capital of Italy? One word." --tokens 8
```

The first command uses small synthetic fixtures. The other two use real weights and require Metal. Stop other heavy models first. `verify` compares the first paged expert bank against the whole bank on the same inputs. It does not prove full-model equivalence.

This repository contains source, test fixtures generated at runtime and documentation. Weights and credentials remain outside Git. No model downloads or oMLX application patches are performed.
