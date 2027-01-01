# Badger Inference

Run large mixture-of-experts language models on Apple Silicon with all weights in memory or with SSD-backed experts. Badger reads your existing local MLX checkpoints in place. It runs as a separate, single-model server with a local chat API.

**Built with Muse Spark Open.** The Muse adapter derives from the staccs lecore text tower. See [license](licenses/Muse.md) and [usage policy](licenses/Muse-Usage.md).

**Subscription prompt test** and **sub prompt test** both use the [SaaS pricing-page prompt](docs/benchmark-pricing-page.txt) verbatim, with the [shared Playwright verifier](tools/pricing/verify.cjs) for every engine. Follow the [subscription test procedure](docs/benchmark-template.md#subscription-prompt-test).

**Todo app benchmarks** use the [standard prompt](docs/benchmark-prompt.txt) verbatim. Follow the [timing procedure](docs/benchmark-template.md#standard-todo-app-benchmark-prompt) for comparable results.

For Badger versus oMLX DeepSeek comparisons, use the [standard four-case OpenCode suite](docs/deepseek-suite.md) and report all cases, including failures.

**Optimizing another model?** Start with the [optimization playbook](docs/optimization-playbook.md), copy the [benchmark template](docs/benchmark-template.md) and check the [evidence review](docs/optimization-validation.md) for published sources, local measurements and limits.

For the model-specific tuning and test procedure, see the [architecture guide](architecture.md), [Flash Next measurements](native/flash-next/RESULTS.md) and [Muse Spark runbook](docs/muse-spark.md). The [stream benchmark](examples/benchmark_stream.py) works across local Badger text aliases.

For large Muse checkpoints, the [native reader and verified edit guide](native/muse/README.md) covers the optional build, `--muse-draft 6`, fallback switches and measured rates for new code and small edits.

## Flash Next Q4 launch presets

Run `./badger presets` to list the modes. Choose one server command at a time.

| Command | When to use it |
|---|---|
| `./badger serve flash-next --preset normal --vscode` | Built-in MTP with all ten experts. No separate draft required. |
| `./badger serve flash-next --preset fast --vscode` | M5 with DFlash2 Q8 and all ten experts. |
| `./badger serve flash-next --preset fastest --vscode` | M5 with DFlash2 Q8 and five experts on later rows. **Approximate. Output can change.** |

The [launch guide and optimization notes](docs/flash-presets.md) cover setup, memory, measurements and experimental options. The same `--preset` names work with `plan` and `run`. Omitting the option preserves the existing defaults and manual flags.

For Flash Next Q4, `./badger serve flash-next --splash` selects the optional [Splash Metal backend](docs/flash-splash.md) with Badger compact mode. It needs the local 1.9.3 release and draft. Add `--splash-api` for the upstream API and scheduler.

Flash Next Q4 can use [DFlash2 parallel drafting](native/flash-next/README.md#dflash2-on-flash-next-q4) with full target verification. Pass `--dflash2 DIR` to select a local draft. The default remains MTP.

For Flash Next Q8 or Q4, see [predictive SSD reads and independent ANE drafting](docs/flash-ssd.md) for the opt-in MLX pager and measured results.

## Start here

**VS Code automatic switching** — When the [Badger manager](docs/vscode.md#automatic-model-switching) is running, select a model under **Badger** and send a message. The manager loads it on demand and frees the previous model after any active response. Run `./badger manager` for foreground use on registered profile ports. If the login agent is already running, skip the standalone server commands below.

### Standalone server

On the Mac where this was built, the models and the Python environment bundled with oMLX are already available. Start with Qwen for a quick test.

```sh
cd ~/dev/badger-inference
./badger init
./badger profiles
./badger plan qwen-coder
./badger serve qwen-coder --vscode
```

Wait for **Badger ready**. Keep Terminal open. In Visual Studio Code, open Chat, select **Ask**, then choose **qwen-coder (Badger)**. Try “What is 6 times 7? Reply in digits.” If the picker is stale, open the Command Palette with ⌘⇧P and run **Developer: Reload Window**.

Badger enables compact mode by default for tool-enabled chats on Flash Next, Qwen3-Next and DeepSeek V4.1. The default guidance is independent of the task and programming language. It asks agents to respect scope, use exact workspace paths and tool parameters, reuse existing abstractions and group related edits when safe. Web-specific helpers are opt-in. The guidance asks for a normal and edge case review before editing, direct edits when sufficient context is available, and reuse of verification results.

In automatic tool mode, compact Qwen also checks the immediately preceding single tool result. It can suppress an identical denied call or a redundant check with an explicit stop-on-pass or repair-before-retry instruction. Badger gives the model one chance to choose a different action, then reports a skipped duplicate if necessary. A new user turn, intervening edit or required tool call bypasses this check. DeepSeek gets the guidance and stable tool ordering only.

Compact mode sets no code-length targets or preferred file count. Model and client output limits still apply. Requested checks, accessibility and design remain part of the task. Plain chats receive no compact guidance. To disable it for a session, run `./badger serve flash-next --no-compact-agent --vscode`. The startup log shows the selected mode.

Stop the foreground server with Control-C. For Muse, first check the older standalone server with `muse-spark --status`. Once any active request finishes, stop that server with `muse-spark --stop` if you want to free its memory. Then run the following from the repository.

```sh
./badger serve muse-spark --vscode
```

Select **muse-spark (Badger)**. Use Ask for chat or Agent for a tool-assisted task. Keep manual permissions enabled. The original **Muse Spark SSD (Local)** points to the earlier server on port 18081 and is independent of Badger.

## Choosing a loading mode

Use [automatic optimization](docs/automatic-optimization.md) to select compatible paging and compute paths. Preview the actual alias, then launch it. These options apply only to this process.

```sh
./badger plan muse-spark --ram-gb 100 --optimize auto
./badger serve muse-spark --ram-gb 100 --optimize auto --vscode
```

For a capacity estimate with the same architecture and Q4 routed experts, use `./badger plan muse-spark --ram-gb 100 --estimate-q4`. It reads metadata only and leaves the original weights unchanged.

`auto` is the default. It chooses resident when the full weights and estimated runtime fit the target and available memory. Otherwise it chooses hybrid if the base model and working space fit. A failed safety check stops startup. Run one server at a time on this Mac.

```sh
./badger list --by-size
./badger plan qwen-coder --ram-gb 100
./badger plan muse-spark --ram-gb 100
```

Choose one launch command. The VS Code picker uses each model's alias in either mode.

```sh
./badger serve qwen-coder --mode auto --ram-gb 100 --vscode
# Or, after stopping Qwen
./badger serve muse-spark --mode hybrid --ram-gb 100 --vscode
```

Use `--mode resident` to require a full load. Check the running mode with `./badger status qwen-coder`. Running `plan` while a server holds memory estimates a second load. See [mode settings and estimates](docs/configuration.md#loading-modes).

## Which name do I type?

For new profiles, use **`Publisher-Checkpoint`** for oMLX downloads and **`OBadger-Model-4bit`** for our own 4-bit conversions. For example, `NexVeridian-Qwen3-Coder-Next-8bit` identifies the original and `OBadger-Qwen3-Coder-Next-4bit` identifies the local conversion. Preview a new name with `./badger auto-add /path/to/checkpoint --dry-run`. See [model naming and provenance](docs/configuration.md#model-naming-and-provenance) for the rules and existing aliases.

Run `./badger list --configured` and copy the **ALIAS** column. For instance, the checkpoint `Qwen3-Coder-Next-8bit` has alias `qwen-coder`. Use `./badger status qwen-coder` in Terminal and select **qwen-coder (Badger)** in VS Code. If the server is already running, do not launch a second copy. Refresh the provider with `./badger vscode qwen-coder` if needed.

`./badger list` also shows unconfigured downloads. **can add** means the layout passed inspection and still needs an alias. **inspect only** means there is no registered adapter. **incomplete** shows a specific validation error. The size column uses indexed weight bytes for supported models and safetensors file sizes otherwise. BITS shows configured precisions including mixed-bit projections.

## DeepSeek and GLM

See the [DeepSeek next-layer router experiment](docs/tensorfold.md#live-next-layer-router-experiment) for the optional Metal gate forecast, staged copies and paired CLI benchmark.

For a cross-language Badger versus oMLX comparison, use the [five-case coding suite](docs/agent-suite.md) with fixed prompts, offline checks and paired scoring.

For the longer VS Code Agent test, see the [DeepSeek Q4 pricing benchmark, experimental memory profile and quality checks](docs/deepseek-pricing.md).

For DeepSeek V4.1 Flash with OpenCode, see [the local launch profile, cache settings and benchmarks](docs/deepseek-opencode.md).

See [DeepSeek and GLM setup](docs/deepseek-glm.md) for DeepSeek V4.1 Flash 1214 with VS Code Agent and the earlier V4 and GLM 5.3 Ask profiles. For another compatible download run `./badger auto-add /path/to/checkpoint --dry-run` first. Remove `--dry-run` to save the suggested alias and free port. Check the new profile with `./badger verify ALIAS` and `./badger plan ALIAS`.

## What works

| Profile | Checkpoint | Indexed weights | Base weights | Example RAM target | Port | Client |
|---|---|---:|---:|---:|---:|---|
| [`mlx-community-DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp`](docs/deepseek-glm.md#overlapping-ssd-reads-with-metal) | mlx-community DeepSeek V4.1 Flash 1214 oQ4e | 511.91 GB | 12.32 GB including vision | 110 GB | 18108 | Ask and Agent with optional DSpark |
| [`mlx-community-Qwen3.8-Flash-Next-oQ8e-mtp`](native/flash-next/README.md) | mlx-community/Qwen3.8-Flash-Next-oQ8e-mtp | 194.9 GB | 91.74 GB loaded with 334 experts per layer | 100 GB | 18109 locally | Swift Metal, SSD expert paging, mapped PLE, MTP and Agent tools |
| [`flash-next`](native/flash-next/README.md) | Jundot Qwen3.8-Flash-Next-oQ4e-mtp | 107.67 GB | 38.82 GB including 32 GB mapped PLE | 100 GB | 18107 | Ask or Agent with Swift Metal and MTP |
| `qwen-coder` | NexVeridian Qwen3-Coder-Next-8bit | 84.66 GB | 2.51 GB | 100 GB | 18102 | Ask and Qwen3-Coder function calls |
| `muse-spark` | staccs Muse Spark Open 816B A42B lecore | 260.26 GB | 10.62 GB | 100 GB | 18101 | Ask and function calls |

For the [DeepSeek V4.1 breakdown](docs/deepseek-glm.md#checkpoint-specifications-and-memory), treat mapped Engram, routed experts and optional draft weights separately. The 110 GB target is shared between the expert cache and the rest of the runtime.

These exact checkpoints passed live inference tests. Qwen3 MoE, Mixtral and GLM4 MoE have experimental MLX-LM adapter entries and still require checkpoint-level validation. A shared family name alone cannot establish compatibility.

## Everyday commands

Run these in another Terminal from the project directory while serving.

```sh
./badger status muse-spark
./badger set-ram muse-spark 80
./badger set-ram muse-spark 100
python3 examples/client.py muse-spark --stream
```

Targets saved with `set-ram` are decimal GB and persist across restarts. In hybrid mode the cache fills on demand and contracts under memory pressure. Expect the first large Agent request to take minutes. Each process handles one request at a time by default. Resident Qwen3-Next and Flash Next Q4 support [continuous batching and experimental Neural Engine prefill](docs/qwen-batching.md). Running multiple servers can exhaust unified memory. Budget each process separately.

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
