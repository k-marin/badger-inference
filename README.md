<h1 align="center">
  <img src="assets/badger.svg" alt="Badger logo" width="144" height="144"><br>
  Badger Inference
</h1>

Run large mixture-of-experts language models locally on Apple Silicon. Badger reads MLX checkpoints in place, plans memory use and serves one model at a time through a local chat API. Depending on the model, it keeps weights resident, pages experts from SSD or reads only the n-gram rows needed for each token.

**0.1.0-alpha · public prerelease.** Original Badger contributions use [Apache 2.0](LICENSE). **Built with Muse Spark Open.** The [Muse text tower](badger_inference/adapters/tower.py) retains its [separate license](licenses/Muse.md) and [usage policy](licenses/Muse-Usage.md). See [third-party notices](THIRD_PARTY.md).

## Quick start

Use an Apple Silicon Mac with macOS 26 or newer and arm64 Python 3.12. The pinned installer creates an environment inside this checkout. It leaves shell settings, VS Code and model files alone. No oMLX installation is required for this path.

```sh
./install
./badger list
./test
```

For Flash Next Q4, install Xcode with Swift 6.2 and Metal tooling. This example uses a large checkpoint, about 108 GB on disk, and a 95 GB process target on a 128 GiB Mac. Keep additional space for builds and caches. Check available memory with other inference engines unloaded.

```sh
./native/flash-next/build
./badger auto-add "$HOME/.omlx/models/Jundot/Qwen3.8-Flash-Next-oQ4e-mtp" --ram-gb 95
```

If you need the weights, replace the `auto-add` command with the following download after reviewing the publisher and model terms. Use `--revision` with a commit hash for repeatable downloads.

```sh
./badger download Jundot/Qwen3.8-Flash-Next-oQ4e-mtp --ram-gb 95
```

Badger uses the publisher and checkpoint name as the model ID, `Jundot-Qwen3.8-Flash-Next-oQ4e-mtp`. The legacy `flash-next` CLI shortcut still works for this Q4 profile.

Check placement and try a short prompt. Then [connect VS Code or OpenCode](#connect-vs-code-or-opencode).

```sh
./badger plan Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --preset normal
./badger run Jundot-Qwen3.8-Flash-Next-oQ4e-mtp "What is 6 times 7? Reply in digits." --preset normal --tokens 16
```

For Flash Next Q4 on M5, start with [the fast setup](docs/flash-presets.md#setup). It includes the draft download, memory checks, VS Code setup and [launch options](docs/flash-presets.md#launch-options). The [optimization map](docs/optimization-playbook.md#which-optimizations-apply) explains which techniques transfer between models.

## Connect VS Code or OpenCode

Both clients can share one Badger server. Install the client you want, complete [Quick start](#quick-start) through model registration, then run these commands from the Badger repository root.

### 1. Find your model and start Badger

```sh
./badger profiles
```

The first two columns give the **model ID** and **port**. The examples below use `Jundot-Qwen3.8-Flash-Next-oQ4e-mtp` and `18107`. Use the values printed on your machine. Badger assigns an available port during registration.

| If you want to use | Run one command |
|---|---|
| VS Code or both clients | `./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --preset normal --vscode` |
| OpenCode only | `./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --preset normal` |

Wait for **Badger ready**. Keep this terminal open and use a second terminal for the client. Stop the foreground server with Control-C. For [M5 fast mode](docs/flash-presets.md#setup), replace `normal` with `fast` after installing the draft. For a different model family, omit `--preset normal`.

**Already running the [Badger manager](docs/vscode.md#automatic-model-switching)?** Skip both launch commands. The manager listens on the same profile ports and loads the model on the first request. For VS Code, register the picker entry once with `./badger vscode Jundot-Qwen3.8-Flash-Next-oQ4e-mtp`.

### 2A. VS Code

1. Open the folder you want to work on in VS Code and open Chat. The `--vscode` flag configures the local URL and key for you.
2. Start a new chat. In the model picker, choose **Jundot-Qwen3.8-Flash-Next-oQ4e-mtp (Badger)** under **Badger**.
3. Choose **Ask** for a text response. Try “What is 6 times 7? Reply in digits.”
4. Choose **Agent** for file edits and tools. Try “List the workspace root using the directory tool. Make no changes.” Check the tool call and approve only the actions you intend.

If the model is missing, open the Command Palette with **⌘⇧P**, run **Developer: Reload Window** and start a new chat. The picker entry persists after shutdown. See [VS Code registration and troubleshooting](docs/vscode.md) for removal, automatic switching and the speed meter.

### 2B. OpenCode

Open or create `~/.config/opencode/opencode.json`. For a new file, use this example. If you already have providers, merge only the `badger-flash` entry into the existing `provider` object. Replace the example port and model ID everywhere they appear, including the key filename.

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "badger-flash": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Badger Flash",
      "options": {
        "baseURL": "http://127.0.0.1:18107/v1",
        "apiKey": "{file:~/.config/badger-inference/Jundot-Qwen3.8-Flash-Next-oQ4e-mtp.key}"
      },
      "models": {
        "Jundot-Qwen3.8-Flash-Next-oQ4e-mtp": {
          "name": "Jundot-Qwen3.8-Flash-Next-oQ4e-mtp",
          "tool_call": true,
          "limit": { "context": 65536, "output": 8192 }
        }
      }
    }
  }
}
```

Badger creates the key file when you start the server. Keep the file reference in the config and keep the key private. If you set `BADGER_HOME`, point the reference to the key in that directory. The limits above are conservative Flash Next Q4 client settings. For other models match tool support and token limits to the [registered profile](docs/configuration.md).

From the project folder you want OpenCode to work in, check that it sees the model, then start a session.

```sh
opencode models badger-flash
opencode -m badger-flash/Jundot-Qwen3.8-Flash-Next-oQ4e-mtp
```

The part before the slash is the OpenCode provider ID. The part after it is the Badger model ID. Try the same arithmetic prompt to verify generation.

### Connection checks

From a terminal, replace `18107` with the port from `./badger profiles`.

```sh
curl -fsS http://127.0.0.1:18107/ready
curl -fsS http://127.0.0.1:18107/v1/models
```

A manager reporting `loaded: false` is waiting for a request. For a refused connection, check the server and port. For a 401, check that the key file belongs to the selected model. For an unknown model, compare the requested ID with the one returned by `/v1/models`. Other OpenAI-compatible clients use the same base URL ending in `/v1`, the model ID and the local key.

## How it works

```mermaid
flowchart LR
    A[Local checkpoint] --> B[Header validation and RAM plan]
    B --> C[Model adapter]
    D[CLI or local chat API] --> C
    C --> E[MLX Python]
    C --> F[Swift worker]
    E --> G[Metal GPU]
    F --> G
    H[SSD expert or n-gram rows] --> E
    H --> F
```

The pinned environment supports experimental [standalone DeepSeek V4.1](docs/configuration.md#deepseek-v41-backends) and Inkling. V4.1 DSpark uses the embedded draft weights, Badger’s SSD pager and MLX-VLM. The oMLX model folder is an optional discovery source. See [standalone DSpark setup and measurements](docs/standalone-dspark.md).

## Benchmarks | Badger, oMLX and Splash

### Native Flash Next Q4 performance

**Native Badger reached 191.39 tokens/s and passed all six browser checks on the first attempt** in an OpenCode subscription test with Jundot Qwen3.8 Flash Next Q4. Splash finished that task about 24 seconds sooner. In a separate run, Badger finished first despite decoding more slowly because it generated 1,811 fewer tokens.

These are historical paired tests on an M5 Max with 128 GiB. We tested oMLX in VS Code and Splash in OpenCode. Compare engines within a row. Client overhead, model settings and builds differ between experiments. Decode speed measures generation. Task time also includes prompt processing, tools and any repairs.

### OpenCode subscription prompt

The [pricing page task](docs/benchmark-pricing-page.txt) requires three files and six offline Playwright checks. Both engines used a 95 GB memory budget, DFlash2, compact mode and thinking off. Each row shows one pair of runs. Times end at the final response. Both engines passed all checks in each pair shown.

| Native Badger configuration | Badger tokens/s | Splash 1.9.3 tokens/s | Badger time | Splash time | Repairs, Badger / Splash |
|---|---:|---:|---:|---:|---:|
| [Eight verification rows](native/flash-next/RESULTS.md#agent-turns-and-repeated-code) | **191.39** | 212.69 | 101.56 s | **77.66 s** | 0 / 1 |
| [History-assisted drafting](native/flash-next/RESULTS.md#history-assisted-verification) | **191.10** | 199.52 | **79.50 s** | 82.12 s | 1 / 1 |
| [Optimized Q4 projections](native/flash-next/RESULTS.md#subscription-comparison-after-the-kernel-change) | 172.98 | 210.95 | 103.58 s | **94.66 s** | 0 / 0 |
| [Experimental branch fallback](native/flash-next/RESULTS.md#subscription-test-with-compact-branch-fallback) | 186.66 | 216.06 | 106.49 s | **78.30 s** | 1 / 0 |

These experimental Swift runs used approximate verification with ten experts on the first row and five on later rows. This can change output. A separate [16-row experiment](native/flash-next/RESULTS.md#agent-turns-and-repeated-code) reached 188.17 tokens/s but failed billing persistence after two repairs. For all ten experts throughout, choose [`--preset fast`](docs/flash-presets.md#setup). Its performance may differ.

**Which backend generated the tokens?** In a separate [OpenCode backend comparison](docs/flash-splash.md#measurements-on-31-december-2026), standalone Splash reached 225.8 tokens/s and finished in 75.37 s. Badger using Splash Metal reached 229.1 and 227.5 tokens/s, finishing in 66.64 and 78.98 s. Those two runs used Splash for inference. The table above measures Badger’s own Swift and Metal worker against Splash.

### VS Code Agent coding suite

The [five-task campaign](docs/alpha-benchmarks.md) used Flash Next Q4 and included four attempts per task per engine. Badger passed **14 of 20** attempts and oMLX passed **10 of 20**. Badger finished first in **6 of 8** pairs where both passed. Median estimated decode speed across all attempts was 61.0 tokens/s for Badger and 57.4 for oMLX.

| Task | Badger passes | oMLX passes | Pairs both passed | Badger median time | oMLX median time |
|---|---:|---:|---:|---:|---:|
| Subscription pricing page | 3/4 | 3/4 | 2 | 425.9 s | **401.8 s** |
| Swift cache | 2/4 | 2/4 | 1 | **116.0 s** | 163.7 s |
| Python ledger | 2/4 | 0/4 | 0 | — | — |
| JavaScript task pool | 4/4 | 3/4 | 3 | **67.5 s** | 72.4 s |
| SQL retention | 3/4 | 2/4 | 2 | **118.1 s** | 124.2 s |

Times include approval waits and use only pairs where both passed. Two attempts included screen-lock delays. The [full report](docs/alpha-benchmarks.md#attempt-details) includes failures and incomplete runs. The small sample and different output lengths limit conclusions about general performance.

### Large models with SSD offloading

Badger ran **Muse Spark Open 816B-A42B** on a 128 GiB M5 Max by keeping the base model in memory and loading routed experts from SSD. The indexed checkpoint occupies 260.26 GB. Both Muse configurations used a **110 GB** RAM target. The [example profile](examples/models.json) ships with **100 GB**.

These historical runs compared two models served by Badger. Each request returned a proposed file creation call. The test client inspected the arguments in memory without writing files. Each condition ran once, outside the editor. The first two rows measure copying supplied code. The last two show total time and decode speed for writing a new Python function.

| Local API task | Muse baseline | Muse optimized | DeepSeek V4.1 Flash Q4 |
|---|---:|---:|---:|
| Copy supplied Python after a short coding prompt | 35.79 s | 30.77 s | 27.15 s |
| Repeat the same copy immediately | 15.35 s | 8.29 s | 3.58 s |
| Write a new clamp function, including model startup | — | 40.62 s | 39.19 s |
| Same function, decode speed | — | 4.52 tokens/s | 14.54 tokens/s |

Each clamp implementation passed **1,377 integer cases**. The [full comparison](docs/muse-spark.md#january-1-2027-comparison-on-the-m5-max) records prompt timing, model settings and limitations. It predates the standalone DeepSeek runtime. See the [standalone DSpark measurements](docs/standalone-dspark.md#local-results) for the pinned Python build.

### Muse Spark optimization results

The optimized profile cut elapsed time by **14% on the first copy** and **46% on the repeat**. Warm decode rose from 6.33 to 11.80 tokens/s, an **86% increase**. Spark accepted 71 of 77 proposed tokens on each copy (92.2%). New code offered fewer matches. DeepSeek still decoded the new function faster.

### Optimization support by model

| Capability | Where it runs | Configuration |
|---|---|---|
| M5 tensor acceleration | Flash Next Q4 draft and output heads | [Fast presets](docs/flash-presets.md#what-the-m5-presets-enable). Muse’s grouped Q2 kernel is experimental and off in the measured profile. |
| Branching and adaptive verification | Flash Next and Muse can verify alternate continuations. DeepSeek can adapt verification width. | [Flash Next presets](docs/flash-presets.md), [Muse profile](docs/muse-spark.md#vs-code-speed-profile), [DSpark options](docs/standalone-dspark.md#run) |
| Predictive SSD reads | The optimized Muse profile stages up to two expert rows per layer. | [Muse reader settings](docs/muse-spark.md#vs-code-speed-profile). Standalone DeepSeek leaves predictive prefetch off by default. |
| Neural drafting | Flash Next supports DFlash2 and DeepSeek supports DSpark. | [DFlash2 setup](docs/flash-presets.md#setup) or [DSpark setup](docs/standalone-dspark.md#run). The [Glimmer experiment](docs/muse-spark.md#optional-experiments) slowed Muse on this machine. |
| Compact Agent mode | Flash Next, Qwen3-Next, Muse Spark and DeepSeek V4.1 | [Enabled by default for tool chats](#compact-agent-mode) |
| Automatic model switching | One managed server at a time | [Run the manager](docs/vscode.md#automatic-model-switching). The first request loads the selected model. |
| Dynamic RAM management | Muse adjusts its expert cache as memory pressure changes. | [Set a RAM target](docs/muse-spark.md#vs-code-speed-profile) |

## Benchmark guides

**Subscription prompt test** and **sub prompt test** both use the [SaaS pricing-page prompt](docs/benchmark-pricing-page.txt) verbatim, with the [shared Playwright verifier](tools/pricing/verify.cjs) for every engine. Follow the [subscription test procedure](docs/benchmark-template.md#subscription-prompt-test).

**Todo app benchmarks** use the [standard prompt](docs/benchmark-prompt.txt) verbatim. Follow the [timing procedure](docs/benchmark-template.md#standard-todo-app-benchmark-prompt) for comparable results.

For Badger versus oMLX DeepSeek comparisons, use the [standard four-case OpenCode suite](docs/deepseek-suite.md) and report all cases, including failures.

**Optimizing another model?** Start with the [optimization playbook](docs/optimization-playbook.md), copy the [benchmark template](docs/benchmark-template.md) and check the [evidence review](docs/optimization-validation.md) for published sources, local measurements and limits.

For the model-specific tuning and test procedure, see the [architecture guide](architecture.md), [Flash Next measurements](native/flash-next/RESULTS.md) and [Muse Spark runbook](docs/muse-spark.md). The [stream benchmark](examples/benchmark_stream.py) works across local Badger text aliases.

For large Muse checkpoints, the [native reader and verified edit guide](native/muse/README.md) covers the optional build, `--muse-draft 6`, fallback switches and measured rates for new code and small edits.

## Flash Next Q4 launch presets

Run `./badger presets` to list the modes. **On M5, use `fast` for full-expert coding** once you have the separate DFlash2 checkpoint. Use `normal` with the built-in draft. The Q8 draft in `fast` leaves the main model at Q4. These presets apply only to Flash Next Q4. Choose one server command at a time.

| Command | When to use it |
|---|---|
| `./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --preset normal --vscode` | Built-in MTP with all ten experts. No separate draft required. |
| `./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --preset fast --vscode` | M5 with DFlash2 Q8 and all ten experts. |
| `./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --preset fastest --vscode` | M5 with DFlash2 Q8 and five experts on later rows. **Approximate. Output can change.** |

The [launch guide and optimization notes](docs/flash-presets.md) cover setup, memory, measurements and experimental options. The same `--preset` names work with `plan` and `run`. Omitting the option preserves the existing defaults and manual flags.

For Flash Next Q4, `./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --splash` selects the optional [Splash Metal backend](docs/flash-splash.md) with Badger compact mode. It needs the local 1.9.3 release and draft. Add `--splash-api` for the upstream API and scheduler.

Flash Next Q4 can use [DFlash2 parallel drafting](native/flash-next/README.md#dflash2-on-flash-next-q4) with full target verification. Pass `--dflash2 DIR` to select a local draft. The default remains MTP.

For Flash Next Q8 or Q4, see [predictive SSD reads and independent ANE drafting](docs/flash-ssd.md) for the opt-in MLX pager and measured results.

## Start here

**VS Code automatic switching** — When the [Badger manager](docs/vscode.md#automatic-model-switching) is running, select a model under **Badger** and send a message. The manager loads it on demand and frees the previous model after any active response. Run `./badger manager` for foreground use on registered profile ports. If the login agent is already running, skip the standalone server commands below.

### Compact agent mode

Badger enables compact mode by default for tool-enabled chats on Flash Next, Qwen3-Next, Muse Spark and DeepSeek V4.1. Muse uses a shorter [tool guide](docs/muse-spark.md#vs-code-speed-profile). Qwen and DeepSeek use the same default guidance across tasks and programming languages. It asks agents to respect scope, use exact workspace paths and tool parameters, reuse existing abstractions and group related edits when safe. Web-specific helpers are opt-in. The guidance asks for a normal and edge case review before editing, direct edits when sufficient context is available, and reuse of verification results.

In automatic tool mode, compact Qwen also checks the immediately preceding single tool result. It can suppress an identical denied call or a redundant check with an explicit stop-on-pass or repair-before-retry instruction. Badger gives the model one chance to choose a different action, then reports a skipped duplicate if necessary. A new user turn, intervening edit or required tool call bypasses this check. DeepSeek gets the guidance and stable tool ordering only.

Compact mode sets no code-length targets or preferred file count. Model and client output limits still apply. Requested checks, accessibility and design remain part of the task. Plain chats receive no compact guidance. To disable it for a session, run `./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --no-compact-agent --vscode`. The startup log shows the selected mode.

### Muse Spark

For the measured 110 GB setup, follow the [Muse speed profile](docs/muse-spark.md#vs-code-speed-profile). The command below uses your saved profile.

Before launching Muse in the foreground, stop any other inference server that is using the available memory or the same port. Run this command from the repository root.

```sh
./badger serve staccs-Muse-Spark-Open-816B-A42B-lecore-mlx --vscode
```

Select **staccs-Muse-Spark-Open-816B-A42B-lecore-mlx (Badger)**. Use Ask for chat or Agent for a tool-assisted task. Keep manual permissions enabled.

## Choosing a loading mode

Use [automatic optimization](docs/automatic-optimization.md) to select compatible paging and compute paths. Preview the actual alias, then launch it. These options apply only to this process.

```sh
./badger plan staccs-Muse-Spark-Open-816B-A42B-lecore-mlx --ram-gb 100 --optimize auto
./badger serve staccs-Muse-Spark-Open-816B-A42B-lecore-mlx --ram-gb 100 --optimize auto --vscode
```

For a capacity estimate with the same architecture and Q4 routed experts, use `./badger plan staccs-Muse-Spark-Open-816B-A42B-lecore-mlx --ram-gb 100 --estimate-q4`. It reads metadata only and leaves the original weights unchanged.

`auto` is the default. It chooses resident when the full weights and estimated runtime fit the target and available memory. Otherwise it chooses hybrid if the base model and working space fit. A failed safety check stops startup. Run one server at a time on this Mac.

```sh
./badger list --by-size
./badger plan NexVeridian-Qwen3-Coder-Next-8bit --ram-gb 100
./badger plan staccs-Muse-Spark-Open-816B-A42B-lecore-mlx --ram-gb 100
```

Choose one launch command. The VS Code picker uses each model's alias in either mode.

```sh
./badger serve NexVeridian-Qwen3-Coder-Next-8bit --mode auto --ram-gb 100 --vscode
# Or, after stopping Qwen
./badger serve staccs-Muse-Spark-Open-816B-A42B-lecore-mlx --mode hybrid --ram-gb 100 --vscode
```

Use `--mode resident` to require a full load. Check the running mode with `./badger status NexVeridian-Qwen3-Coder-Next-8bit`. Running `plan` while a server holds memory estimates a second load. See [mode settings and estimates](docs/configuration.md#loading-modes).

## Which name do I type?

For new profiles, use **`Publisher-Checkpoint`** for oMLX downloads and **`OBadger-Model-4bit`** for our own 4-bit conversions. For example, `NexVeridian-Qwen3-Coder-Next-8bit` identifies the original and `OBadger-Qwen3-Coder-Next-4bit` identifies the local conversion. Preview a new name with `./badger auto-add /path/to/checkpoint --dry-run`. See [model naming and provenance](docs/configuration.md#model-naming-and-provenance) for the rules and existing aliases.

Run `./badger list --configured` and copy the **ALIAS** column. For instance, the checkpoint `Qwen3-Coder-Next-8bit` has alias `NexVeridian-Qwen3-Coder-Next-8bit`. Use `./badger status NexVeridian-Qwen3-Coder-Next-8bit` in Terminal and select **NexVeridian-Qwen3-Coder-Next-8bit (Badger)** in VS Code. If the server is already running, do not launch a second copy. Refresh the provider with `./badger vscode NexVeridian-Qwen3-Coder-Next-8bit` if needed.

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
| [`Jundot-Qwen3.8-Flash-Next-oQ4e-mtp`](native/flash-next/README.md) | Jundot Qwen3.8-Flash-Next-oQ4e-mtp | 107.67 GB | 38.82 GB including 32 GB mapped PLE | 100 GB | 18107 | Ask or Agent with Swift Metal and MTP |
| `NexVeridian-Qwen3-Coder-Next-8bit` | NexVeridian Qwen3-Coder-Next-8bit | 84.66 GB | 2.51 GB | 100 GB | 18102 | Ask and Qwen3-Coder function calls |
| `staccs-Muse-Spark-Open-816B-A42B-lecore-mlx` | staccs Muse Spark Open 816B A42B lecore | 260.26 GB | 10.62 GB | 100 GB | 18101 | Ask and function calls |

For the [DeepSeek V4.1 breakdown](docs/deepseek-glm.md#checkpoint-specifications-and-memory), treat mapped Engram, routed experts and optional draft weights separately. The 110 GB target is shared between the expert cache and the rest of the runtime.

These historical profiles passed live inference tests on the development Mac. Profiles, ports and runtimes vary by installation. Qwen3 MoE, Mixtral and GLM4 MoE have experimental MLX-LM adapter entries and still require checkpoint-level validation. A shared family name alone cannot establish compatibility.

## Everyday commands

Run these in another Terminal from the project directory while serving.

```sh
./badger status staccs-Muse-Spark-Open-816B-A42B-lecore-mlx
./badger set-ram staccs-Muse-Spark-Open-816B-A42B-lecore-mlx 80
./badger set-ram staccs-Muse-Spark-Open-816B-A42B-lecore-mlx 100
python3 examples/client.py staccs-Muse-Spark-Open-816B-A42B-lecore-mlx --stream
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
./badger verify NexVeridian-Qwen3-Coder-Next-8bit
./badger run NexVeridian-Qwen3-Coder-Next-8bit "What is the capital of Italy? One word." --tokens 8
```

The first command uses small synthetic fixtures. The other two use real weights and require Metal. Stop other heavy models first. `verify` compares the first paged expert bank against the whole bank on the same inputs. It does not prove full-model equivalence.

This repository contains source, test fixtures generated at runtime and documentation. Weights and credentials remain outside Git. Model downloads require an explicit command. Badger leaves the oMLX application unchanged.

## Development and Contributing

See the [contributing guide](CONTRIBUTING.md) for setup and testing. The [architecture guide](architecture.md) explains how Badger loads weights and serves requests.

### Extending Badger with Codex

Open the repository root in Codex and describe the feature, model or optimization you want to add. Include your hardware, memory budget and how you'll judge success. For example, you could ask for a new model adapter.

> Add support for [Hugging Face publisher/model] on [Mac chip and RAM]. Check whether an existing adapter fits, profile the bottlenecks and apply the relevant optimizations. Run the test suite and compare cold and warm performance on the same task. Report correctness, peak memory and completion time.

The [new model walkthrough](docs/optimization-playbook.md#add-a-model-with-codex) includes a more detailed prompt. Use the [benchmark suite](docs/agent-suite.md) to check how changes affect different coding tasks. Codex is optional for development and isn't required to run Badger.
