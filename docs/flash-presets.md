# Flash Next Q4 launch presets and optimization notes

Use **fast** for M5 coding sessions when you want all ten experts. Use **fastest** to try the reduced-expert configuration used in the VS Code speed work. Use **normal** for a baseline or when the separate DFlash2 draft is unavailable.

| Preset | Draft | Target experts per row | Estimated working set |
|---|---|---|---:|
| `normal` | Built-in MTP, depth 4 | 10 throughout | 90.88 GB |
| `fast` | DFlash2 Q8, automatic width | 10 throughout | 93.62 GB |
| `fastest` | Same as fast | 10 on the anchor, 5 on later rows | 93.62 GB |

These estimates use the local Jundot Flash Next Q4 checkpoint, a 131,072-token total window and zero preloaded embedding shards. The M5 presets keep extra packed projections in memory. Reducing the expert count saves computation while the same weights stay loaded. Use `plan` to check your configuration.

**Fastest uses approximate verification.** The anchor is the already confirmed token at the start of a cycle. On subsequent rows, the target uses five routed experts and renormalizes their weights. That can change the next token and all following output. Even the full-expert presets can differ because verification widths and GPU reductions affect rounding. The names describe configurations. Measure your workload before choosing a default.

## Setup

Start at the repository root on Apple Silicon. Follow the [installation and registration steps](../README.md#quick-start) first. The examples use the Jundot Q4 profile and a 95 GB target on a 128 GiB Mac. Substitute the alias printed by `./badger profiles` if you registered a custom name. The separate mlx-community Q8 target cannot use these presets.

### Prepare fast mode on M5

Build the Swift worker once with Xcode and Metal tooling. The fast presets also require the pinned [DFlash2 draft](../native/flash-next/README.md#dflash2-on-flash-next-q4). This is a separate 1.21 GB download. Skip the download if you already have it. Badger checks the file hash and packs draft projections to Q8 in memory. The target stays Q4.

```sh
./native/flash-next/build
./badger profiles
./badger presets
model=Jundot-Qwen3.8-Flash-Next-oQ4e-mtp
draft="$HOME/.cache/badger-inference/flash-next-dflash2"
mkdir -p "$draft"
if [ ! -f "$draft/model.safetensors" ]; then
  curl -fL --retry 2 https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/resolve/99c1a314258760758f7a3a0a40172da1029d7289/model.safetensors \
    -o "$draft/model.safetensors.part" && mv "$draft/model.safetensors.part" "$draft/model.safetensors"
fi
./badger plan "$model" --preset fast --ram-gb 95
```

Check that the estimate fits and the plan reports DFlash2 and adaptive verification. If the draft is unavailable, use `--preset normal` for both planning and serving. If the estimate exceeds available memory, unload other engines and recheck the plan before launching.

### Start a foreground server

Use one server per port. If the [on-demand manager](vscode.md) already owns the port, use the manager instructions below or stop it before starting a foreground server.

```sh
./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --preset fast --ram-gb 95 --vscode
```

Wait for **Badger ready**. Open a fresh VS Code Agent chat and select **Jundot-Qwen3.8-Flash-Next-oQ4e-mtp (Badger)**. The alias, port, key and VS Code entry stay the same across presets. Use the [Badger status bar](vscode.md#token-speed-in-the-status-bar) for decode speed.

In a second terminal, run `./badger status Jundot-Qwen3.8-Flash-Next-oQ4e-mtp` to check the active preset and process. The preset line appears for servers started with the new option. To switch, stop a foreground server with Control-C and launch the next preset. A running worker already holds much of the available RAM. A second plan can fail even when the first server fits.

For a one-off request with the server stopped, use either command.

```sh
./badger run Jundot-Qwen3.8-Flash-Next-oQ4e-mtp "Write a small Swift CSV parser" --preset normal --tokens 512
./badger run Jundot-Qwen3.8-Flash-Next-oQ4e-mtp "Write a small Swift CSV parser" --preset fast --tokens 512
```

### Start through the manager

Merge this entry into `~/.config/badger-inference/manager.json` and use a saved profile with sufficient RAM. Preserve other entries. The manager supplies a private worker port.

```json
{
  "Jundot-Qwen3.8-Flash-Next-oQ4e-mtp": {
    "args": ["--preset", "fast"]
  }
}
```

Register once with `./badger vscode Jundot-Qwen3.8-Flash-Next-oQ4e-mtp`. [Restart the manager](vscode.md) after changing settings. Select the model in a fresh VS Code chat and send a message to load it. Check the preset with `./badger status Jundot-Qwen3.8-Flash-Next-oQ4e-mtp`.

### Launch options

Use the installed CLI for the complete option list, including backend-specific arguments. Some flags are shared across models. The planner rejects incompatible combinations.

```sh
./badger presets
./badger plan --help
./badger run --help
./badger serve --help
./badger set-ram --help
```

| Option | Purpose |
|---|---|
| `--preset normal`, `fast`, `fastest` | Choose one configuration from the table above. Omit for manual tuning. |
| `--mode auto`, `--optimize auto` | Let Badger select compatible placement and kernels. |
| `--ram-gb N`, `--output-tokens N` | Override the RAM target or output budget for this invocation. |
| `--dflash2 DIR` | Supply an existing draft directory for fast or fastest. |
| `--reasoning-effort low`, `medium`, `xhigh` | Enable thinking when serving. Omit to keep thinking off. |
| `--compact-agent`, `--no-compact-agent` | Control prompt guidance for tool chats independently of GPU optimizations. |
| `--vscode` | Register the foreground server with VS Code after startup. Omit for API-only use. |
| `--tokens N` | Limit generation for a one-off `run`. |
| `BADGER_PROFILE=0` or `1` | Prefix a launch command with this environment variable to control profiling output. |

To save a 95 GB target and keep all 128 n-gram shards mapped with zero preloaded shards, run the following once. This changes the saved profile for the next start. The OS may cache frequently accessed pages. Use `--ple-shards` from 0 to 128 to preload more shards, then recheck the plan before serving.

```sh
./badger set-ram Jundot-Qwen3.8-Flash-Next-oQ4e-mtp 95 --ple-shards 0
./badger plan Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --preset fast
```

### Manual experiments

Omit `--preset` when testing these alternatives. Change one at a time against a known baseline.

| Path | Options |
|---|---|
| Embedded draft | `--mtp-depth 0` through `6`. Zero disables MTP. Use separately from DFlash2. |
| DFlash2 verification | `--dflash2 DIR` with `--verify-rows auto`, `all` or `measured` for adaptive, fixed or measured width. |
| M5 kernels | `--m5-matmul draft`, `heads` or `full`, `--draft-q8`, `--draft-shortlist`, `--paired-experts`, `--m5-experts`, `--wide-verify`. See [kernel prerequisites](../native/flash-next/README.md). |
| [Batching and ANE](qwen-batching.md#flash-next-q4) | `--max-concurrent-requests 1` through `4`, `--ane-layers N`. |
| [SSD expert paging](flash-ssd.md) | `--ane-prefetch 0` or `4` through `8`, optional `--ane-draft`. This changes expert placement separately from the default mapped n-gram table. |
| [Splash](flash-splash.md) | `--splash` or `--splash-runtime DIR`, optional `--splash-api`. Use the Splash guide for cache, memory, precision and scheduling controls. |

### Compatibility and defaults

- `--preset` applies to one invocation of `plan`, `run` or `serve`. It leaves the saved model profile and the parent shell unchanged. Omit it for the existing manual workflow. The usual Flash Next Q4 launch uses MTP depth four.
- `fast` and `fastest` look in `~/.cache/badger-inference/flash-next-dflash2`. Supply `--dflash2 /path/to/draft` to use another local directory containing the verified `model.safetensors`.
- `--ram-gb`, `--output-tokens` and the server's `--reasoning-effort` still work. Thinking defaults to off. For Flash Next, keep the placement setting at `--mode auto`.
- Compact **Agent prompts** are on by default for tool chats. Pass `--no-compact-agent` to disable that guidance. Compact **recurrent checkpoints** save state inside the model. The **compact branch fallback** is a separate experiment and is off in all presets.
- Presets use one native Swift request at a time. Use manual launches for Splash, batching, ANE, SSD paging, custom verification widths or other kernels. If a shell export contradicts a preset, Badger names the variable to unset. For example, run `unset BADGER_TAIL_EXPERTS` before switching to `fast`.

## What the M5 presets enable

Both presets expand to `--verify-rows auto --paired-experts --m5-matmul heads --draft-q8 --draft-shortlist` with the local DFlash2 directory. The [preset definitions](../badger_inference/flash_presets.py) supply the worker settings and the [memory planner](../badger_inference/adapters/flash_next.py) accounts for the extra tiled weights. The table lists the enabled switches without their common `BADGER_` prefix.

| Area | Worker switches | What changes |
|---|---|---|
| [Draft and vocabulary](../native/flash-next/README.md#vector-q4-and-draft-candidate-selection) | `TILED_HEAD`, `WIDE_SHORTLIST`, `DRAFT_TOPK` | Pack draft projections to Q8, use M5 tiled heads and rank candidates in FP32 on the GPU. The draft scores a wider shortlist while the target checks the full vocabulary. |
| [Input projections](../native/flash-next/README.md#tiled-q8-inputs-and-confidence-reranking) | `TILED_INPUTS` | Prepare 36 recurrent and 12 attention input projections once. Use M5 tensor multiplication for eligible six- to eight-row blocks. Keep the fused recurrent output path. |
| [Routed experts](../native/flash-next/README.md#hybrid-experts-recurrent-fusion-and-measured-tree-scheduling) | `COLUMN_MOE`, `HYBRID_MOE`, `VECTOR_Q4` | Group routes by expert. Share Q4 reads across matching rows, use aligned vector loads, and share work across four output columns for the final 128 inputs of the down projection. |
| [Dispatch and state](../native/flash-next/README.md#direct-metal-verification) | `DIRECT_METAL`, `FUSED_RESIDUAL`, `COMPACT_DELTA`, `COMPACT_THREE` | Encode verification directly in Metal, fuse residual updates and store compact recurrent checkpoints from three rows. Restore only committed state. |
| [Width and ranking](../native/flash-next/README.md#tiled-q8-inputs-and-confidence-reranking) | `TRIM_DRAFT`, `COLUMN_COST`, `CONFIDENCE_RERANK` | Compare predicted acceptance with row cost, trim low-value proposals and use verified history to resolve close choices. Respect stop tokens and remaining output. |
| [Branching](../native/flash-next/README.md#adaptive-verification-with-one-alternative) | `ADAPTIVE_FORK` | Consider one alternative with its own continuation. Verify both paths together when justified by measured cost. Each neural path has up to seven proposals plus the anchor. Standard packed trees use up to 12 rows. |
| [History](../native/flash-next/README.md#blending-history-and-neural-proposals) | `DFLASH_LOOKUP`, `BLEND_LOOKUP`, `WIDE_LOOKUP` | Compare a matching span with the neural draft. A strong history match can skip the draft and verify 15 copied tokens plus the anchor. |
| [Agent turns](../native/flash-next/README.md#resuming-agent-turns-on-m5) | `AGENT_RESUME`, `BLOCKED_QSA`, `DRAFT_KV` | Reuse committed target and draft state across tool calls, split long-context attention selection into blocks and combine draft cache updates. |
| [Expert count](../native/flash-next/RESULTS.md#reducing-expert-work-during-verification) | `TAIL_EXPERTS` | Set to 10 for fast and 5 for fastest. The older relaxed token-margin option `BADGER_FLASH_FAST` stays off. |

The adaptive worker also enables fused draft convolution by default. M5 presets default to `BADGER_PROFILE=1`. Set `BADGER_PROFILE=0` to silence the extra per-request counters. The [worker guide](../native/flash-next/README.md#profiling-gpu-stages-on-flash-next-q4) explains how to separate GPU stage time from normal execution time.

## What the measurements showed

These are separate experiments on a 40-core M5 Max with 128 GiB. They used different prompts and builds. They do not establish a speed guarantee for the presets.

| Experiment | Result and decision |
|---|---|
| [Ten versus five later experts](../native/flash-next/RESULTS.md#streaming-performance) | With trimming, pooled speed rose from 160.33 to 176.28 tokens/s. The five-expert run matched none of the 12 original control texts. Keep this approximation explicit. |
| [M5 matrix multiplication](../native/flash-next/RESULTS.md#m5-tensor-multiplication) | Heads reached 129.66 tokens/s and matched all six control texts. Full tensor verification reached 128.53 and matched two. Use heads. |
| [Shared Q4 reads](../native/flash-next/RESULTS.md#grouped-q4-projections) | Down projection time fell from 3.266 to 3.136 ms per cycle. The whole-cycle difference was small. The kernel checks matched the reference bit for bit. |
| [Adaptive branching](../native/flash-next/RESULTS.md#controlled-badger-runs) | Pooled speed rose from 231.72 to 234.71 tokens/s on four coding workloads. Individual results varied. |
| [Compact branch fallback](../native/flash-next/RESULTS.md#compact-branch-fallback) | The fallback improved tokens per cycle from 6.76 to 6.86 but reduced pooled speed from 226.76 to 222.90 tokens/s. Leave it disabled. |
| [Subscription task without fallback](../native/flash-next/RESULTS.md#subscription-comparison-after-the-kernel-change) | The configuration behind fastest reached 172.98 tokens/s against Splash at 210.95. Both passed on the first attempt. |
| [Subscription task with fallback](../native/flash-next/RESULTS.md#subscription-test-with-compact-branch-fallback) | Badger reached 186.66 tokens/s and passed after one repair. Splash reached 216.06 and passed first try. Different outputs and repairs prevent attributing the difference between runs to branching alone. |

For the last subscription run, 6.27 timed tokens per cycle took 33.60 ms. At that acceptance rate, 200 tokens/s needs about 31.36 ms per cycle. Verification alone took 29.83 ms. Track both accepted tokens and cycle time when evaluating the next kernel change. Use the [shared subscription procedure](benchmark-template.md#subscription-prompt-test) for a fresh comparison.

## Other experiments and execution paths

| Work | Where to find the implementation notes and results |
|---|---|
| Parallel requests and Neural Engine work | [Continuous batching and shared-expert prefill](qwen-batching.md#flash-next-q4), [independent drafting, route prediction and shared experts across layers](qwen-batching.md#flash-next-neural-engine-trials) |
| SSD loading and cache management | [Four- to eight-layer lookahead with CPU scheduling and asynchronous reads](flash-ssd.md), [Swift Q8 expert paging](../native/flash-next/README.md#q8-with-ssd-expert-paging) |
| Alternative expert layouts | [Packed Q4](../native/flash-next/README.md#compact-checkpoints-packed-q4-and-draft-coverage), [interleaved weights](../native/flash-next/RESULTS.md#interleaved-q4-expert-weights), [column-parallel route planning](../native/flash-next/README.md#column-parallel-experts-and-planned-verification) |
| Wider verification and overlap | [Tree attention, recurrent state and draft overlap](../native/flash-next/README.md#experimental-branching-and-overlap), [measured trees](../native/flash-next/RESULTS.md#hybrid-experts-and-measured-trees), [persistent verification](../native/flash-next/README.md#persistent-verification-and-draft-lookahead) |
| Agent caching and prefill | [Prefix replay, cold prefill and disk checkpoints](../native/flash-next/README.md#reuse-between-agent-requests), [VS Code timing](vscode.md#token-speed-in-agent-chat) |
| Separate Splash backend | [Runtime, API, memory and scheduler controls](flash-splash.md). Use `--splash` separately from the native presets. |
