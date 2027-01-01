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

Run from the repository root. The presets require a configured Flash Next Q4 alias and the native Swift worker. The two M5 presets also need the [local DFlash2 weights and M5 build](../native/flash-next/README.md#dflash2-on-flash-next-q4). Badger validates the draft file before loading it. There is no automatic download.

```sh
./badger profiles
./badger presets
./badger plan flash-next --preset fastest
./badger serve flash-next --preset fastest --vscode
```

Wait for **Badger ready**. Open a fresh VS Code Agent chat and select **flash-next (Badger)**. The alias, port, key and VS Code entry stay the same across presets. Use the [Badger status bar](vscode.md#token-speed-in-the-status-bar) for decode speed.

In a second terminal, run `./badger status flash-next` to check the active preset and process. The preset line appears for servers started with the new option. To switch, stop a foreground server with Control-C and launch the next preset. A running worker already holds much of the available RAM. A second plan can fail even when the first server fits.

For a one-off request with the server stopped, use either command.

```sh
./badger run flash-next "Write a small Swift CSV parser" --preset normal --tokens 512
./badger run flash-next "Write a small Swift CSV parser" --preset fast --tokens 512
```

### Launch options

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
