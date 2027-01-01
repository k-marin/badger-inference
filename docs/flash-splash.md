# Flash Next Q4 with Splash Metal

```sh
./badger plan Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --splash
./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --splash
```

This selects the installed Splash 1.9.3 engine on this Mac. Badger owns the authenticated loopback endpoint, OpenAI chat requests, compact guidance, tool parser, streaming and speed meter. The external Metal process receives token IDs through local pipes. It runs the target and DFlash2, schedules verification by measured cost, keeps INT8 KV and uses INT8 prefill where supported. The runtime can reuse prefixes within the session. Automatic verification width and reduced precision can change generated text. Remove `--splash` to return to Swift MTP. Select only `--dflash2 DIR` for independent Swift DFlash2.

## What changes in speculative decoding

The comparison uses [Splash 1.9.3](https://github.com/incoai/splash/tree/0f6074d4fb75d46f692ba410fe993916ae7b6cec) with Flash Next Q4 and the same DFlash2 weight file. The two engines run different numerical kernels. [Measurements](../native/flash-next/RESULTS.md#dflash2-acceptance-and-splash) separate tokens per cycle from time per cycle.

| Decision | Splash 1.9.3 | Native Badger Swift |
|---|---|---|
| Proposals | [Ranks alternative continuations in a tree](https://github.com/incoai/splash/blob/1.9.3/runtime/metal/kernels/decode/sampling.metal#L1117-L1260). Its [target supports 16 rows](https://github.com/incoai/splash/blob/1.9.3/runtime/metal/abi/ExecutionGeometry.h#L4-L12), including the anchor. | Uses a single path by default. [Optional branching](../native/flash-next/README.md#experimental-branching-and-overlap) ranks up to three runner-up continuations within 16 rows including the anchor. Each path still has at most seven draft tokens. |
| Rollback | [Tree attention and recurrent state](https://github.com/incoai/splash/blob/1.9.3/docs/internals.md#L330-L337) isolate siblings and commit only the selected path. | A shared parent table drives fused Metal attention and recurrent updates. Separate path caches preserve sparse block selection, KV and n-gram histories. Only the selected prefix survives rollback. |
| Repeated text | [Lookup and learned acceptance](https://github.com/incoai/splash/blob/1.9.3/docs/internals.md#L1452-L1478) can supply candidates alongside neural guesses or skip drafting. | Optional `BADGER_DFLASH_LOOKUP=1` skips the draft on strong complete matches. Other rounds use the neural draft. |
| Draft vocabulary | [Recent tokens](https://github.com/incoai/splash/blob/1.9.3/runtime/model/DFlashDraft.cpp#L115-L134) determine which [Qwen vocabulary subset](https://github.com/incoai/splash/blob/1.9.3/runtime/model/QwenHybridLayout.hpp#L34-L39) is sufficient. | Full vocabulary by default or a fixed 65,536 common rows and 288 tail rows with `--draft-shortlist`. Both engines use the full target vocabulary. |
| GPU scheduling | [Overlaps host encoding with draft execution](https://github.com/incoai/splash/blob/1.9.3/docs/internals.md#L1428-L1438) and can start part of the next draft early. Eligibility depends on placement. | A [Metal trace](../native/flash-next/RESULTS.md#fused-tree-verification) confirmed overlapping GPU intervals for draft KV projections starting at target layer 45 (zero-based). The worker queues the next proposal before host rollback. Fixed width supports lazy IDs. Adaptive widths need a host confidence read. |
| Verification cost | [Automatic scheduling](https://github.com/incoai/splash/blob/1.9.3/server/serve_options.py#L1116-L1134) uses measured costs and learns acceptance across cycles. | `auto` uses a fixed cost model. `measured` updates timing and acceptance within a request. |

The tree can spend multiple rows on alternatives at the same depth. A lower accepted fraction can therefore accompany more emitted tokens per round. Neither the counters nor these runs isolate the speed contribution of an individual Splash feature.

## Local dependencies

Use the existing full Jundot Flash Next oQ4e target, auto placement and zero PLE preload. The shortcut expects these local paths under `~/.cache/badger-inference/`.

| Dependency | Path |
|---|---|
| [macOS 26 arm64 Splash CLI](https://github.com/incoai/splash/releases/tag/1.9.3) | `splash-1.9.3-arm64-macos26/` extracted release |
| [DFlash2 draft](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/tree/99c1a314258760758f7a3a0a40172da1029d7289) | `flash-next-dflash2/config.json` and `flash-next-dflash2/model.safetensors` |

Use a trusted release. Badger runs its packaged Python and engine. The tested archive SHA-256 was `d6af21edb269290b286c270b1e5f9e866561f49c56eb65f7e15e3ed6d1b19756`. The bridge pins the protocol by release manifest and checks both draft files by digest. For other locations replace `--splash` with `--splash-runtime DIR --dflash2 DIR`. First preparation hashes the local model and can take a minute. The upstream runtime creates local model metadata and temporary SSD caches. No model download is required at startup.

## Frontends

```sh
./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --splash --splash-api --max-concurrent-requests 2
```

This alternative hands the foreground process to the upstream Splash server. It uses the configured alias, port and key on loopback. Use its own Chat, Responses, Messages, completions, token counting, structured output and metrics endpoints. It owns scheduling and tool formatting. Badger compact mode, VS Code registration, status files, custom request fields and per-request Badger output caps do not apply. The total context is still bounded by the Badger profile. Pass `--vision` for compatible checkpoints. Use `--persistent-cache` only if you intend to retain prefix data on disk. Stop with Ctrl-C before switching modes.

Both modes accept `--kv-format int8|bf16`, `--activations auto|bf16`, `--verify-rows auto|all` and a serving `--gpu-share` percentage. In Badger mode one request runs at a time. GET /health and /ready check the process. Authenticated GET /metrics reports process-lifetime counters between requests. Decode throughput divides the sum of tokens after each first token by the sum of first-to-last token times, excluding failed generations. The speed file also contains these totals. Batch mode does not publish the serial counters.

## Memory and scheduling controls

Both Splash frontends accept these options. The pinned release interprets size and time units at startup. The Badger plan still estimates memory from the original profile and does not simulate Splash placement.

| Options | Effect |
|---|---|
| `--ple-memory 1G`, `--expert-memory 32G` | Set RAM for PLE rows and routed experts. Smaller budgets can increase SSD traffic. Use `off` to load the entire corresponding table or expert set if it fits. |
| `--ple-file-cache auto, on, off`, `--expert-file-cache on, off` | Control use of macOS file caching outside the engine memory budget. |
| `--state-format fp32` or `bf16`, `--cached-states int8` or `exact` | Select live and cached recurrent precision. Exact recurrent storage alone cannot guarantee repeatable text. |
| `--max-cache-disk 8G`, `--max-cache-disk-writes 100G`, `--cache-history-spacing 8192` | Bound SSD cache size, average daily writes and the interval between historical checkpoints. Use `--max-cache-disk 0` to disable SSD caching. |
| `--persistent-cache`, optionally with `--cache-dir DIR` | Retain encrypted prefix data across restarts with Splash's local key. Persistence is opt-in. |
| `--idle-release 30m` | Release memory after inactivity. The Badger frontend defaults to `off`. Reloading can increase first-token latency. |

With `--splash-api`, tune concurrent requests using `--queue-size`, `--request-timeout`, `--decode-share` and `--decode-gap`. A larger decode share gives active generations more time during a long prefill. A smaller gap shortens prefill slices.

```sh
./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --splash --splash-api --max-concurrent-requests 2 \
  --queue-size 8 --request-timeout 10m --decode-share 1 --decode-gap 50
```

## Measurements on 31 December 2026

M5 Max, 128 GiB, AC, 95 GB target, Jundot Q4e, one server at a time. [Subscription prompt procedure](benchmark-template.md#subscription-prompt-test), fresh OpenCode 1.19.6 processes, 65,536 client context and 16,384 output per call. Greedy, thinking off. All timed runs began with zero matching prompt tokens, allowed prefix reuse thereafter and excluded startup. The linked procedure's unchanged offline verifier passed preflight every time. Node 26.15.1, Playwright 1.66.1, Chromium 161.0.8219.4, verifier SHA-256 `fe0d509360cd41f224711fc9f7fa7388553d0ba97d2775fc427a77f87febc351`. No approval waits or editor. Shell limited to the verifier and its retry command. All completed runs passed all six groups.

| Frontend and engine | Compact | Output | Requests | Decode tokens/s | Three files (s) | Final reply (s) | Repairs |
|---|---|---:|---:|---:|---:|---:|---:|
| Badger Swift MTP 4 | Off | 13,705 | 8 | 127.3 | 113.62 | 128.15 | 0 |
| Badger Swift DFlash2 | Off | 13,902 | 9 | 126.0 | 111.97 | 128.96 | 0 |
| Splash 1.9.3 standalone | N/A | 13,165 | 7 | 225.8 | 60.55 | 75.37 | 0 |
| Badger Swift MTP 4 | On | 13,435 | 6 | 135.9 | 101.89 | 116.14 | 0 |
| Badger Swift DFlash2 | On | 12,625 | 9 | 128.7 | 99.86 | 121.77 | 1 |
| Badger with Splash Metal | On | 12,313 | 6 | 229.1 | 55.57 | 66.64 | 0 |
| Badger with Splash Metal, restart | On | 13,203 | 8 | 227.5 | 58.51 | 78.98 | 1 |

A first bridge attempt stopped before any generation due to a missing argument and is excluded. After fixing it, an arithmetic smoke test preceded the first integrated run. The second used a fresh server without a smoke request. Both integrated trials used context capacity 131,072 at the server, compared with 65,536 for standalone Splash. All prompts fit. Badger's pooled rate across both integrated trials was 25,502 decode tokens in 111.697 seconds, or 228.3 tokens/s. Whole-task time includes prefill, tool execution and browser verification. Different outputs and repairs limit elapsed-time comparisons.

### Bottleneck

For the three large file writes with compact mode enabled, Swift MTP delivered 4.56 tokens per round with 4.16 ms drafting and 28.98 ms verifying. Swift DFlash2 delivered 5.82 tokens with 6.20 ms drafting and 38.31 ms verifying. Even free drafting leaves Swift DFlash2 around 152 tokens/s at that acceptance rate. Reaching 200 with unchanged drafting needs verification below 22.9 ms before other overhead. Splash Metal under Badger delivered about 6.6 tokens per cycle and spent 28.7 ms per cycle on the complete decode step. These results isolate time by phase. They do not establish an individual gain from INT8, kernel fusion or scheduling alone.

The two-pass streaming suite in `native/flash-next/bench.py` generated six 384-token responses (HTML, Swift and CSV). Badger with Splash Metal pooled 174.0 tokens/s on this shorter workload. It produced about 4.9 tokens per cycle. In a separate two-lane Splash API check, 1,024 completion tokens took 3.37 s including prefill, about 304 tokens/s **combined**.

### Independent Swift kernel experiment

`BADGER_DFLASH_FUSED=1` enables a Swift DFlash2 Metal kernel that reads the dynamic filter coefficients in place and fuses the residual addition. Two repetitions per task on the same six short coding prompts gave 118.61 tokens/s with fusion and 116.53 without it. Average draft time fell from 5.35 to 4.92 ms while verification took 33.97 and 33.85 ms respectively. All six output strings matched. The two launches used different verification round counts (496 and 494), so leave this experimental option off unless testing it.

Badger's own frontend also accepts authenticated POST /v1/chat/completions/count_tokens using the same chat body and compact settings as generation.
