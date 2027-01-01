# Flash Next Q4 on Badger and standalone Splash

These are separate engines. Each loads its own copy of the target and draft weights. The comparison below uses independent local servers, one at a time.

## What changes in speculative decoding

The comparison uses [Splash 1.9.3](https://github.com/incoai/splash/tree/0f6074d4fb75d46f692ba410fe993916ae7b6cec) with Flash Next Q4 and the same DFlash2 weight file. The two engines run different numerical kernels. [Measurements](../native/flash-next/RESULTS.md#dflash2-acceptance) separate tokens per cycle from time per cycle.

| Decision | Splash 1.9.3 | Native Badger Swift |
|---|---|---|
| Proposals | [Ranks alternative continuations in a tree](https://github.com/incoai/splash/blob/1.9.3/runtime/metal/kernels/decode/sampling.metal#L1117-L1260). Its [target supports 16 rows](https://github.com/incoai/splash/blob/1.9.3/runtime/metal/abi/ExecutionGeometry.h#L4-L12), including the anchor. | Uses a single path by default. [Optional branching](../native/flash-next/README.md#experimental-branching-and-overlap) ranks up to three runner-up continuations within 16 rows including the anchor. Each path still has at most seven draft tokens. |
| Rollback | [Tree attention and recurrent state](https://github.com/incoai/splash/blob/1.9.3/docs/internals.md#L330-L337) isolate siblings and commit only the selected path. | A shared parent table drives fused Metal attention and recurrent updates. Separate path caches preserve sparse block selection, KV and n-gram histories. Only the selected prefix survives rollback. |
| Repeated text | [Lookup and learned acceptance](https://github.com/incoai/splash/blob/1.9.3/docs/internals.md#L1452-L1478) can supply candidates alongside neural guesses or skip drafting. | Optional `BADGER_DFLASH_LOOKUP=1` skips the draft on strong complete matches. Other rounds use the neural draft. |
| Draft vocabulary | [Recent tokens](https://github.com/incoai/splash/blob/1.9.3/runtime/model/DFlashDraft.cpp#L115-L134) determine which [Qwen vocabulary subset](https://github.com/incoai/splash/blob/1.9.3/runtime/model/QwenHybridLayout.hpp#L34-L39) is sufficient. | Full vocabulary by default or a fixed 65,536 common rows and 288 tail rows with `--draft-shortlist`. Both engines use the full target vocabulary. |
| GPU scheduling | [Overlaps host encoding with draft execution](https://github.com/incoai/splash/blob/1.9.3/docs/internals.md#L1428-L1438) and can start part of the next draft early. Eligibility depends on placement. | A [Metal trace](../native/flash-next/RESULTS.md#fused-tree-verification) confirmed overlapping GPU intervals for draft KV projections starting at target layer 45 (zero-based). The worker queues the next proposal before host rollback. Fixed width supports lazy IDs. Adaptive widths need a host confidence read. |
| Verification cost | [Automatic scheduling](https://github.com/incoai/splash/blob/1.9.3/server/serve_options.py#L1116-L1134) uses measured costs and learns acceptance across cycles. | `auto` uses a fixed cost model. `measured` updates timing and acceptance within a request. |

The tree can spend multiple rows on alternatives at the same depth. A lower accepted fraction can therefore accompany more emitted tokens per round. Neither the counters nor these runs isolate the speed contribution of an individual Splash feature.

## Measurements on 31 December 2026

M5 Max, 128 GiB, AC, 95 GB target, Jundot Q4e, one server at a time. [Subscription prompt procedure](benchmark-template.md#subscription-prompt-test), fresh OpenCode 1.19.6 processes, 65,536 client context and 16,384 output per call. Greedy, thinking off. All timed runs began with zero matching prompt tokens, allowed prefix reuse thereafter and excluded startup. The linked procedure's unchanged offline verifier passed preflight every time. Node 26.15.1, Playwright 1.66.1, Chromium 161.0.8219.4, verifier SHA-256 `fe0d509360cd41f224711fc9f7fa7388553d0ba97d2775fc427a77f87febc351`. No approval waits or editor. Shell limited to the verifier and its retry command. All completed runs passed all six groups.

| Frontend and engine | Compact | Output | Requests | Decode tokens/s | Three files (s) | Final reply (s) | Repairs |
|---|---|---:|---:|---:|---:|---:|---:|
| Badger Swift MTP 4 | Off | 13,705 | 8 | 127.3 | 113.62 | 128.15 | 0 |
| Badger Swift DFlash2 | Off | 13,902 | 9 | 126.0 | 111.97 | 128.96 | 0 |
| Splash 1.9.3 standalone | N/A | 13,165 | 7 | 225.8 | 60.55 | 75.37 | 0 |
| Badger Swift MTP 4 | On | 13,435 | 6 | 135.9 | 101.89 | 116.14 | 0 |
| Badger Swift DFlash2 | On | 12,625 | 9 | 128.7 | 99.86 | 121.77 | 1 |

### Native Badger bottleneck

On the three large file writes with compact mode enabled, Swift MTP delivered 4.56 tokens per round with 4.16 ms drafting and 28.98 ms verifying. Swift DFlash2 delivered 5.82 tokens with 6.20 ms drafting and 38.31 ms verifying. Reaching 200 tokens/s at that acceptance rate and draft cost leaves under 22.9 ms for verification and other overhead.

### Independent Swift kernel experiment

`BADGER_DFLASH_FUSED=1` enables a Swift DFlash2 Metal kernel that reads the dynamic filter coefficients in place and fuses the residual addition. Two repetitions per task on the same six short coding prompts gave 118.61 tokens/s with fusion and 116.53 without it. Average draft time fell from 5.35 to 4.92 ms while verification took 33.97 and 33.85 ms respectively. All six output strings matched. The two launches used different verification round counts (496 and 494), so leave this experimental option off unless testing it.

Badger's own frontend also accepts authenticated POST /v1/chat/completions/count_tokens using the same chat body and compact settings as generation.
