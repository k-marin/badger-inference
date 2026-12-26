# DeepSeek expert allocation · 26 December 2026

## What changed

The [cache policy](../badger_inference/adapters/deepseek_cache.py) can learn a per-layer allocation from the first 256 verification groups on each layer. It counts each distinct requested expert once per group and holds at most 384 counters per layer. Counts remain in this server process. It does not learn weights, store output, or bypass target routing. This experiment learns how much space a layer needs. It does not try to predict the next expert ID.

At a safe prompt boundary, the policy sorts the frequencies within each layer and sums the 16 ranks around the proposed cache cutoff. It moves four equal-size slots at a time when the receiver's estimated demand exceeds the donor's by more than 25%. Each layer keeps its prefill capacity. No recipient gains more than 24 slots or grows past 184. There are at most 60 transfers. Donors shrink first. Pending reads or insufficient transient memory prevent a move. The plan is learned once and can be reused after a wide prefill if the expanded capacity matches. Repeatedly copying whole banks for small predicted gains would be expensive.

The [overlap path](../badger_inference/adapters/deepseek_overlap.py) also ranks eligible eviction candidates together when more than one slot is needed. It uses the installed scorer and a stable sort to preserve oldest-first ties. All current routes and protected predictions stay excluded. This reduces repeated scans. Separate speed attribution would require a matched run with the batch change alone disabled.

## Identical-route replay

The first OpenCode leg recorded 24,120 layer visits, or 603 groups across 40 layers. All simulations start with identical empty banks, using the original balanced 4,400-slot layout. Training ended after group 256. The simulated move was at the boundary after 260 groups, before the first closing turn. Scoring started after 265 groups, at the start of the second todo generation. The later CSS and JSON calls are included. The same routes were reused in every policy. Each miss represents one 18,800,640-byte logical row. Physical SSD traffic can differ due to file caching and speculative reads. Simulation omits live prompt staging, initial prompt occupancy, draft protection and GPU synchronization.

| Allocation | Popularity half-life in groups | Scored misses | Logical GB |
|---|---:|---:|---:|
| Previous balanced | 16 | 41,189 | 774.38 |
| Equal slots per layer | 16 | 42,737 | 803.48 |
| Learned by frequency | 16 | 40,744 | 766.01 |
| Previous balanced | 8 | 41,068 | 772.11 |
| Previous balanced | 32 | 42,819 | 805.03 |
| Previous balanced | 64 | 44,256 | 832.04 |

The learned layout moved 100 expansion slots and avoided 445 misses (1.08%, or 8.37 GB logical). The repeated app accounted for 350 of those and later turns for 95. An exploratory allocation based on replaying smaller and larger banks during training produced 40,750 misses. The six-row difference does not justify a more expensive solver. The trace was used for policy exploration, so the separate live measurements matter.

## Live OpenCode results

Each leg ran the [same four cases](deepseek-suite.md) on AC in a fresh Badger server with a 110 GB target, one-layer draft prefetch, the 7,168-token system cap and automatic OpenCode titles. Each first task reported zero cached main tokens. The repeat restored 7,168. The trace leg includes diagnostic overhead and the earlier eviction loop. The learned and fixed control legs both use batched victim selection with tracing off. Each leg has one observation per case. Generated answers and workspace paths may differ. App grading checks write events and filenames only. No app code was read or executed.

| Allocation | Task | Files (s) | Chat (s) | First token (s) | Output | Decode t/s | GPU busy % | Demand wait ms/token |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Trace | todo-first | 131.73 | 134.81 | 37.91 | 1442 | 19.78 | 55.09 | 30.93 |
| Trace | todo-repeat | 99.28 | 102.28 | 15.21 | 1589 | 19.22 | 59.75 | 27.93 |
| Trace | theme-edit | 38.62 | 39.79 | 15.47 | 223 | 17.20 | — | — |
| Trace | logic | — | 24.34 | 15.73 | 15 | 9.14 | — | — |
| Learned | todo-first | 132.18 | 135.25 | 38.92 | 1419 | 19.64 | 57.33 | 30.96 |
| Learned | todo-repeat | 94.65 | 97.75 | 16.27 | 1583 | 20.55 | 56.61 | 25.80 |
| Learned | theme-edit | 38.43 | 39.58 | 15.29 | 223 | 17.41 | — | — |
| Learned | logic | — | 23.95 | 15.52 | 15 | 9.82 | — | — |
| Fixed | todo-first | 134.40 | 137.11 | 38.18 | 1458 | 19.34 | 53.96 | 32.31 |
| Fixed | todo-repeat | 89.65 | 92.53 | 17.44 | 1486 | 20.98 | 56.33 | 23.23 |
| Fixed | theme-edit | 38.74 | 39.88 | 15.49 | 223 | 17.15 | — | — |
| Fixed | logic | — | 25.85 | 17.43 | 15 | 9.75 | — | — |

## Decision

**Keep the existing balanced layout as the default.** The new learned allocation is opt-in. Its live move of 88 slots took 1.030 seconds and MLX peaked at 105.88 GB. Before that move both legs used the original layout. The first todo timings therefore do not measure the benefit of learning.

On the repeat the clean control reached 20.98 tokens/s and 89.65 seconds to the third write. Learning reached 20.55 tokens/s and 94.65 seconds. The control generated 97 fewer tokens, enough to account for most of the wall-time difference. Misses per token were 20.06 fixed and 20.04 learned. The two legs used 8,069 and 5,324 prefetched rows respectively. Total expert bank time was 30.18 versus 30.92 ms/token. A small replay gain did not establish a live speedup.

A more promising next experiment is to improve prediction coverage on unfamiliar code while limiting incorrect reads. Evaluate it against identical routes first and use multiple different workloads. The current allocator already captures most of the benefit observed in this trace.

## Reproduce

Use the standard [OpenCode suite](deepseek-suite.md) with a new result root and a fresh server process for each configuration. The following are separate launches.

```sh
BADGER_DEEPSEEK_LEARN_SLOTS=0 ./examples/serve_deepseek_opencode.zsh
BADGER_DEEPSEEK_LEARN_SLOTS=1 ./examples/serve_deepseek_opencode.zsh
```

Tracing is optional and adds overhead. Keep traces private because the sequence of expert IDs derives from the request. Use a new, local file for a dedicated diagnostic run. Only the trace mode writes these sequences. It requires the profiler and overlap path enabled by the launcher. The exclusive file is created with owner-only permissions. Stop the idle server after the suite to close the trace. Each line is a layer number followed by the ordered distinct expert IDs for that verification group. The reader checks order, range and completeness.

```sh
TRACE_DIR="$(mktemp -d)"
BADGER_DEEPSEEK_ROUTE_TRACE="$TRACE_DIR/routes.txt" ./examples/serve_deepseek_opencode.zsh
```

Review the request boundaries in the diagnostic log to choose the number of complete 40-layer groups before resizing and scoring. The following values apply specifically to this trace. The replay utility assumes the 4,000 / 4,400 slot configuration and 18,800,640 bytes per row.

```sh
python3 examples/replay_deepseek_routes.py "$TRACE_DIR/routes.txt" --resize 260 --start 265
```

Store the aggregate counts and [per-case timings](deepseek-residency.csv) separately from private traces. Discard raw routes when finished.
