# DeepSeek expert prediction and eviction

December 26, 2026 · mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp · Badger with OpenCode

## Experiment

We ran the [four OpenCode cases](deepseek-suite.md) in order on AC, once per configuration. Both used automatic titles, the same [todo prompt](benchmark-prompt.txt) twice, separate workspaces, a fresh server, one-layer lookahead, DSpark depth five, the 7,168-token prefix checkpoint, the 110 GB target and 4,400 decode slots. Only one engine ran at a time. Both recorded private route traces. App grading checked the three completed writes and filenames without reading or executing app code. CSS and JSON tasks retain their own exact checks.

The [previous allocation test](deepseek-residency.md) found that a single popularity sample saved few reads. The [prefetch depth test](deepseek-prefetch.md) found that reading further ahead had limited value. This round changes which rows qualify and how long they stay resident.

### Prediction

* The original predictor looks up the preceding 16 tokens plus the entire proposed block. The new option also learns routes per token from rolling eight-token suffix hashes, allowing reuse across different proposal lengths and different requests on the same server. It retains up to 4,096 paths in process memory. These hashes and paths are sensitive derived data. They are never persisted by the predictor.
* On an exact block lookup, suppress further predictions from the current layer if fewer than 80% of its prior experts still agree. On an exact lookup miss, allow at most two absent rows from a matching suffix, preferring agreement on all six current experts. Initially require five. After 128 resolved rows, tighten to six below 80% usefulness or relax to five at 90% or higher. Suffix matches count rows demanded by the target. The broader used counter counts actual installations.
* Reads go into private CPU buffers. Only the model's actual router selects weights for the target computation. A wrong or failed read falls back to regular demand loading. No expert pruning or quantization changes.

### Cache and eviction

* Each bank keeps the last 16 distinct evicted IDs. A new miss for one of those IDs counts as a recent return. At a safe decode transition with expanded banks and at least 192 groups per layer, move up to four bundles of eight slots. Require the receiving rate to exceed 1.5 times the donor rate plus 0.01 returns/group. Protect the initial capacity and cap recipients at the smaller of 184 rows and the initial capacity plus 32. Shrink donors first. Wide prompts can still reclaim the expansion.
* Halve the counters at 512 groups. Reset after evaluating a transfer. Reevaluate as further requests arrive. This option supersedes the older one-shot learner. Neither requires retaining a prompt on disk.
* Five ticks per verification reduce the nominal popularity half-life from 16 to 12.8 groups. Replay compares the same ordered routes under each policy. It models one resize, omits prompt traffic and next-block protection, and uses 16-group history for choosing the pressure layout. The live policy observes actual evictions and can resize more than once.

## OpenCode results

| Run | Task | Passed | Files (s) | Chat (s) | First token (s) | Output | Decode t/s |
|---|---|---|---:|---:|---:|---:|---:|
| Control | todo-first | True | 139.59 | 142.54 | 38.08 | 1592 | 19.72 |
| Control | todo-repeat | True | 94.96 | 97.72 | 15.27 | 1592 | 20.32 |
| Control | theme-edit | True | 38.08 | 39.22 | 15.23 | 225 | 17.65 |
| Control | logic | True | — | 23.79 | 15.41 | 15 | 10.43 |
| Candidate | todo-first | True | 142.13 | 145.42 | 37.99 | 1647 | 19.81 |
| Candidate | todo-repeat | True | 84.27 | 87.35 | 14.95 | 1422 | 20.92 |
| Candidate | theme-edit | True | 37.93 | 39.06 | 15.27 | 225 | 17.90 |
| Candidate | logic | True | — | 23.72 | 15.14 | 15 | 9.25 |

Files measures elapsed time to the last required write. Chat includes the full client process. Decode excludes the first token. In the [CSV](deepseek-prediction.csv), GPU and expert counters cover the first main response only. The CSS task includes multiple calls.

| Run | Task | Required MB/token | Scheduled MB/token | Used / sent | Coverage | Bank ms/token | Demand wait ms/token | GPU busy % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Control | todo-first | 398.20 | 400.27 | 76 / 251 | 0.23% | 33.01 | 31.30 | 54.69 |
| Control | todo-repeat | 375.75 | 394.47 | 5520 / 7104 | 17.36% | 30.53 | 25.41 | 57.43 |
| Candidate | todo-first | 396.17 | 397.49 | 122 / 237 | 0.35% | 32.92 | 31.18 | 53.87 |
| Candidate | todo-repeat | 375.60 | 388.63 | 3687 / 4672 | 12.99% | 30.89 | 26.70 | 53.47 |

Required traffic counts expert misses. Scheduled traffic adds unused speculative rows. Each row is 18,800,640 bytes. These are logical estimates. Cancellations, filesystem caching and device read amplification can change physical SSD traffic. Coverage is the share of required rows installed from prefetch. Timers overlap. GPU samples are system-wide.

## Identical route replay

| Policy | Half-life | Control trace misses | Candidate trace misses |
|---|---:|---:|---:|
| fixed | 16 | 40620 | 37479 |
| uniform | 16 | 42328 | 38806 |
| learned | 16 | 40139 | 37056 |
| short | 8 | 40365 | 37102 |
| pressure | 16 | 40422 | 37293 |
| pressure-short | 8 | 40186 | 36920 |
| candidate | 12.8 | 40112 | 36881 |
| intermediate | 12.8 | 40300 | 37076 |
| aggressive | 4 | 41313 | 37810 |
| long | 32 | 42410 | 39308 |
| original | 64 | 43685 | 40307 |

The control used groups 286 and 291 for resize and scoring. The candidate used 299 and 304. Compare policies within each column. Groups are zero-indexed and the first scoring group is included. We used the control trace to select the candidate and evaluated it again on the independent candidate trace. Both replays use the same 4,400 slots. The four-group half-life is an offline comparison only.

## Decision

Keep the original launcher defaults. The candidate ranked first on both replays, avoiding 508 and 598 misses (1.25% and 1.60%, or 9.55 and 11.24 GB of logical reads). The candidate moved 32 rows in 0.400 s after the first app and 24 more in 0.352 s after the repeat. The first app used the new predictor and decay, with the original layout. Its 19.81 t/s was close to 19.72 t/s and it generated 55 more tokens.

On the repeat we observed 20.92 versus 20.32 t/s (+2.95%) and 84.27 versus 94.96 seconds to the third file. The candidate generated 170 fewer tokens. At the control rate that explains about 8.37 of the 10.69 seconds saved. With one observation per configuration and different completions, this does not establish a sustained win. The previous [fixed allocation run](deepseek-residency.md) reached 20.98 t/s.

The suffix predictor matched 1,766 of 2,223 extra proposals on the repeat. Overall precision improved from 77.70% to 78.92%. Coverage dropped from 17.36% to 12.99%. Estimated scheduled traffic fell 1.48%, while required misses barely moved from 19.99 to 19.98 per token. Expert bank time rose from 30.53 to 30.89 ms/token. Time in routing outside the bank fell from 14.08 to 12.58 ms/token. That timer includes multiple operations and does not isolate GPU idle time.

The next controlled test should hold proposal paths constant and separate gating, suffix matching, decay and resizing. Compare coverage at a fixed budget of unused reads. The gate suppressed 1,039 layer decisions on the repeat. A matched suffix can recover some coverage, but widening every read risks increasing traffic. At 20.92 t/s, reaching 25 t/s requires saving about 7.8 ms per token. The measurements do not establish a path to 30 t/s yet.

## Reproduce

Start one server at a time. Run the [standard suite](deepseek-suite.md) against each server. Use a new private route file for each run. For normal service omit the trace variable.

```sh
dir=$(mktemp -d)
BADGER_DEEPSEEK_ROUTE_TRACE="$dir/control.tsv" \
  ./examples/serve_deepseek_opencode.zsh >"$dir/control.log" 2>&1
```

After stopping the idle control, run the candidate in the same shell.

```sh
BADGER_DEEPSEEK_ROUTE_TRACE="$dir/candidate.tsv" \
BADGER_DEEPSEEK_SUFFIX=1 BADGER_DEEPSEEK_PRESSURE=1 BADGER_DEEPSEEK_ROUTE_AGE=5 \
  ./examples/serve_deepseek_opencode.zsh >"$dir/candidate.log" 2>&1
```

Use the total verification groups through the first main answer for resize and the count before the second main answer for scoring. Include title and follow-up groups in the appropriate totals. These counts vary by run. The following values refer to the control recorded here.

```sh
python3 examples/replay_deepseek_routes.py "$dir/control.tsv" --resize 286 --start 291
python3 examples/report_deepseek_experts.py "$dir/control.log"
python3 examples/report_deepseek_experts.py "$dir/candidate.log"
```

The expert report emits one JSON object per profiled decode, including title requests. Match the main turn by decoded tokens and duration. Keep raw traces private. They contain ordered expert IDs. Remove them once analysis is complete.
