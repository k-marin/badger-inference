# DeepSeek V4.1 Flash expert loading on a 128 GiB Mac

> Historical measurements from the retired runtime. For the current setup, see [standalone DSpark](standalone-dspark.md).

For new todo app benchmarks, use the [standard three-file prompt](benchmark-prompt.txt) verbatim. Shorter prompts below document earlier trials and their reproduction.

On an M5 Max with a 110 GB Badger budget, **the native read phase fell from 27.72 to 24.22 ms per generated token** across three warm VS Code Agent file calls. Logical expert misses fell 17.3%, and pooled file decode rose 5.2%, from 20.38 to 21.44 t/s. Full turns finished in 44.03, 38.90 and 37.87 s. The 38.90 s median beat the earlier 40.79 s median by 1.90 s. One of the new trials took longer than any baseline warm turn.

Use this opt-in profile for closely spaced chats with `mlx-community-DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp`. The cache grows by 7.52 GB after the wide prompt. A bounded 45-second Metal timer keeps the GPU working set available between nearby requests. **For sporadic use, the fixed profile is the safer choice for latency.** The larger cache alone had a substantial first-token penalty after idle.

## VS Code results

| Profile | Runs | Misses/token | Read ms/token | File t/s | First ID | File created | Full turn |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4,000 fixed | 3 | 19.94 | 27.72 | 20.38 | 16.34 s | 33.82 s | 40.79 s |
| 4,400, no hold | 3 | 16.91 | 24.37 | 22.11 | 30.66 s | 47.51 s | 54.86 s |
| 4,240, no hold | 1 | 17.22 | 24.06 | 22.21 | 27.96 s | 43.70 s | 51.07 s |
| 4,400, 45 s hold | 3 | 16.50 | 24.22 | 21.44 | 15.35 s | 32.06 s | 38.90 s |
| 4,400, after expiry | 1 | 16.30 | 23.40 | 22.41 | 29.36 s | 45.58 s | 52.30 s |

The final cold turn took 84.88 s with 380 file-call output tokens, compared with 86.02 s and 296 tokens in the earlier baseline. These are single runs. Badger reused 20,000 of the 22,078–22,082 prompt tokens in the final warm calls. The larger cache stayed allocated across the tool results. MLX reported 94.28 GB active at startup, 101.95 GB after growth and a 107.40 GB peak during the wide prefill.

The three final file calls generated 413, 367 and 356 output IDs including their first tokens. After the first ID of each call, 1,133 IDs took 52.845 seconds. Per-call read times were 26.384, 22.979 and 22.978 ms/token. Demand rows per ID dropped from 19.51 to 16.13. That represents about 63 MB less requested payload per ID at 18.8 MB per row. The read timer includes copies of useful prefetch hits and native demand reads, with some work overlapping Metal. The direct measurement is time in the loader. Physical SSD traffic was not measured.

Including the final short replies, pooled warm decode rose from 19.31 to 20.28 t/s. This excludes prefill, tool execution and time before the first generated ID. It does not guarantee 20 t/s for a new task. The mixed local probes below show variation even without editor overhead.

All 11 new VS Code trials issued one successful create tool call. Each generated a single HTML file. A Node harness using a simulated DOM verified adding a task, completing it, persistence after reload and deletion in all 11. It did not measure browser rendering or visual quality.

### What to expect after a pause

During gaps of 13.04, 14.17 and 12.82 s, the system-wide wired total stayed above 109 GB in one-second samples. The three warm calls spent only 0.15, 0.08 and 0.07 s of their prompt timers outside chunk prefill. After the third turn, wired memory fell from 109.2 to 6.7 GB between 45.6 and 46.6 seconds. The model and its logical expert mappings stayed loaded. The OS can reclaim pages again when the timer stops.

After 56.58 seconds idle, a separate chat still reused 20,000 tokens. The prompt took 29.34 s, including 15.10 s of prefill and 14.24 s outside it. File generation ran at 22.41 t/s but the entire turn took 52.30 s. The VS Code status bar then showed 14.90 t/s because the **last** call generated the 54-token follow-up reply. The table separates this trial from the three within the timer window.

The [per-request data](deepseek-loading-editor.csv) cover this run and the earlier [4,000-slot baseline](deepseek-editor.md). The table pools after-first IDs for the file-generation call and uses medians for wall times. It excludes the first turn of each configuration. File calls returned different lengths. Repeated short requests in one workspace favor this cache, and the profiles were run sequentially. These samples do not estimate throughput for unrelated prompts, longer gaps or a new workspace.

### Where the extra wait came from

At 4,400 slots without idle residency, the three warm suffixes took 15.19, 15.05 and 15.55 seconds of prefill. The enclosing prompt timers were 30.10, 30.64 and 31.95 seconds. Restoring the saved prefix itself took 1–3 ms. During the third gap a six-second process sample showed the serving thread blocked inside MLX evaluation in the temporary bank constructor while the Metal queue was submitting commands. A sample during actual prefill instead showed the native reader in `pread`.

A diagnostic at 4,240 slots still spent 13.26 s outside prefill. In a one-second system-wide sample after its reply, wired pages went from 6,506,502 to 436,868 (16 KiB pages) in one interval. That suggests a loss of GPU residency after idle. These are whole-machine observations. They do not show that 100 GB of model data was physically read from the SSD.

The optional `BADGER_DEEPSEEK_WARM_SECONDS` setting accepts 0–120 seconds. Default 0 disables it. On the serial HTTP server loop after a successful generation, evaluate a 32-element GPU range about once per second until the deadline. No background thread, prompt, synthetic model token or expert prefetch is involved. The timer cannot extend itself and cancels if a poll is more than 1.75 seconds late. A Metal runtime error disables the feature. It may delay memory reclamation and consume extra power between chats. Expiry stops these submissions and leaves the model loaded. The OS determines residency afterwards.

## Running the measured profile

Use [the launcher](../examples/serve_deepseek_editor.zsh) on this Mac once the prior engine is stopped. The alias must already point to the same checkpoint. Append `--vscode` for first registration.

```sh
# From the repository root
zsh examples/serve_deepseek_editor.zsh
```

The launcher lets you override either knob, for example `BADGER_DEEPSEEK_WARM_SECONDS=0 BADGER_DEEPSEEK_WARM_ROWS=6 zsh examples/serve_deepseek_editor.zsh`. This is the full measured command for a single worker.

```sh
# From the repository root
model=mlx-community-DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp
BADGER_DEEPSEEK_STAGE=1 BADGER_DEEPSEEK_FIT=1 \
BADGER_DEEPSEEK_OVERLAP=1 BADGER_DEEPSEEK_KEEP_DECODE=1 \
BADGER_DEEPSEEK_BALANCE=1 BADGER_DEEPSEEK_RETAIN=1 \
BADGER_DEEPSEEK_SYSTEM_TOKENS=20000 BADGER_PROFILE=1 \
BADGER_DEEPSEEK_BRANCHES=1 BADGER_DEEPSEEK_ELASTIC=1 \
BADGER_DEEPSEEK_WARM_SECONDS=45 BADGER_DEEPSEEK_WARM_ROWS=10 BADGER_DEEPSEEK_VIEW_RESTORE=1 \
BADGER_DEEPSEEK_NOCACHE=0 BADGER_DEEPSEEK_PREFETCH=1 \
./badger serve "$model" --ram-gb 110 --optimize auto --compact-agent --lookup 15 --mtp-depth 5
```

The flags are opt-in. For the fixed baseline, set `BADGER_DEEPSEEK_ELASTIC=0` and `BADGER_DEEPSEEK_VIEW_RESTORE=0` with `BADGER_DEEPSEEK_WARM_SECONDS=0`. Set the row limit lower to leave more headroom. Unsetting it while elastic mode is on restores the previous automatic growth policy, which may grow more aggressively than this profile.

### Why this can save time

* Keep the wide prompt at the original 4,000 expert slots. With this checkpoint each slot holds 18,800,640 bytes. The balanced per-layer allocation starts at 75.20 GB of expert weights. Once prefill finishes, reuse some scratch space for up to 400 more slots, for 82.72 GB of expert weights. The rest of the model, draft head, states and scratch also use unified memory. The 110 GB value guides MLX allocation. The OS controls actual residency.
* `BADGER_DEEPSEEK_WARM_ROWS` caps the **average** additional rows across 40 banks, from 1 to 12. Rows are distributed unevenly. With a cap set, reserve 6.75 GB before growing. Keep the expansion for staged suffixes of 1–2,304 tokens only if at least 6.5 GB remains, the banks have sufficient verified history and occupancy, and reads have drained. Return to the original sizes before a wide or unprotected prompt. Look for repeated shrink/grow messages in the server log if performance falls.
* With branches enabled, save a detached copy of prompt state as before. On restore, use fresh layer objects and MLX views over the saved single-row arrays. Growth starts with an empty buffer registry so an append gets separate backing storage. Pending writes, padding, incompatible field shapes, active growth buffers or a reused array handle select the copy fallback. Count the suffix time when comparing restores, since lazy work can move to a later evaluation.
* The model still chooses the same experts and verifies draft tokens. No quantization change, pruning, additional checkpoint or change to the native read format is involved.

## Measurement method

Use the same [VS Code setup](deepseek-editor.md) and the existing Badger model registration. For first registration add `--vscode` to the launch command. Use the model ending in `(Badger)` and Agent mode with 27 tools. Open an empty scratch workspace. Send `create me an html js todo app` in a fresh chat, archive only the generated file when the final reply completes, then repeat in three new chats. Keep the server running between chats. Treat the first request as cold for Badger state. No OS file cache purge is implied.

For each trial use the time from the user message to the successful create tool result and to the last assistant turn end. Pair each event sequence with the file and reply calls in the server log. A model token may be generated long before the Agent displays a complete tool call. The first-ID times above come from Badger. Log only the local benchmark if saving traces.

To reproduce the pooled warm file-call statistics, capture the combined server output in `profile.log` and run

```sh
python3 examples/report_deepseek_loading.py profile.log --cached 20000
```

The [log reader](../examples/report_deepseek_loading.py) selects **all** completed, profiled streaming requests with exactly 20,000 reused tokens. In the four-turn final run only the three warm file calls matched. Capture the extra after-expiry test separately. Confirm the count on any new log. It cannot infer which requests created a file without editor events. Subtract summed chunk prefill durations from the full prompt timer to expose setup and cleanup, including resizing. Allow for rounding. Use total after-first IDs divided by summed decode seconds for throughput. Weight the native read time by those same ID counts. Native reads can overlap GPU work. Read times alone cannot establish physical disk throughput or predict the change in wall time.

## Controlled checks

[All 24 local requests](deepseek-loading.csv) used one worker. Before each six-request sequence, clear the KV state, expert mappings, frequency counters and prefetch transitions. The OS file cache was left alone. The order was fixed, extra, capacity, recent. Each variant produced byte-identical visible text to its fixed counterpart on all six capped responses. The limits truncate these outputs. Use them to compare decode behavior.

| Policy | Logical misses/token | Native read ms/token | Pooled decode t/s | Six requests | Two warm HTML repeats t/s |
|---|---:|---:|---:|---:|---:|
| fixed, 4,000 slots | 28.09 | 39.64 | 15.89 | 82.55 s | 21.75 |
| extra, 4,400 plus recency weighting | 24.46 | 37.37 | 16.59 | 81.88 s | 22.71 |
| capacity, 4,400 with existing eviction | 24.89 | 36.29 | 16.90 | 80.36 s | 24.11 |
| recent, 4,000 plus recency weighting | 27.58 | 41.05 | 15.55 | 83.84 s | 20.22 |

The capacity change cut pooled read time by 8.5% across the six requests and by 17.7% on the two immediate repeats (25.91 to 21.32 ms/token). The first request went from 17.30 to 19.54 s including growth. The added recency weighting lost on elapsed time, so it stays out. Different code can route to different experts. The 4,400-slot Swift and Python requests decoded at 10.88 and 14.04 t/s respectively.

1. Repeat `Create a complete HTML JS todo app with add delete and checkbox completion and localStorage. Only return HTML.` three times with a 192-token limit.
2. Send `Write a Swift function that removes duplicates from an array preserving order. Include examples and tests.` with a 144-token limit.
3. Send `Implement a Python LRU cache with typing and unit tests using the standard library.` with a 160-token limit.
4. Repeat the HTML prompt once.

A separate native C experiment split real expert reads into 1, 2 or 3 MiB chunks, with 80 groups per width and chunk setting in each of two orders. The production path moved 11.36–12.65 GB/s for widths 1, 2, 3, 5 and 8. At five rows, 1 MiB chunks improved mean read time from 7.541 to 7.365 ms, but three rows regressed from 4.528 to 4.682 ms. Retain the existing reader.

For state equivalence, snapshot 1,537 real tokens, process 48 more and force partial draft rollbacks at accepted lengths 0, 2 and 4 out of 5. Compare two independent view restores against the materialized copy path. Both matched the suffix logits and DSpark features exactly. All 280 final cache tensors matched and all 280 saved tensors stayed unchanged. This checks the tested cache format and rollback sequence only.
