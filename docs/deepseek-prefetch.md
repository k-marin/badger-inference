# DeepSeek prefetch depth and GPU timing · 26 December 2026

**Keep one layer ahead by default.** With the revised code and diagnostic fences off, one layer decoded both todo tasks faster. The repeat reached 20.76 tokens/s versus 20.31 with three layers. The three-layer repeat completed the files sooner, with 23 fewer output tokens and 2.71 seconds less time to first token. These single runs do not establish a sustained speedup over the original decoder. The 25–30 tokens/s target remains open.

## Results

OpenCode CLI 1.19.6 used the same [four scenarios](deepseek-suite.md) and exact [todo query](benchmark-prompt.txt), default titles and build agent. Each leg started a fresh optimized 110 GB Badger process with only the mlx-community DeepSeek V4.1 Flash 1214 oQ4e ngram MTP checkpoint active. Each used a fresh results directory. The Mac was on AC. All todo tasks issued exactly three write calls. Grading covers tool use and file names only. App contents were left uninspected. The suite checks CSS bytes and parses JSON.

The rows below follow execution order. Original and 3 + probe began without a matching disk prefix for the first todo. The latter includes both the revised copy scheduling and sampled fences. **Compare 3 and 1 for depth**. Both used revised copy scheduling with the probe off, starting with 7,168 main tokens restored from SSD. Each profile ran once. Files measure time to the last required write, chat measures CLI exit. First token is server time on the main request. Read wait is the unhidden part of the join from the normal timer. [Per-case CSV](deepseek-prefetch.csv)

| Depth | Task | Files (s) | Chat (s) | First token (s) | Output | Decode t/s | GPU busy % | Demand wait ms/token |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Original | todo-first | 141.51 | 144.73 | 38.59 | 1613 | 19.65 | 55.93 | 30.84 |
| Original | todo-repeat | 93.19 | 96.27 | 15.42 | 1561 | 20.45 | 56.07 | 27.67 |
| Original | theme-edit | 39.24 | 40.40 | 15.67 | 223 | 17.07 | — | — |
| Original | logic | — | 24.86 | 15.99 | 15 | 9.76 | — | — |
| 3 + probe | todo-first | 140.80 | 144.01 | 38.89 | 1604 | 19.83 | 54.28 | 30.90 |
| 3 + probe | todo-repeat | 86.26 | 89.49 | 15.17 | 1417 | 20.32 | 56.76 | 28.09 |
| 3 + probe | theme-edit | 39.15 | 40.33 | 15.71 | 223 | 17.38 | — | — |
| 3 + probe | logic | — | 24.53 | 15.75 | 15 | 10.02 | — | — |
| 3 | todo-first | 116.14 | 119.01 | 20.16 | 1635 | 19.50 | 56.01 | 31.36 |
| 3 | todo-repeat | 94.85 | 97.88 | 15.08 | 1592 | 20.31 | 57.45 | 26.49 |
| 3 | theme-edit | 41.15 | 42.30 | 17.75 | 225 | 17.39 | — | — |
| 3 | logic | — | 28.43 | 17.40 | 15 | 9.20 | — | — |
| 1 | todo-first | 112.74 | 115.93 | 20.10 | 1615 | 19.86 | 54.22 | 30.87 |
| 1 | todo-repeat | 97.39 | 100.24 | 17.79 | 1615 | 20.76 | 56.18 | 25.39 |
| 1 | theme-edit | 39.33 | 41.15 | 15.29 | 225 | 16.61 | — | — |
| 1 | logic | — | 24.04 | 15.36 | 15 | 9.32 | — | — |

## What limits speed

In the matched repeat, one layer prefetched 6,983 rows and used 5,768 of them (17.8% of 32,397 expert misses). Three layers prefetched 6,170 and used 4,751 (14.7% of 32,281). Many needed rows had no prediction, especially on first use. The one-layer repeat had 298 useful batches still in progress on arrival and spent 0.1407 seconds waiting for those batches. The three-layer repeat had one late batch at 0.0009 seconds. Prediction coverage and expert demand vary with generated tokens. These are separate runs and the counts are not a controlled replay.

At 20.76 tokens/s a token takes about 48.2 ms. Reaching 25 requires saving 8.2 ms/token and reaching 30 requires 14.8 ms/token. Removing the remaining one-layer wait on useful predictions entirely would recover just 0.087 ms/token on this repeat. The remaining demand read timer was 25.39 ms/token, while total bank time was 30.75 ms/token. Next, replay identical routes and measure the effect of reducing demand bytes per token with better expert residency. Track demand misses, extra speculative reads and total bank time together. A lower join timer alone can reflect work moving into submission.

## Reproduction

Use the [standard OpenCode suite](deepseek-suite.md), the same [todo prompt](benchmark-prompt.txt), and a different, empty result root for each leg. Keep automatic titles, the current 110 GB launcher and a single loaded model. The two environment variables below apply only to the experimental setup. The launcher already enables draft-based prediction, async reads and request profiling.

```sh
# Choose one depth per launch. The optional GPU probe adds sampled fences.
BADGER_DEEPSEEK_PREFETCH_LAYERS=3 BADGER_DEEPSEEK_GPU_PROBE=1 ./examples/serve_deepseek_opencode.zsh
```

To compare shipping settings, leave the probe off in both runs and use depths 1 and 3. Check actual prefix reuse in both logs. A changed server or adapter file invalidates SSD snapshots. To sample GPU utilization, start this in another terminal before each leg. The first argument must be a new file. Stop the watcher with Control-C after the suite completes and then run the report command against the matching suite root.

```sh
python3 examples/deepseek_gpu.py "$SUITE.gpu"
python3 examples/deepseek_gpu.py "$SUITE.gpu" --report "$SUITE"
```

The watcher reads macOS AGX Device Utilization about twice per second. Results cover the whole machine. One second at each edge of the first main decode is excluded and fewer than nine readings yield no average. The difference from 100% gives approximate system GPU idle capacity. It cannot isolate Badger or assign all idle time to I/O. For the CSS and JSON tasks the first main decode was too brief for this counter.

## Implementation and memory

The draft predictor looks up requested expert IDs from earlier verification groups with the same recent token context, root and proposed tokens. One background worker issues parallel native reads. The lookahead controls the number of future layers, from one through four. A deeper queue gives rows more time to arrive. It does not increase the SSD bandwidth or make new routes predictable. The memory cap for temporary row data is (depth + 1) × 6 × 18,800,640 bytes for this checkpoint, roughly 226 MB at depth 1 or 451 MB at depth 3. This CPU scratch is separate from MLX's allocation figures.

The real router still selects the experts. Demand reads and copies from completed speculative reads write to disjoint reserved slots while Metal processes resident experts. Badger publishes the new slots after demand reads and copies complete. Failed speculative reads fall back to demand. At a block boundary or request end, pending work is cancelled or joined before recycling its buffers.

## Interpreting the diagnostic

The probe samples every 67th group when async demand reads are active. It waits for outstanding Metal work after the hot projection launch, then measures how long the host still needs to join outstanding reads. This is a sampled dependency gap, not overall GPU idle time. It may perturb the schedule. The normal split timer measures the remaining demand join including possible overlap. Never add these two numbers.

On the instrumented three-layer todo repeat, 132 sampled groups averaged 1.510 ms for the Metal fence, followed by 3.166 ms until join completed (median 2.624 ms, p95 8.685 ms). There were 1,915 useful speculative rows for 28,678 misses (6.7%). The first app had 71 useful rows for 33,580 misses (0.2%). No useful prediction was still running at the consumption check on either main call. Most waits were for rows that had no usable prediction.
