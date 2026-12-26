# DeepSeek OpenCode tuning on AC power · 25 December 2026

The OpenCode launcher now saves one shared system checkpoint at up to 7,168 tokens and adapts the number of predicted expert reads. The repeat todo task reached its third write in **98.57 seconds** versus **121.00** in the [prior AC run](deepseek-opencode-pair.md). The main prompt reused 7,168 tokens, with 19.38 seconds to first token versus 40.68. Output lengths were 1,613 and 1,615 tokens.

The first app took **139.94 seconds**, 9.27 seconds longer than the prior first run. Across both apps the new mean was **119.26 seconds** versus **125.84**, a 5.2% reduction. The gain was mostly in repeated prompt processing. This test does not establish faster raw generation.

## Setup

Each new profile ran the [standard suite](deepseek-suite.md) with the [unaltered todo prompt](benchmark-prompt.txt) on the same Mac, OpenCode CLI 1.19.6 and mlx-community DeepSeek V4.1 Flash 1214 oQ4e ngram MTP. The Badger server started fresh for each profile, with a 110 GB target, hybrid SSD offload, fused Metal and adaptive DSpark up to depth five. Disk snapshots were allowed. Both first todo requests reported zero cached tokens. Separate result roots meant workspace names differed across profiles. All standard trials used automatic titles. One additional warm todo session per profile used a fixed title after the logic case. Baseline numbers came from the prior AC pair. No new oMLX run is included.

[Detailed timings and tool events](deepseek-tuning.csv) · [Launcher and controls](deepseek-opencode.md)

All 199 power checks showed AC across the new runs and macOS logged no sleep. Total CLI time for the four standard cases fell from 386.46 to 322.14 seconds (16.6%). Each profile has one suite run. The fixed-title control finished the files in 96.95 s with 23 fewer output tokens than the standard repeat, so the 1.62 s difference cannot be credited entirely to title handling.

| Checkpoints | Case | Grade | Files (s) | Chat (s) | First token (s) | Cached | Output | Decode t/s |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Baseline | todo-first | Pass | 130.67 | 134.38 | 30.14 | 0 | 1592 | 20.34 |
| Baseline | todo-repeat | Pass | 121.00 | 124.61 | 40.68 | 0 | 1615 | 20.44 |
| Baseline | theme-edit | Pass | 77.89 | 79.13 | 38.85 | 0 | 223 | 15.10 |
| Baseline | logic | Pass | — | 48.34 | 39.46 | 0 | 15 | 8.92 |
| Two | todo-first | Pass | 140.61 | 144.32 | 47.22 | 0 | 1461 | 20.11 |
| Two | todo-repeat | Pass | 104.13 | 107.67 | 24.87 | 7168 | 1586 | 20.37 |
| Two | theme-edit | Pass | 97.69 | 98.86 | 59.98 | 0 | 221 | 15.12 |
| Two | logic | Pass | — | 81.69 | 61.68 | 0 | 15 | 8.45 |
| Single | todo-first | Pass | 139.94 | 143.46 | 38.31 | 0 | 1600 | 19.82 |
| Single | todo-repeat | Pass | 98.57 | 102.05 | 19.38 | 7168 | 1613 | 20.72 |
| Single | theme-edit | Pass | 46.99 | 48.25 | 21.67 | 7168 | 223 | 15.33 |
| Single | logic | Pass | — | 28.37 | 19.71 | 7168 | 15 | 8.52 |
| Two, fixed title | todo-first | Pass | 102.63 | 106.07 | 24.25 | 7168 | 1598 | 20.55 |
| Single, fixed title | todo-first | Pass | 96.95 | 100.14 | 19.31 | 7168 | 1590 | 20.63 |

Times start at CLI launch, except first token which starts at main request processing. Decode excludes title and post-write turns. Fixed-title rows use the first scenario's prompt in a warm session. Todo grading counts successful writes and filenames only. No app contents were inspected or executed.

## What changed

- **Baseline** used a 20,000-token system cap and up to six predicted rows per layer.
- **Two** added a 7,168-token checkpoint before the existing system boundary and used adaptive row counts. The extra prompt pass increased first-token latency. The title and changing system end displaced the early checkpoint from the two-entry cache on the CSS and logic tasks.
- **Single** caps the system boundary at 7,168. This leaves a cache slot for the 541-token title prefix and avoids splitting the final 71 tokens into another prefill. Snapshot reuse requires exact token equality. Neither prompt text nor tool definitions are shortened.
- **Adaptive prefetch** starts at two rows, bounds predictions to one through six and uses recent consumption to adjust width. Only verified demand installs expert rows. The repeat scheduled 4,058 rows and used 3,042. The baseline scheduled 11,015 and used 8,001. Wasted predictions fell from 3,014 to 1,016 but total bank time was 31.02 versus 30.36 ms/token. This is a reduction in speculative reads. The two changes were tested together, so a separate fixed-width replay is needed to attribute any throughput effect.

## Reproduce

Use the same suite commands and fresh roots for each profile. These settings select baseline, two checkpoints and single checkpoint respectively. Stop the idle server between launches.

```sh
BADGER_DEEPSEEK_SYSTEM_TOKENS=20000 BADGER_DEEPSEEK_EARLY_TOKENS=0 BADGER_DEEPSEEK_DRAFT_ROWS=6 ./examples/serve_deepseek_opencode.zsh
BADGER_DEEPSEEK_SYSTEM_TOKENS=20000 BADGER_DEEPSEEK_EARLY_TOKENS=7168 ./examples/serve_deepseek_opencode.zsh
./examples/serve_deepseek_opencode.zsh
```

For the title control, run only the first case after the suite with a fresh results directory and a fixed title. Keep these results separate from the standard automatic-title runs.
