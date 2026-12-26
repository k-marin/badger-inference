# DeepSeek expert residency and eviction trials · 25 December 2026

Using the [standard suite](deepseek-suite.md) and [exact todo prompt](benchmark-prompt.txt), I compared two changes with the [previous single-checkpoint profile](deepseek-tuning.md). Each new leg used a fresh optimized Badger server on AC power, the 110 GB target, one 7,168-token system checkpoint, adaptive draft prefetch and OpenCode CLI 1.19.6 with automatic titles. The local model was mlx-community DeepSeek V4.1 Flash 1214 oQ4e ngram MTP. Each leg used a separate results directory. The first app showed no main prompt reuse. The repeat, CSS and JSON cases restored 7,168 tokens each.

- **Previous** reduced the 4,400 expanded expert slots to 4,000 during suffixes above 2,304 tokens, then grew the banks again. This moved about 7.52 GB of expert capacity in and out of the cache. It does not imply that the same amount was read from disk.
- **Retain** keeps the expanded banks for suffixes through 3,328 tokens when all banks are warm, there are no outstanding reads, staging is enabled, a warm row cap is set and the allocation budget has room for the full temporary bank plus 6 GB. The stricter reserve applies above 2,304 tokens. The wide initial prefill still shrinks. The matched repeat went from 19.38 to 15.64 seconds to first main token. Reported MLX peak during that suffix was 105.89 GB.
- **Retain + age** also ages popularity by four logical ticks per verification route. On this installed oMLX scorer a 64-tick half-life then corresponds to 16 verification groups. The change affects eviction ranking only. Current routed experts remain protected, and target verification and weight formats are unchanged.

## Measurements

[Machine-readable results](deepseek-expert-trials.csv). File time ends at the final required write. Chat time includes the closing turn. The main request timer excludes client startup and automatic title work. Todo grading uses filenames and write events only. CSS is checked byte for byte and JSON is parsed. Only one suite per setting was run. Output lengths, caching, hardware conditions and workspace metadata can vary. The previous profile is historical. This round tested Badger only.

| Policy | Case | Grade | Files (s) | Chat (s) | First token (s) | Cached | Output | Decode t/s |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Previous | todo-first | Pass | 139.94 | 143.46 | 38.31 | 0 | 1600 | 19.82 |
| Previous | todo-repeat | Pass | 98.57 | 102.05 | 19.38 | 7168 | 1613 | 20.72 |
| Previous | theme-edit | Pass | 46.99 | 48.25 | 21.67 | 7168 | 223 | 15.33 |
| Previous | logic | Pass | — | 28.37 | 19.71 | 7168 | 15 | 8.52 |
| Retain | todo-first | Pass | 141.62 | 144.75 | 38.25 | 0 | 1627 | 19.72 |
| Retain | todo-repeat | Pass | 95.02 | 98.11 | 15.64 | 7168 | 1618 | 20.74 |
| Retain | theme-edit | Pass | 39.92 | 41.10 | 15.50 | 7168 | 223 | 15.80 |
| Retain | logic | Pass | — | 24.11 | 15.49 | 7168 | 15 | 9.49 |
| Retain + age | todo-first | Pass | 138.68 | 141.96 | 38.12 | 0 | 1612 | 20.20 |
| Retain + age | todo-repeat | Pass | 93.07 | 96.13 | 15.18 | 7168 | 1588 | 20.74 |
| Retain + age | theme-edit | Pass | 38.42 | 39.53 | 15.50 | 7168 | 223 | 17.67 |
| Retain + age | logic | Pass | — | 24.19 | 15.52 | 7168 | 15 | 9.52 |

## Why 16 verification groups

The retain-only leg temporarily recorded ordered expert IDs for 25,680 layer visits. An offline replay used 40 empty banks with the same balanced 4,400 total slots. For each layer the simulator updated the last-use time and exponentially decayed count of each distinct requested expert, protected the current group, and replaced the lowest-scoring available resident on each miss. It excluded the first 32 groups per layer from scoring. Half-lives of 8, 16, 32 and 64 groups yielded 72,274, 72,066, 74,949 and 77,729 misses respectively. These simulations omit initial prefill contents, draft-based eviction protection and live timing. The small difference between 8 and 16 does not establish a universal optimum. The live age trial ran without route tracing, which may also affect the comparison.

| Todo main call | Misses per token | Bank ms/token | Remaining read ms/token | Decode t/s |
|---|---:|---:|---:|---:|
| Retain first | 23.07 | 33.18 | 31.55 | 19.72 |
| Retain + age first | 20.90 | 32.38 | 30.83 | 20.20 |
| Retain repeat | 21.05 | 29.43 | 26.50 | 20.74 |
| Retain + age repeat | 20.18 | 30.75 | 28.16 | 20.74 |

The two main calls together required 71,560 demand misses with retention alone and 65,685 with faster aging. Their output totals were 3,245 and 3,200 tokens. The lower miss rate did not guarantee lower read wait. The repeat generated 30 fewer tokens with faster aging, which explains much of the extra time saved. Read time is a subset of bank time and can overlap Metal work.

## Reproduce and investigate

Run the [standard suite](deepseek-suite.md) once per fresh server. Use a new output directory per leg. Keep the standard title and prompts. To compare retention alone with the selected launcher settings, use the following commands in separate runs.

```sh
BADGER_DEEPSEEK_ROUTE_AGE=1 ./examples/serve_deepseek_opencode.zsh
BADGER_DEEPSEEK_ROUTE_AGE=4 ./examples/serve_deepseek_opencode.zsh
```

The next useful experiment is to record read latency by number of missing rows, split wait time from useful Metal overlap and compare median and p95 latency on identical replay inputs. Use alternating run order and measure total bank time as well as remaining read wait.
