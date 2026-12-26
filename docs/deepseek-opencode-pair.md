# DeepSeek V4.1 Flash in OpenCode on AC power · 25 December 2026

**Badger completed the three files in 2:05.84 on average. oMLX averaged 3:34.16.** That saved 88.32 seconds per app, or 41.2%. CLI exit averaged 2:09.49 and 3:54.17 respectively. The standard todo prompt was passed verbatim to both engines twice.

Badger's pooled todo decode rate was **20.39 tokens/s** versus **16.29** for oMLX, a 25.1% advantage. Badger generated 3,207 main output tokens across both runs versus 4,570 on oMLX, 29.8% fewer. All four runs used exactly three successful writes and produced the requested filenames. App contents and functionality were left unexamined as requested. Shorter output may reflect differences in reasoning, code or both.

All 228 power samples across the two legs showed AC (81 Badger and 147 oMLX). Checks ran every five seconds with a maximum recorded interval of six seconds. The macOS power log showed no sleep during the suite. Both power profiles showed mode 0. Idle sleep was inhibited for the benchmark.

[Standard suite and grading](deepseek-suite.md) · [Exact prompts and fixture](deepseek-scenarios.json) · [Todo prompt](benchmark-prompt.txt) · [Run data](deepseek-opencode-pair.csv)

## Conditions

- Apple silicon Mac with 128 GiB unified memory and macOS 26.6. OpenCode CLI 1.19.6 used its build agent, automatic titles and the normal tool inventory with shell and web approval controls. The model was loaded before timing. OpenCode startup and any title work on the critical path count toward chat and file times.
- Both used the local `mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp` checkpoint, 49,152 context, 4,096 output limit, the same case order and workspace path. File output was moved aside after each case.
- Badger ran first on a freshly launched server. The local checkout was based on `b4e68a7` plus the [OpenCode optimizations](deepseek-opencode.md), with a 110 GB target, hybrid offload, fused Metal, adaptive DSpark up to five, lookup 15, async reads, route prediction and disk cache enabled. The startup log reported 94.28 GB allocated by MLX, with 59–159 expert slots per layer and 202.76 GB of SSD-mapped Engram data.
- Badger was unloaded before loading oMLX 0.8.7. The oMLX log confirmed SSD Engram, 108 of 384 experts resident per layer, 75.64 GiB of resident experts, 98.00 GB reported loaded overall and MTP active. Both engines used their own prompt templates and generation policies. Badger compact mode uses non-thinking chat. oMLX kept the local generation defaults.
- This was one sequential pair, with both engines freshly launched or reloaded and existing persistent cache history. Interpret it as a comparison of the installed setups. Repeat in reverse order before generalizing. No model reload time is included.

## Results

| Case | Engine | Outcome | Files ready | Chat done | First main token | Output tokens | Decode t/s |
|---|---|---|---:|---:|---:|---:|---:|
| todo-first | Badger | Pass | 130.67 | 134.38 | 30.14 | 1592 | 20.34 |
| todo-first | oMLX | Pass | 232.39 | 253.02 | 78.08 | 2561 | 16.71 |
| todo-repeat | Badger | Pass | 121.00 | 124.61 | 40.68 | 1615 | 20.44 |
| todo-repeat | oMLX | Pass | 195.92 | 215.31 | 67.99 | 2009 | 15.79 |
| theme-edit | Badger | Pass | 77.89 | 79.13 | 38.85 | 223 | 15.10 |
| theme-edit | oMLX | Fail | — | 145.06 | 111.52 | 268 | 13.42 |
| logic | Badger | Pass | — | 48.34 | 39.45 | 15 | 8.92 |
| logic | oMLX | Pass | — | 101.33 | 95.40 | 50 | 9.52 |

Elapsed times are in seconds. Output and decode speed exclude title work and the closing reply on passing file tasks. A failed case has no successful file time.

## Interpreting the todo results

On the repeat, Badger finished the files 74.91 seconds earlier. About 26.70 seconds came from the interval before decoding, including client overhead. The other 48.21 seconds came from the decode interval. At oMLX's measured repeat rate, the extra 394 tokens would account for about 25 seconds. This is an arithmetic breakdown of observed timings. The engines sampled different responses.

Neither engine reported any prefix reuse on the main todo prompt, even on the repeat. Both reused some context after writing the files. Badger processed 40 new tokens for each closing turn, which took 3.66 and 3.56 seconds. oMLX processed 2,603 and 2,051 new tokens and took 20.55 and 19.34 seconds. Its automatic titles took 51.96 and 35.16 seconds and overlapped the main requests.

The earlier mixed-power suite is excluded. Its two todo runs pooled 19.60 tokens/s on Badger and 15.98 on oMLX. The new rates are about 4% and 2% higher. This comparison cannot establish a power effect. Cache history, prompt lengths and output lengths changed, and the GPU clock and wattage were not measured.

## Additional cases

**CSS edit.** Both stylesheets matched the expected bytes. Badger used `read → edit`. oMLX used `glob → read → edit`, failing the predeclared read-first rule. The oMLX file changed at 139.97 s and the chat ended at 145.06 s. Its 111.52 s to first main token included concurrent title work despite 2,342 cached tokens. The failed row includes all main calls, including the three-token close. Avoid comparing its decode figure directly with the successful row.

**JavaScript to JSON.** Both returned the expected object without tool calls. Badger completed in 48.34 s versus 101.33 s for oMLX. The main requests spent 39.45 and 95.40 s respectively reaching the first token. The short outputs make this primarily a startup and prompt-processing test.

## Where Badger spent time

On the first todo task the automatic title took 21.42 s, the main request took 30.14 s to start generating, and decoding took 78.22 s. The repeat spent 0.82 s on its title, 40.68 s to first main token and 78.97 s decoding. The faster title outweighed the slower main prefill. These timings come from the server. File timing also includes CLI overhead.

| Badger main request | First | Repeat |
|---|---:|---:|
| Prompt tokens reused | 0 / 10,268 | 0 / 10,261 |
| Expert misses per decoded token | 22.33 | 20.92 |
| Read stage in ms/token | 30.19 | 25.09 |
| Submit stage in ms/token | 0.73 | 3.34 |
| Total expert bank time in ms/token | 31.86 | 30.36 |
| Prefetched rows used / scheduled | 0 / 0 | 8,001 / 11,015 |

The [draft predictor](../badger_inference/adapters/deepseek_ahead.py) uses prior route history keyed by recent context, root and draft. The repeat used 72.6% of scheduled rows, with 3,014 extra reads. The [server counters](../badger_inference/server.py) are per request. Read and submit times are parts of bank time, and GPU work can overlap. The repeat shows why a lower read timer alone is insufficient evidence of a speedup. It saved 1.50 ms/token across the bank and just 0.10 tokens/s separated the two decode rates. Isolating the impact of prefetch requires a controlled on/off replay.

## Next experiments

1. **Test earlier prompt checkpoints.** A separate local probe with five fresh OpenCode sessions found 7,524 shared leading tokens using Badger's tokenizer. All ten tool schemas matched. Skill paths varied. The probe used a stub provider, so the actual scored prompts may diverge elsewhere. Try `BADGER_DEEPSEEK_EARLY_TOKENS=7168 ./examples/serve_deepseek_opencode.zsh` against the baseline and retain exact token matching. Track restored tokens, checkpoint cost and time to first token. Try 6,144 if the longer prefix misses.
2. **Measure prefetch precision and cost.** Compare draft prefetch off, two rows and the current six-row maximum per prediction on deterministic replay. Measure submit, read and total bank time, extra reads and throughput. Check target output equality and measure fresh tasks separately from repeats.
3. **Isolate automatic titles.** Compare with a fixed title or a small local title model while keeping the main tool inventory intact. Title inference can overlap the main request on oMLX. Do not subtract the entire title duration from wall time.
4. **Control output length and reasoning.** Keep the standard prompt unchanged. For a separate diagnosis, align reasoning, sampling and output limits where supported, alternate engine order and run at least three pairs. At 1,615 generated tokens the repeat would need about 27 tokens/s even with zero prefill to finish within a minute. At 20.44 tokens/s, decoding alone took nearly 79 seconds.
