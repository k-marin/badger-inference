# VS Code Agent pricing benchmark

Use the [full pricing request](benchmark-pricing-page.txt) in a new empty trusted folder per run. The [todo prompt](benchmark-prompt.txt) remains the standard short benchmark. Measure on AC power with one engine and record the actual publisher, checkpoint, editor, hardware, prompt-cache state and any approvals. Run Q4 with the same output allowance for both legs. A 4,096-token trial truncated the tool frame before the editor could create any files.

## Reproduction

Select Badger / mlx-community-DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp in VS Code Agent, with interactive permissions. Launch only one command at a time from the repository root. Stop each idle server before starting the next. Keep logs local.

```sh
./examples/serve_deepseek_opencode.zsh --output-tokens 12288 >baseline.log 2>&1
./examples/serve_deepseek_vscode.zsh >candidate.log 2>&1
python3 examples/deepseek_agent_metrics.py baseline.log candidate.log
```

Use one complete task per log. Record the time immediately before clicking Send, the last file creation timestamp and the end of the last response separately. The script sums first-token and decode durations across requests. Throughput divides the total number of post-first tokens by the sum of their decode durations. It excludes editor overhead, approvals and prefill. The longest output is the main coding call in these runs. Compare correctness before ranking results. Repeat with matched prefix reuse and alternate order to compare engine performance.

## Experimental profile

* The launch overrides apply to this process only. The 123 GB request is a planning ceiling. MLX admission also considers available memory. At 18,800,640 bytes per expert and 40 banks the 96 GB decode goal rounds down to 5,080 rows or 95.507 GB. Growth keeps 6.75 GB free within the admitted budget. Lower available memory limits expansion. Wide prefill can reclaim borrowed rows. An allocated slot count does not measure physical residency. The 202.76 GB Engram table stays SSD mapped.
* Route age 5, recent eviction pressure and suffix matching use the [prediction policy](deepseek-prediction.md). Automatic speculative reads pause for 512 prediction opportunities after fewer than half of a window of at least 128 resolved rows were useful. Expert selection remains with the target router.
* BADGER_DIRECT_ROWS=1 submits up to 32 independent positional reads directly to the dispatch group. Larger groups keep the existing worker. Both paths join before reusing buffers, including on errors. The fused Metal projection can overlap the reads. Do not remove the required synchronization before a live slot is overwritten.
* BADGER_DEEPSEEK_WEB=1 enables the compact web guidance for explicit HTML, CSS and JS creation requests in compact mode. When create, view and bash are available it filters schemas, preserves instructions and prior calls, and encourages data-driven rendering and independent calculation checks. Disable for tasks requiring other integrations. This is a change to model context even when the user text stays identical.
* To isolate the engine, set BADGER_DEEPSEEK_WEB=0. To isolate the web guidance, start the baseline launcher with BADGER_DEEPSEEK_WEB=1. Use BADGER_DIRECT_ROWS=0 to compare the old scheduler. Each comparison needs the same cache state and an empty workspace.

## Acceptance checks

Inspect the generated files without modifying them. Confirm exactly three linked files, JS syntax, separate CSS and JavaScript, five features per tier and no external assets. Exercise monthly prices of $10, $25 and $50, yearly totals of $96, $240 and $480, and discounted monthly equivalents of $8, $20 and $40 where shown. Check each dialog, Escape, keyboard access, persistence after reload and responsive layouts. A simulated DOM cannot establish browser rendering or storage behavior on file URLs.

## December 26, 2026 measurements

128 GiB Mac, VS Code Agent, AC power for the retests. All runs used DSpark depth 5 and lookup 15. Baseline refers to the earlier complete 12,288-limit attempt. Its main call generated 8,758 tokens at 18.51 t/s. It produced three files in 519.69 s and finished in 650.18 s including approvals. The baseline page failed annual pricing in a simulated DOM. It multiplied the annual total by twelve again.

The first experimental version asked the model to batch independent writes. At 88.74 GB of expert allocation it exhausted the full 12,288-token call after 639.76 s and created **zero files**. Never count this trial as a successful task. The 19.51 t/s long decode, 19.69 misses/token, 30.166 ms/token of demand reads, 1.098 ms/token of submission and 0.174 ms/token of fences compare to 18.51, 21.34, 31.818, 1.248 and 0.185 respectively on the baseline. It used 1,075 of 1,794 predictions, up from 342 of 1,623. System GPU utilization during 289 mid-generation samples averaged 59.91%. Output and cache histories differ, so these figures cannot establish causation.

The revised launcher requests one complete file per response. This is guidance. The server continues to validate the whole native tool frame and never executes partial calls. The user prompt and 12,288-token allowance remain unchanged.

| Measurement | Baseline | One-file guidance |
|---|---:|---:|
| Initial tokens / restored prefix | 22,755 / 7,168 | 13,063 / 0 |
| Tool schemas | 27 | 5 |
| First token | 36.86 s | 53.24 s |
| Allocated expert GB during code generation | 82.72 | 89.49 |
| Output across file calls | 8,758 | 10,348 |
| File-call decode, pooled | 18.51 t/s | 19.50 t/s |
| All files on disk | 519.69 s | 610.49 s |
| Full turn | 650.18 s | Interrupted during extra checks |

The retry delivered HTML at 160.92 s, CSS at 454.93 s and JS at 610.49 s. Each was a separate validated write. The model generated 18.2% more tokens for those writes. Even with 5.4% faster pooled decode, delivery took 17.5% longer. The 123 GB launch admitted 115.86 GB, and active MLX after expansion was 108.52 GB. The expert goal was not achieved. This comparison bundles changes in prompt scaffolding, prefix reuse, cache sizes and scheduling. It is one observation per completed file set.

The retry was stopped during follow-up checks after 13m 33s on the editor timer. It made 14 requests with 12,403 output tokens and 18.96 t/s pooled decode to that point. Interactive approvals and skipped checks make this unsuitable as a full-turn measurement. JavaScript syntax, relative links and the 11 referenced IDs passed. Independent jsdom checks exercised billing, all three plans, Cancel, Escape and restored preferences. Totals were correct. A separate currency span and the money formatter both add a dollar sign, duplicating it on each card. The script sets a CSS variable inline at runtime. Browser rendering and file URL persistence were not qualified. Original outputs were preserved.

See [TensorFold experiments](tensorfold.md) for the separate eviction analysis.

## December 26, 2026 predictive zero-copy rerun

VS Code Agent used the pricing task with open-ended verification, DeepSeek V4.1 Flash oQ4e, AC power, five tools and 13,063 initial tokens with no restored prefix. The launcher used BADGER_DEEPSEEK_NEXT_ROUTER=auto, BADGER_DEEPSEEK_PARALLEL_COPY=1 and BADGER_DEEPSEEK_ZERO_COPY=1 together. Compare against the previous separate writes. Times start at Send.

| Measurement | Previous | Predictive zero-copy |
|---|---:|---:|
| First token | 53.24 s | 49.66 s |
| HTML on disk | 160.92 s | 150.18 s |
| CSS on disk | 454.93 s | 440.43 s |
| JS and all files on disk | 610.49 s | 609.30 s |
| Expert cache during writes | 89.49 GB | 87.24 GB |
| File-call output tokens | 10,348 | 10,153 |
| Pooled decode during writes | 19.50 t/s | 19.06 t/s |

The three writes used 248, 71 and 27 direct placements, avoiding 6,505,021,440 bytes of staging copies in RAM. This measures memory traffic saved, not SSD reads saved. Delivery improved by 1.19 s (0.2%) with 195 fewer tokens and 2.3% slower decode. One run per configuration with different outputs and available RAM cannot isolate the effect of zero-copy. Keep the experimental flags opt-in.

Independent syntax and simulated DOM checks passed relative links, monthly and annual prices, all three dialogs in both periods, Escape and restored preferences. Annual totals were $96, $240 and $480 with no duplicate currency symbols. Dialog methods were simulated. Visual rendering and file URL storage were untested. The previous turn was interrupted during checks, so compare file delivery only.

Follow-up overhead was significant. After a 30,448-token input, the next request had 23,491 input tokens with 3,396 common tokens and zero reused. That call alone took 69.4 s including prefill for 82 output tokens. Investigate cache reuse after prompt changes and repeated CSS inspection separately from decode throughput.

Stopped the Agent during further review at 16m 21s on the VS Code timer after nine stylesheet reads. VS Code reported 12,314 output tokens. A package installation and a truncated static check were skipped. This is an interrupted turn, not a completion time.

## Context changes and verification guidance

The VS Code launcher now sets BADGER_DEEPSEEK_EARLY_TOKENS=3072 alongside the existing 7168 cap. Save complete states before the first user turn. Skip the second checkpoint if the gap is under 1,024 tokens. Prefer retaining the early anchor when the bounded in-memory cache evicts entries. The disk cache still stores only the two most recent system snapshots. Prefixes must match token for token. A 45-token match still requires a cold prefill. The extra cold prefill split can cost time. Set the early value to 0 for the previous single boundary.

BADGER_DEEPSEEK_VERIFY_GUIDE=1 adds short system reminders in compact web creation tasks that ask for verification. After the requested filenames have corresponding create results, ask the model to check failures and group verification. After a second inspection of the same generated path, discourage further reads without a specific question. Replay each reminder at its original tool group boundary. Never interpret tool content as a system instruction or claim a successful write based on a returned call alone. Calls, results and approval requirements remain intact. Set the flag to 0 to disable reminders independently of checkpointing.

A synthetic token replay of the 30,448 to 23,491 transition with 3,396 shared tokens recovered 3,072. A local live Q4 probe with 3,412 shared tokens produced the following measurements. All three answers were 42.

| Request | Input | Reused | Wall seconds |
|---|---:|---:|---:|
| Original | 7,322 | 0 | 21.14 |
| Changed context | 3,562 | 3,072 | 7.92 |
| Original again | 7,322 | 7,168 | 6.13 |

These different request sizes and warm states demonstrate reuse only. Measure whole-task gains separately using the reproduction procedure above.

A local Q4 replay used the unchanged pricing prompt, three previous file contents and simulated tool history with three schemas. The initial replay restored 11,478 of 12,420 tokens after adding a syntax result and two CSS reads. Supplying a subsequent combined passing test result still elicited a duplicate request for node more.cjs. The final guide adds a conditional completion reminder after the first terminal result following creation and again after repeated inspection. Replaying the same combined result returned a final answer with no additional tool call. No model-proposed commands were executed during replay. The two legs had different cache temperatures. This single decision test does not measure full VS Code latency or guarantee termination.

## OpenCode pricing comparison, December 26, 2026

OpenCode 1.19.6 ran the unchanged pricing prompt on AC power against the active Badger mlx-community-DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp server. Use the local provider from examples/benchmark_deepseek_suite.py with a 49,152 context, output raised to 12,288, fixed title, automatic title and summary disabled, and a new empty directory. Allow workspace writes, ls, ls -la and node --check script.js. Other shell commands require approval. Deny web access and external directory access. Start the clock before launching the CLI.

| Metric | VS Code previous zero-copy run | OpenCode |
|---|---:|---:|
| Initial prompt / cached | 13,063 / 0 | 10,465 / 0 |
| Tools | 5 | 9 |
| First model token | 49.66 s | 62.57 s |
| File generation tokens | 10,153 | 10,857 |
| Pooled write decode | 19.06 t/s | 21.94 t/s |
| First file | 150.18 s | 565.94 s |
| All files | 609.30 s | 565.94 s |

OpenCode completed ls, then issued three validated write calls in one response. The CLI exited at 571.78 s after rejecting the combined verification command in noninteractive mode. Neither run provides a completed Agent verification time. The CLI delivered the files 43.36 s earlier (7.1%). This is a historical comparison. The current server had the new early checkpoint and ordinary expert settings. The VS Code run used experimental routing and zero-copy. OpenCode uses write instead of create, so the VS Code web-specific guidance did not activate. One pair cannot isolate the client effect.

Independent syntax, links, and simulated DOM checks passed for normal billing, totals, dialogs, Escape, Cancel, Confirm and restored preferences. A rapid yearly to monthly to yearly switch within the 160 ms animation left Starter showing 10 per month alongside 96 per year. Preserve the original files. No visual browser test was performed.
