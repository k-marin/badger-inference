# Flash Next benchmark

## Direct Metal verification

On 31 December 2026, the M5 Max with 128 GiB ran Flash Next Q4 with DFlash2 through the local HTTP frontend. The [direct encoder](README.md#direct-metal-verification) averaged **138.78 tokens/s** across two single-path launches, compared with **139.69 tokens/s** for the regular backend. Splash 1.9.3 averaged **174.85 tokens/s** in one launch. The direct encoder remains off by default.

The [42 request records](../../docs/flash-direct-metal.jsonl) include text hashes, acceptance counts, rounds and timings. Each server ran alone with an arithmetic warmup and two rotations of the HTML, Swift and CSV coding prompts in `bench.py`. Each row below pools 2,298 tokens after the first streamed tokens. The table follows launch order. These are throughput and replay checks with no grading of the generated programs.

| Backend | Tokens/s | Tokens/cycle | Stream ms/cycle | Target ms/cycle | Cycles |
|---|---:|---:|---:|---:|---:|
| Regular | 145.12 | 4.224 | 29.11 | 26.32 | 544 |
| Direct | 144.55 | 4.224 | 29.22 | 26.41 | 544 |
| Direct, 16-row budget | 113.43 | 4.596 | 40.52 | 37.55 | 500 |
| Regular, 16-row budget | 114.22 | 4.596 | 40.24 | 37.37 | 500 |
| Splash, automatic | 174.85 | 4.768 | 27.27 | — | 482 |
| Direct, repeat | 133.45 | 4.224 | 31.65 | 28.69 | 544 |
| Regular, repeat | 134.65 | 4.224 | 31.37 | 28.41 | 544 |

The native runs used full ten-expert verification, automatic depth, compact checkpoints, paired experts, M5 vocabulary projections, Q8 draft and shortlist. The wide runs added `BADGER_DFLASH_TREE=1 BADGER_DFLASH_TREE_ROWS=16 BADGER_DFLASH_OVERLAP=1` with the original wide attention fallback. Splash used `./badger serve flash-next --splash`. The worker logged four direct dispatches in every direct launch. All 18 direct responses matched their corresponding controls in text hash, cycles and accepted and proposed token counts.

The [C++ encoder](BadgerVerification.cpp) combines four graph nodes into one scheduled operation. It still runs four GPU kernels. The measurements show no reduction in target wall time. Differences between launch pairs exceed the small differences within pairs. Target timing includes host submission and waiting, so these numbers alone cannot separate CPU encoding cost from shader execution time. At 4.224 emitted tokens per cycle, 200 tokens/s requires a total cycle time of 21.12 ms.

## Wide expert grouping and GPU submission

On 31 December 2026 we ran nine launches on the M5 Max with 128 GiB. The [54 request records](../../docs/flash-grouped-verify.jsonl) include streamed timings, SHA-256 hashes and speculative counters. Each launch used an arithmetic warmup followed by two rotations of the HTML, Swift and CSV coding tasks in `bench.py`. Each rate pools 2,298 visible tokens after the first tokens. The coding prompts measure speed and text agreement without grading program correctness.

The [single-path command](README.md#recurrent-checkpoints) used the Jundot Flash Next Q4 target, DFlash2, automatic depth, compact checkpoints, paired experts, M5 heads, Q8 draft and shortlist. Wide added `BADGER_DFLASH_TREE=1 BADGER_DFLASH_TREE_ROWS=16 BADGER_DFLASH_OVERLAP=1`. All native runs retained all ten experts. Splash used the same target and draft through `./badger serve flash-next --splash` with automatic scheduling. The table follows launch order. Each row compares text to its width control, with Splash compared to the single path.

| Mode | Tokens/s | Tokens/cycle | Stream ms/cycle | Target ms/cycle | Matches |
|---|---:|---:|---:|---:|---:|
| Wide control | 72.35 | 4.596 | 63.52 | 57.36 | 6/6 |
| Wide, grouped attention MoE | 66.89 | 4.402 | 65.82 | 59.71 | 2/6 |
| Wide, grouped attention MoE and early submission | 64.41 | 4.402 | 68.35 | 61.98 | 2/6 |
| Single path | 93.85 | 4.224 | 45.01 | 39.72 | 6/6 |
| Single path, early submission | 94.96 | 4.224 | 44.48 | 39.24 | 6/6 |
| Splash 1.9.3 | 142.27 | 4.738 | 33.30 | — | 0/6 |
| Single path, early submission every 12 layers | 95.19 | 4.224 | 44.38 | 39.23 | 6/6 |
| Wide, early submission every 12 layers | 67.99 | 4.596 | 67.60 | 61.47 | 6/6 |
| Single path, control repeat | 96.51 | 4.224 | 43.77 | 38.56 | 6/6 |

The [grouped fork switch](README.md#wide-expert-grouping-and-gpu-submission) extends the grouped projection path after attention above eight tree rows. Compared with the original wide control, the run took 522 cycles instead of 500 and changed four responses. It also increased target time per cycle. Earlier submission preserved all six output hashes in every comparison with the same expert path. The single-path control repeat exceeded both scheduling trials. Both switches remain disabled by default.

On the fastest native run, target verification alone averaged 38.56 ms. With 4.224 emitted tokens per cycle, the budget for the entire cycle was 29.69 ms to equal this Splash run and 21.12 ms to reach 200 tokens/s. Target timings include host submission and waiting. Other applications were active and both engines ran slower than in the previous session. The figures do not isolate hardware utilization or a change in performance across sessions.

Separate Metal trials tested six output tile orders for down projections, five output widths, and paired Q4 vector loads for gate and up projections. The smaller down tiles helped when most tokens shared experts and slowed down less overlapping routes. No tested layout consistently improved the combined projections. The release worker retains the original tile layout.

## Shared expert reads and projection fusion

On 31 December 2026 the M5 Max with 128 GiB ran Flash Next Q4 and DFlash2 through the same HTTP frontend, one server at a time. Each launch had an arithmetic warmup followed by two rotations of the HTML, Swift and CSV tasks from `bench.py` with 384 visible tokens per response. Rates pool 2,298 tokens after the first tokens. The [60 request records](../../docs/flash-moe-reuse.jsonl) include timing, cycle counts and SHA-256 hashes. These tests measure throughput and text agreement. They do not grade the code.

The [single-path command](README.md#recurrent-checkpoints) used compact checkpoints, paired experts, M5 vocabulary projections, Q8 draft, shortlist and automatic depth. Wide adds `BADGER_DFLASH_TREE=1 BADGER_DFLASH_TREE_ROWS=16 BADGER_DFLASH_OVERLAP=1`. Splash ran with automatic scheduling. Each native variant compares text against the first baseline for its own width policy. Splash compares against the single path.

| Setting | Tokens/s | Tokens/cycle | ms/cycle | Cycles | Text matches |
|---|---:|---:|---:|---:|---:|
| Single path | 147.41 | 4.224 | 28.66 | 544 | 6/6 |
| Single path, reuse | 137.08 | 4.224 | 30.82 | 544 | 6/6 |
| Single path, reuse and fusion | 147.13 | 4.224 | 28.71 | 544 | 6/6 |
| Wide, first baseline | 101.01 | 4.596 | 45.50 | 500 | 6/6 |
| Wide, four-token reads only | 114.92 | 4.596 | 39.99 | 500 | 6/6 |
| Wide, reuse and fusion | 109.69 | 4.596 | 41.90 | 500 | 6/6 |
| Wide, repeat baseline | 115.78 | 4.596 | 39.70 | 500 | 6/6 |
| Wide, reuse | 116.30 | 4.596 | 39.52 | 500 | 6/6 |
| Wide, final baseline | 113.82 | 4.596 | 40.38 | 500 | 6/6 |
| Splash 1.9.3 | 174.71 | 4.578 | 26.20 | 502 | 0/6 |

[Reuse](README.md#shared-expert-reads-and-projection-fusion) shares the Q8 expert weights across four tokens and finds Q4 partners during ranking. The initial four-token trial retained the original two-pass router. Fusion eliminates the standalone scaled SiLU step for each eligible Q8 mixer projection. Both settings remain opt-in. The first wide baseline started with a 72.14 tokens/s request and reached 113.94 tokens/s over its second rotation. Using only that first launch as the control overstates the benefit of reuse.

The final wide reuse run reached 116.30 tokens/s against 113.82 immediately afterwards (+2.2%) and 115.78 in the earlier repeat (+0.4%). Those margins are within the observed variation. Neither optimization produced a repeatable single-path improvement. A separate command-buffer trial with limits of 2,048 MB and 48 operations reached 133.09 tokens/s on the single path with reuse. The worker retains its 128 MB and 16 operation limits.

With both changes, wide verification emitted 4.596 tokens per cycle versus Splash’s 4.578. Badger spent 38.76 ms per cycle in target verification alone. At 4.596 tokens per cycle the entire cycle needs to finish in 26.31 ms to match this Splash run and 22.98 ms for 200 tokens/s. These are wall-clock measurements and include host submission and waiting. Output differences between engines and varying launch conditions limit comparisons.

### Metal checks

`verify_routes.py --kernels "$KERNELS" --bench` compared paired Q4 projections with and without shared Q8 reads. Exact FP16 comparisons covered 17,759,424 activations and gate values across widths 1–16 with five or ten routes. The timings below include gate, up and down kernels with ten routes, eight weight banks and ten alternating trials. They exclude route selection. Each cell reports baseline and reuse median microseconds per block.

| Rows | Shared routes | Disjoint routes | Partial overlap | Random routes |
|---|---:|---:|---:|---:|
| 8 | 245.97 / 239.12 | 429.69 / 428.78 | 263.97 / 264.87 | 342.95 / 327.52 |
| 12 | 361.28 / 349.11 | 621.10 / 624.45 | 427.51 / 385.18 | 483.87 / 427.21 |
| 16 | 484.89 / 461.86 | 839.95 / 836.73 | 525.15 / 501.95 | 607.62 / 539.68 |

`verify_mix.py` checked the FP16 gate, unmodified injection columns and final mixture at widths 3–16 with both 320 and 324 output columns. With the weights hot, separate and fused pairs of projections took 24.05 / 23.18 µs at four rows, 35.21 / 34.84 µs at eight, 52.44 / 50.03 µs at twelve and 65.46 / 64.51 µs at sixteen. The medians cover twelve alternating trials of 32 projection pairs per batch.

A discarded prototype also combined residual injection and RMS normalization. It passed synthetic checks but changed four of six wide responses. A diagnostic worker found a normalization mismatch on a seven-row block. The shipped path keeps the original normalization.

## Fused tree verification

On 31 December 2026 we ran the release worker on an M5 Max with 128 GiB. Each server ran alone through the same HTTP frontend with Flash Next Q4 and DFlash2. Each launch used one arithmetic warmup and two rounds of the three coding prompts in `bench.py`, capped at 384 visible tokens per request. Every rate pools 2,298 tokens after the first streamed tokens. The [24 request records](../../docs/flash-fused-tree.jsonl) contain hashes, cycle counts and timings. The tests measure speed and output agreement without grading the generated programs.

The [native command](README.md#experimental-branching-and-overlap) used compact checkpoints, paired experts, M5 heads, Q8 draft, draft shortlist and automatic depth. The baseline disabled tree and overlap. Adaptive enabled both. The explicit budget added `BADGER_DFLASH_TREE_ROWS=16`. Splash 1.9.3 used `./badger serve flash-next --splash` with automatic scheduling.

| Mode | Tokens/s | Emitted per cycle | Stream ms/cycle | Cycles | Accepted / proposed | Baseline text matches |
|---|---:|---:|---:|---:|---:|---:|
| Native single path | 137.71 | 4.22 | 30.67 | 544 | 1758 / 2424 | 6/6 |
| Adaptive tree and overlap | 130.73 | 4.34 | 33.17 | 530 | 1772 / 2664 | 2/6 |
| 16-row budget and overlap | 95.71 | 4.60 | 48.02 | 500 | 1800 / 3954 | 2/6 |
| Splash | 165.75 | 4.68 | 28.24 | 491 | 1811 / 3835 | 0/6 |

Adaptive branching peaked at 15 rows. The target selected an alternative on 32 of 98 fork cycles. With the explicit budget it reached 16 rows and selected alternatives on 68 of 290 fork cycles. The extra rows brought useful tokens per cycle within 2% of Splash. Cycles took 70% longer. Native host profiling measured 27.77, 30.49 and 44.84 ms per cycle in target verification respectively. Those intervals include submission, waiting and any overlapping work. Different outputs and one launch per mode limit causal attribution. Neither tree option is enabled by default.

At 4.596 emitted tokens per cycle, the budget for 200 tokens/s is 22.98 ms. Reducing the cost of wide verification is the largest remaining problem in this comparison. The [implementation comparison](../../docs/flash-splash.md#what-changes-in-speculative-decoding) describes differences in candidate selection and execution.

### GPU overlap

A three-second Metal System Trace on the M5 Max captured the adaptive tree and overlap configuration during development, before the sparse path and final width policy changes. An instrumentation build labeled each MLX command buffer with its stream index before submission. The worker uses the default stream for the main graph and a separate stream only for DFlash2 cache projection. The labels were removed for throughput runs.

The [88 draft intervals](../../docs/flash-tree-overlap.csv) come from `xctrace export` tables `metal-application-command-buffer-submissions` and `metal-gpu-intervals`. Joining by command buffer ID identified 13,128 main-stream compute intervals and 88 draft-stream intervals. Two unlabeled compute intervals were excluded. After merging overlapping intervals within each stream, 87 draft intervals intersected the main stream, covering 18.527 of 18.687 ms of draft GPU time. That is about 0.21 ms per draft submission. These GPU intervals confirm concurrent queue activity. They cannot identify simultaneous instructions on individual GPU cores, establish an equivalent latency saving, or show that the full next draft runs alongside the target.

### Numerical checks

The Metal test compares outputs, final states, convolution windows and compact recurrent updates with independent paths for packed and unpacked projections at 4, 8 and 16 total rows. The attention test uses an FP32 reference with absolute tolerance 0.0003 and relative tolerance 0.002. The M5 projection check covers widths 3 through 16 including both vocabulary ranges. The router test covers widths 2 through 16.

Different matrix widths can change the target winner. In the final factorial replay the explicit 16-row budget produced token 283 after 27 matching tokens. Adaptive branching and single-token greedy decoding produced 16075. An earlier wide build also produced 16075 where its separate six-row check produced 283. The strict cross-width diagnostic reports such differences. The explicit-budget test checks exact greedy counting, deterministic code replay and same-width isolation by perturbing off-path tokens. It does not require the wide code continuation to match greedy. The adaptive test retains full greedy replay and strict serial-path comparison.

## Branching and overlap

On 31 December 2026 the M5 Max with 128 GiB ran Flash Next Q4 and DFlash2 through the same local HTTP frontend. The [native command](README.md#experimental-branching-and-overlap) used the two switches in the combinations below. Splash 1.9.3 ran with `./badger serve flash-next --splash` and automatic scheduling. Each server ran alone, with an arithmetic warmup followed by two rotations of the three `bench.py` coding prompts capped at 384 visible tokens. The [request records](../../docs/flash-tree.jsonl) include output hashes, timing and worker counters. The prompts test throughput without grading the generated programs.

| Mode | Tokens/s | Emitted per cycle | Stream ms/cycle | Cycles | Accepted / proposed | Baseline text matches |
|---|---:|---:|---:|---:|---:|---:|
| Native baseline | 144.18 | 4.22 | 29.30 | 544 | 1758 / 2424 | 6/6 |
| Branching | 141.64 | 4.30 | 30.38 | 534 | 1768 / 2544 | 4/6 |
| Overlap | 132.12 | 4.21 | 31.86 | 546 | 1756 / 2430 | 4/6 |
| Both | 140.69 | 4.29 | 30.47 | 536 | 1766 / 2570 | 6/6 |
| Splash | 187.61 | 4.77 | 25.41 | 482 | 1820 / 4063 | 0/6 |

Every row pools 2,298 tokens after the first streamed token of each request. The cycle time divides the same first-to-last streaming durations by total cycles. Acceptance counts can include predictions beyond the output cap and the engines budget different numbers of alternatives. Use emitted tokens per cycle to compare useful work.

With both switches on, the target chose 26 of 78 forks, accepting 38 tokens on those suffixes. That saved eight cycles overall compared with the matching baseline text. The extra cost per cycle outweighed the savings. The worker queued 530 next drafts early. This measures submissions, without a GPU trace of simultaneous execution. The overlap-only run slowed during the second rotation. A single launch per mode and differences in generated text limit the precision of these comparisons.

At 4.29 tokens per cycle, 200 tokens/s requires about 21.44 ms per cycle. Even reaching Splash’s measured cycle time at that acceptance would yield about 169 tokens/s. This earlier revision shared projections and expert work across two paths, with separate attention and recurrent updates. Splash supports a larger tree and a different execution schedule. See the [implementation comparison](../../docs/flash-splash.md#what-changes-in-speculative-decoding). Both native experiments remain off by default.

### Lookup with branching and overlap

With `BADGER_DFLASH_LOOKUP=1` on both servers and `BADGER_BENCH_COPY=1` for the client, lookup alone measured 206.05 tokens/s and lookup with both switches measured 213.41 tokens/s. Each launch passed all four exact 384-token prefix checks, including the requested edit. Each used 194 cycles and accepted 1,160 of 1,168 lookup proposals. The combined run launched 22 drafts early and had zero forks. The high rate applies to these repetitive tasks. The test provides no evidence of a branching gain.

## DFlash2 acceptance and Splash

On 31 December 2026 the M5 Max with 128 GiB ran one server at a time using the Jundot Flash Next Q4 target and pinned DFlash2 draft. Native runs used [these flags](README.md#dflash2-history-lookup) with lookup disabled unless indicated. Splash used `./badger serve flash-next --splash` and its default automatic scheduling. Each launch ran an arithmetic warmup and `bench.py` with two or four rotations of HTML, Swift and Python, 384 tokens each. The [94 successful request records](../../docs/flash-acceptance.jsonl) include output hashes, counters and timing. Experiments changed the verification width, which can change text. The three coding tasks were capped throughput tests without correctness grading.

| Configuration | Requests | Tokens/s | Tokens/round | Stream ms/round | Baseline text matches |
|---|---:|---:|---:|---:|---:|
| Native baseline | 12 | 140.68 | 4.22 | 30.03 | 12 |
| Native history lookup, 16-token minimum | 12 | 145.52 | 4.22 | 29.03 | 12 |
| Lookup and confidence exponent 1.0 | 12 | 135.96 | 4.22 | 31.07 | 0 |
| Exponent 0.85 | 6 | 141.33 | 4.44 | 31.39 | 4 |
| Exponent 0.55 | 6 | 138.34 | 4.52 | 32.70 | 2 |
| Splash 1.9.3 | 12 | 190.58 | 4.75 | 24.94 | 0 |
| Splash second launch | 6 | 188.01 | 4.72 | 25.10 | 0 |
| Splash `--verify-rows all` | 6 | 194.69 | 4.79 | 24.59 | 0 |

Pooled rates divide visible tokens after the first chunk by stream seconds. Round counts come from the native verifier or Splash’s reported speculative cycles. Milliseconds per round include streaming overhead. The 16-token lookup had zero hits on these coding prompts. The native baseline and lookup both took 1,088 rounds, so the throughput difference does not establish a coding speedup. Lowering the default exponent of 1.5 increased the number of proposals but cost extra target time. Splash checked 8.70 candidates per cycle on the first launch against Badger’s 4.46. Its [branching verifier and scheduler](../../docs/flash-splash.md#what-changes-in-speculative-decoding) make the raw acceptance percentages difficult to compare. With `--verify-rows all`, Splash limited verification to eight rows and still led on this sample. This suggests that raising Badger’s row limit alone would leave part of the gap. Separate launches and different outputs limit causal conclusions.

### Copy and edit

With `BADGER_BENCH_COPY=1`, the same worker ran two repetitions each of source copying and a targeted Python edit. All four outputs had to match the expected 384-token prefix including the requested change. The baseline reached 214.76 tokens/s. An initial eight-token lookup without continuation tracking reached 197.36 and frequently guessed the wrong function. It was replaced. The 16-token lookup reached 233.80 tokens/s and the target accepted 1,160 of 1,168 lookup proposals. It skipped 168 neural drafts over 194 rounds. Both variants reproduced the baseline text. The gain came from reduced drafting time on repeated text. It does not establish 200 tokens/s on general coding prompts.

Splash failed the first copy check in the second automatic run. A fresh automatic run and an eight-row run both returned 384 visible tokens beginning with a Markdown code fence instead of the requested Python definition. The unchanged prefix requirement rejected both responses before the edit task ran. No failed response contributes to the timing table.

## Paired Q4 routing

On 31 December 2026 the 128 GiB M5 Max ran the [compact checkpoint command](README.md#recurrent-checkpoints) on the Jundot Flash Next Q4 target with DFlash2, automatic verification width, paired experts, M5 heads, a Q8 draft and draft shortlist. Each fresh server ran `bench.py OUTPUT_PREFIX 4` after an arithmetic warmup. Four rotations of HTML, Swift and Python at 384 tokens yielded twelve requests per launch. The [72 request records](../../docs/flash-q4-mix.jsonl) include text hashes and profile timings. The launch order was Base, New, New2, Base2, Route and Route2. Rates use total tokens after the first visible chunk divided by total stream time.

| Variant | First launch t/s | Second launch t/s | Pooled t/s | Target ms/round |
|---|---:|---:|---:|---:|
| Existing paired path (Base) | 145.71 | 144.87 | 145.29 | 26.26 |
| Precomputed mixture weights (New, removed) | 142.89 | 144.07 | 143.48 | 26.60 |
| One routing scan and contiguous Q4 rows (Route, opt-in) | 142.19 | 142.36 | 142.28 | 26.85 |

All generated text matched the corresponding baseline prompt, with 2,176 verification rounds per variant. These throughput tests did not grade the generated code. Each variant ran in its own build before the final runtime switch was added. The last two launches came after the controls, so temperature and system load may affect the comparison. The existing path remains the default.

In the initial combined gate, up and down test with eight tokens, selecting ten experts per token from a pool of 25 reduced the median from 290.08 to 271.24 µs with contiguous rows. With all ten experts shared the median rose from 246.50 to 249.90 µs. Repeating the test after adding the switch gave 297.80 and 275.57 µs for partial overlap and 250.38 and 254.27 µs for full overlap. The microbenchmark excludes routing. The isolated down projection also benefited slightly from precomputed mixture weights, but moving the computation into the up kernel slowed the complete model. The [paired comparison](README.md#expert-grouping-and-draft-experiments) times both projections to capture these tradeoffs.

## Recurrent checkpoints

On 31 December 2026 the M5 Max with 128 GiB ran the [compact checkpoint command](README.md#recurrent-checkpoints) and Splash 1.9.3 via `./badger serve flash-next --splash`. Each set used `bench.py OUTPUT_PREFIX 2` with an arithmetic warmup and two rotations of HTML, Swift and Python capped at 384 tokens per request. Each warm set reused its server. Rates pool visible tokens after the first chunk over stream time. Native draft, verification and other times are weighted by round count. [Request timings and output hashes](../../docs/flash-delta.jsonl) include all 72 requests, including the excluded trial.

| Configuration | First six t/s | Warm six t/s | Pooled t/s | Draft ms | Verify ms | Other ms |
|---|---:|---:|---:|---:|---:|---:|
| Previous worker | 135.54 | 134.46 | 135.00 | 2.79 | 27.64 | 0.87 |
| Staged with compact checkpoints | 141.08 | 135.09 | 138.02 | 2.70 | 27.74 | 0.17 |
| Splash | 161.44 | 162.55 | 162.00 | — | — | — |
| Compact with early async replay (removed) | 132.03 | 123.84 | 127.80 | 2.92 | 29.96 | 0.18 |
| Staged with full checkpoints, retest | 126.63 | — | 126.63 | 2.95 | 29.59 | 0.83 |
| Previous worker, retest | 118.38 | — | 118.38 | 3.08 | 31.77 | 0.83 |

The first staged-only trial (`deltaStage`, 124.41 and 113.81 t/s) overlapped a build during the warm set. The table uses the clean `deltaStage2` retest. All native requests matched the previous worker’s text for their prompt. Splash matched two of twelve. These capped responses were not graded for correctness. The baseline drift exceeded the 2.2% initial pooled gain. Compact replay stays opt-in. Native verification alone took 27.74 ms against a total budget of 21.12 ms per round at 200 tokens/s (4,596 tokens in 1,088 rounds).

For eight tokens across 36 recurrent layers and 48 value heads, the seven intermediate recurrent checkpoints shrink from 756 MiB to 11.86 MiB. This excludes convolution checkpoints, the final state and the 108 MiB input state retained for replay. The packed eight-row kernel in `verify_delta.py` measured 101.19 µs before and 67.58 µs with staging and compact storage, excluding replay. Every tested output and reconstructed prefix matched bit for bit at widths one through eight with packed and separate inputs.

## Grouped experts and draft bandwidth

On 31 December 2026 the M5 Max with 128 GiB ran the Jundot Flash Next Q4 model and the same pinned DFlash2 draft through the Badger HTTP frontend. Splash used its 1.9.3 Metal runtime. Native Swift used `--verify-rows auto --m5-matmul heads` and paired experts unless marked grouped. Each run of `python3 native/flash-next/bench.py OUTPUT_PREFIX 2` followed an arithmetic warmup with two rotations of HTML, Swift and Python, 384 tokens per prompt, greedy decoding and thinking off. Only one server ran at a time. Warm repeats reused the same loaded process. Pooled rates sum tokens after the first visible chunk and divide by total first-to-last chunk time. [All 66 requests](../../docs/flash-m5-experts.jsonl) include output hashes and client timing.

| Configuration | Tokens/s | Rounds | Draft ms/round | Verify ms/round |
|---|---:|---:|---:|---:|
| Native paired baseline | 127.99 | 532 | 4.84 | 28.03 |
| Grouped tensor prototype | 103.47 | 550 | 4.79 | 34.71 |
| Grouped tensor, split reduction | 122.28 | 512 | 4.86 | 30.92 |
| Paired, Q8 draft | 124.38 | 526 | 4.39 | 29.89 |
| Paired, draft shortlist | 118.95 | 548 | 3.70 | 30.75 |
| Paired, Q8 draft and shortlist | 121.44 | 544 | 3.29 | 30.66 |
| Same worker, warm repeat | 135.80 | 544 | 2.78 | 27.43 |
| Q8 draft and shortlist, verification stride 2 | 123.71 | 544 | 2.97 | 30.39 |
| Splash first launch | 195.54 | — | — | — |
| Splash second launch | 175.72 | — | — | — |
| Splash second launch, warm repeat | 186.59 | — | — | — |

The Q8 draft and shortlist averaged 128.22 tokens/s across the initial and warm sets. Splash averaged 185.60 across its three sets. Launch conditions varied. The warm gain alone does not establish an advantage over the paired baseline. Shortlist and grouped variants changed HTML and Swift output, while the CSV output matched the baseline. These are capped throughput tests without functional grading.

The split kernel combines four SIMD groups per expert tile and unpacks four Q4 values per lane. At eight rows with all routes shared the numerical test covered 80 routes across ten unique experts. Sparse tiles and the separate combine pass still make the grouped path slower on the coding prompts. For the best warm native run, 2,298 emitted tokens in 544 rounds allow 21.12 ms per round at 200 tokens/s. Verification alone took 27.43 ms. The attempted MLX fast synchronization override failed at startup because the bundled library lacked `fence_wait`. It was removed before timing stride 2. All new options remain disabled by default.

## M5 tensor multiplication

On 2026-12-31 the M5 Max ran the Jundot Flash Next Q4 target with native Swift DFlash2, paired experts, adaptive verification, fused draft convolution and no prefix cache. One worker ran at a time. After six short warmups each worker generated 384 tokens twice for each of the HTML, Swift and Python prompts in `bench.py`, with thinking off. Decode speed pools tokens after the first over first-to-last token times. Matching means the output token fingerprint matched the paired baseline for that prompt.

| `--m5-matmul` | Decode tokens/s | Draft ms/round | Verification ms/round | Matches |
|---|---:|---:|---:|---:|
| Omitted | 126.77 | 4.92 | 28.14 | 6/6 |
| `draft` | 128.42 | 4.91 | 27.70 | 6/6 |
| `heads` | 129.66 | 4.78 | 27.53 | 6/6 |
| `full` | 128.53 | 4.85 | 29.21 | 2/6 |

The initial prototype used tensor multiplication on recurrent projections at every eligible width and reached 118.51 tokens/s. Full mode now keeps the original path for recurrent blocks under six rows. HTML and Swift outputs still differed from the baseline in full mode. The 2.3% observed gain with `heads` is small enough that launch conditions could matter. One worker launch per mode does not establish a general speedup. These runs measured throughput and token agreement only.

In `python3 native/flash-next/verify_m5.py --bench`, the eight-row vocabulary projection took 6.04 ms with the original Q8 kernel and 1.51 ms with the tensor kernel. These are median isolated dispatch times on synthetic inputs. The worker also performs expert routing, recurrent updates, attention and cache operations. With `heads`, 2,298 timed tokens over 532 rounds give a 21.60 ms total round budget at 200 tokens/s. Verification alone averaged 27.53 ms.

## Swift verification kernels

On 2026-12-31 the M5 Max ran Jundot Flash Next Q4 with Swift DFlash2, adaptive width (`--verify-rows auto`), fused draft convolution, prefix reuse off and all ten routed experts. Each launch warmed up with six short generations, then ran the HTML, Swift and Python prompts from `bench.py` directly with thinking off and 384 output tokens each. Tokens/s pools all tokens after the first over their elapsed time. Each pass used a separate worker per configuration. The second pass reversed the order of the three repeated configurations. Only the experimental INT8 implementation changed between builds among the kernels measured here.

| Additional flags | First pass t/s | Second pass t/s | Pooled t/s | Verification ms/round | Prompts matching baseline |
|---|---:|---:|---:|---:|---:|
| None | 126.05 | 115.78 | 120.70 | 29.62 | 6/6 |
| `--paired-experts` | 128.41 | 121.22 | 124.71 | 28.58 | 6/6 |
| `--wide-verify` | 125.42 | 126.84 | 126.13 | 28.80 | 2/6 |
| Both | 126.24 | — | 126.24 | 28.54 | 1/3 |
| Both and revised `--activations int8` | — | 109.14 | 109.14 | 34.43 | 1/3 |

Pairing improved pooled throughput by 3.3%. Variation between launches exceeded that difference. The comparison used token fingerprints and did not score code quality. Wider packing changed the HTML and Swift completions. The first INT8 prototype achieved 101.15 tokens/s. Four lanes per activation group and limiting quantization to the recurrent verification projections improved that result, but the added work still cost more than it saved. All three options remain off by default.

The paired Metal test matched 985,740 top-ten and 537,740 top-five FP16 activation and gate values bit for bit against the unpaired kernel. The INT8 test checked signed quantization and the affine result against a separate reference at input dimensions 2,560 and 6,144 and widths three through eight. These checks cover kernel arithmetic, not model quality.

## Adaptive DFlash2 verification

On 2026-12-31, one resident Swift worker on the M5 Max ran the three coding prompts from `bench.py` directly with the Jundot Flash Next Q4 chat template, thinking off, prefix reuse off, and fused draft convolution enabled for both modes. Each prompt ran twice per mode with 384 output tokens, alternating which mode ran first across prompts. Rates pool decode time after the first token. These runs measured throughput only. Token IDs were stable across repeats within each mode and differed between modes on all three prompts.

| Verification | Tokens/s | Rounds | Tokens/round | Draft ms/round | Target ms/round |
|---|---:|---:|---:|---:|---:|
| Fixed | 117.64 | 494 | 4.65 | 5.07 | 33.93 |
| Adaptive | 125.74 | 532 | 4.32 | 4.98 | 28.35 |

A second paired run with the same protocol compared the adaptive scheduler with fixed cost estimates (`auto`) against the request-local fit (`measured`). The fit took 524 rounds versus 532 and achieved 128.88 versus 127.44 tokens/s. One Swift LRU output changed between measured repeats. The 1.1% difference is too small to establish a general speedup.

At 4.32 tokens per round, 200 tokens/s requires 21.6 ms for the whole round. Target verification alone exceeds that budget.

## DFlash2 on Flash Next Q4, 2026-12-31

One [subscription prompt](../../docs/benchmark-template.md#subscription-prompt-test) per configuration on an M5 Max with 128 GiB on AC power. Jundot/Qwen3.8-Flash-Next-oQ4e-mtp, 95 GB target, thinking off, greedy decoding, OpenCode 1.19.6, 65,536 context and 16,384 output limit. Compact mode off on Badger. Each run started with a loaded model and zero matching prompt tokens. Both DFlash2 runs used incoai revision 99c1a314. Each app passed all six groups on round zero using the same verifier, Playwright 1.66.1 and Chromium 161.0.8219.4.

| Engine | Three files (s) | Final reply (s) | Requests | Output tokens | Pooled decode (tokens/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Badger MTP depth 4 | 113.62 | 128.15 | 8 | 13,705 | 127.3 |
| Badger DFlash2 | 111.97 | 128.96 | 9 | 13,902 | 126.0 |
| Splash 1.9.3 DFlash2 | 60.55 | 75.37 | 7 | 13,165 | 225.8 |

DFlash2 completed a CSS edit at 113.34 s before verification. The three initial file writes emitted 13,466 tokens after the first tokens in 2,283 rounds (5.90 tokens per round). Drafting averaged 6.32 ms and target verification averaged 38.25 ms. MTP emitted 13,451 tokens in 2,940 rounds (4.58 per round). Wider verification consumed the gains from fewer rounds. This trial supports keeping MTP as the default. Different outputs, tool calls and engine timing boundaries limit the comparison.

## Prompt-copy verification on Flash Next Q4

Local API, one worker at a time, Jundot/Qwen3.8-Flash-Next-oQ4e-mtp,
95 GB target, SSD n-grams, adaptive MTP up to four, strict shortlist,
temperature zero, thinking and compact mode off. Prefix reuse disabled.
One arithmetic warmup before each suite. Four repetitions per case,
384 visible tokens per result. Pooled rates divide tokens after the initial
chunk by the total first-to-last chunk interval. Timing excludes model load.

| Workload | MTP only (t/s) | Prompt copy (t/s) | Change |
|---|---:|---:|---:|
| HTML, Swift and CSV coding combined | 117.31 | 116.14 | −1.0% |
| Counting | 153.88 | 157.55 | +2.4% |
| Copy Python with request ID | 149.28 | 200.31 | +34.2% |
| Copy Python, dedicated fixture | 154.48 | 203.53 | +31.8% |
| Change one expression and reproduce the source | 153.10 | 188.26 | +23.0% |

All 28 response pairs were byte-identical across settings. The dedicated
copy and edit outputs also matched the expected source prefixes. Their mean
request times fell from 3.027 to 2.401 seconds and 3.078 to 2.572 seconds.
The worker accepted 327/327 copy proposals on each pure copy and 313/321 on
each edit. No copy attempts occurred in the ordinary coding or counting cases.
These are short, truncated samples. The two settings ran sequentially, enabled
first, so small differences can reflect system load. No VS Code task timing
or new oMLX measurement is implied.

See [the reproduction steps](README.md#prompt-copy-speculation).

## VS Code subscription follow-up, 27 December 2026

These trials used open-ended verification for the pricing task, new empty folders,
27 tools, manual permissions, strict depth four, 131,072 context. Times below
include approval delays. Cancelled trials measure file creation and throughput
only. They cannot establish a successful end-to-end improvement.

| Model and trial | Initial reuse | All files | Wall time to outcome | Requests | Output | Worker t/s |
|---|---:|---:|---|---:|---:|---:|
| Jundot Q4, prior compact baseline | 11,598 | 4m18s | 5m39s complete | 8 | 18,017 | 63.9 |
| mlx-community Q8, 100 GB | 0 | 8m48s | 15m28s tool error | 14 | 15,017 | 27.4 |
| Jundot Q4, shorter guidance | 11,598 | 1m58s | Cancelled after 5m | 26 | 13,875 | 86.9 |
| Jundot Q4, two-path DOM helper | 11,598 | 2m31s | Cancelled after 6m | 25 | 19,523 | 76.4 |
| Jundot Q4, single import | 11,598 | 3m03s | Cancelled after 7m | 20 | 20,480 | 68.4 |

The three new Q4 trials used the 95 GB plan and 500 ms Metal residency refresh.
Timing differences include output length, client tool behavior and cache state.
No new kernel speedup has been isolated. Trial one retained an inline SVG style
and looped on simulated focus. Trial two confused the jsdom and helper paths.
In trial three, 3m03s to file creation was 29% less than the prior baseline,
but the agent kept dispatching keyboard events on the document. Independent
jsdom checks passed for links, billing, totals, storage, dialogs, Escape and
confirmation. Dispatching on the focused control passed for both arrow keys.
The helper gained a focused keydown method after this trial. Browser layout
and the agent's use of that new method remain unverified.

Q8 used 328 resident experts per layer. Two invalid edits led to a terminal
tool failure. The original retry changed the shared system prefix, causing
19,210 fresh tokens and 126.94 seconds of prefill. No Q4 trial above triggered
that Badger retry. Client-side tool failures are a separate cost.

### Q4 controlled retry replay

The [retry-only test](check_prefix.py) used a synthetic long tool result, a
single view tool, compact mode with the single-import helper, depth four,
default standalone draft head and no disk cache. In the first experiment
the suffix retry took 0.446s but its cold replay tried another view call
instead of answering 42. That trial failed output equivalence. After adding
guidance to use existing results, the repeated comparison measured:

| Feedback location | Reused | Fresh | Time to first token | Answer |
|---|---:|---:|---:|---|
| System header | 0 | 18,896 | 22.095s | 42 |
| Separate final turn | 18,760 | 140 | 0.508s | 42 |
| Final turn, cold reference | 0 | 18,900 | 23.286s | 42 |

The final warm and cold token IDs matched on this fixture. This measures
one retry case, not general generation speed or VS Code task latency.

## VS Code subscription prompt test, 26 December 2026

Jundot/Qwen3.8-Flash-Next-oQ4e-mtp on the 128 GB M5 Max, AC power, one local engine, Swift Metal strict target verification, grouped experts, draft shortlist, mapped n-grams (0 of 128 shards preloaded), 95 GB target. Each trial used a new chat in an empty `pricing-page` folder, VS Code Agent, 27 tools and the subscription task with open-ended verification. The 131,072-token window reserves 16,384 for output and 8,192 for formatting, leaving VS Code 106,496 input tokens.

| Trial | Initial prefix reused | Files present | Final response | Requests | Output tokens | Peak input | Worker t/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Adaptive MTP up to 6 | 0 | 5m 04s | 8m 52s | 28 | 29,780 | 56,797 | 73.9 |
| Fixed 4, first compact experiment | 11,598 | 2m 44s | Cancelled at 10m 17s | 52 | 34,618 | 66,550 | 77.2 |
| Fixed 4, single-pass guidance | 11,598 | 4m 37s | Cancelled at 5m 38s | 6 | 17,357 | 40,959 | 65.9 |
| Fixed 4, shorter HTML guidance | 11,598 | 3m 32s | Cancelled after 5m wall time | 10 | 13,911 | 38,079 | 67.4 |

Time starts at Send. File time uses the last creation timestamp among the three required files. The editor reports final elapsed time. Worker speed pools emitted tokens after the first token of each chunk over draft, verification and other round time. It excludes prefill, tool execution and editor latency. Counts come from the server log, including the last request of a cancelled trial. These are individual runs with different generated implementations and cache states. They do not isolate the effect of context length or MTP depth.

The earlier 64K run finished in 17m 52s with 70 requests. Adaptive 128K kept most of the prefix across tool calls, spent 48.15s in prefill and 334.26s in target verification, and reported 36 passing browser checks. The first compact experiment generated fewer tokens for the initial files but ran separate simulated DOM and browser suites, then repeatedly adjusted a billing control and processed screenshots. Its initial 64 passing checks did not establish end-to-end completion. The revised compact preference asks for one focused verification strategy and text-based layout measurements on this text-only endpoint.

The next run paused for a tool approval. Its displayed annual savings equaled the full undiscounted price, so the run failed correctness too. A subsequent template experiment failed before generation because Flash Next rejects a second system message. Keep all preferences inside the leading system message and validate with the checkpoint tokenizer. The shorter HTML trial fixed its initial JS syntax error, but paused for syntax and package probes. Two checks received one-time approval. A redundant package installation was skipped. The editor reported 4m 18s when cancelled, excluding approval waits. Use wall time for the five-minute goal and reject all cancelled runs.

## Strict verification follow-up on 24 December

The four changes cover paired Q8 shared-expert input loads, sparse KV block traversal, adaptive MTP and asynchronous submission during CPU embedding work. The worker used all ten experts, strict verification, the draft shortlist, a maximum depth of four and no prefix reuse. Each worker ran an arithmetic warmup, one rotation of the three standard 384-token prompts, an 11,299-token prompt with a 192-token output, then the same rotation again.

| Build | Six short streams, pooled t/s | Short median | Long prompt decode t/s |
|---|---:|---:|---:|
| Before | 122.02 | 122.94 | 80.66 |
| First GPU scheduling trial | 121.24 | 121.18 | 84.84 |
| Revised schedule, fixed depth | 122.64 | 123.91 | 91.88 |
| Revised schedule, adaptive | 120.46 | 125.70 | 94.78 |

The long prompt repeated “Widget has a green background and a clear purpose.” 1,024 times between an instruction to read application records and a standalone HTML todo request. Rates count emitted tokens after the first. Long-context draft time includes preparing the draft head on the initial prefix. Each long row represents a single sample. These are whole-build comparisons influenced by file-cache warmth and timing variance. They cannot isolate a speedup for any single change.

All 2,496 token IDs matched the baseline in each trial. For the adaptive long request the worker ran 22 rounds at depth two, seven at depth three and 33 at depth four. Keep fixed depth by default given the short-task pooled result. The updated expert outputs matched the previous kernel on 1,523,480 FP16 values and sparse KV partials matched bitwise in 30 comparisons including clipped and masked blocks. See [verification controls](README.md#verification-controls).


### Ten-expert VS Code validation

In a new empty workspace, a fresh worker with adaptive depth and prefix reuse enabled completed the three-file Agent prompt in **37 seconds**. The editor sent 27 tools and 22,456 input tokens. Initial prefill took 20.36 seconds. On the second request, the worker reused 22,652 IDs and processed 101 fresh IDs in 0.285 seconds. Across four requests, 1,602 post-first tokens including tool syntax took 364 rounds at 108.54 worker tokens/s. The target verifier used 82.2% of round time. The controller used depths three and four. The JavaScript passed a syntax check and a simulated DOM test for adding, reloading, toggling and deleting. This single cold run has no paired stock measurement.

## Earlier Flash Next throughput on 24 December 2026

The installed worker reached **150.53 visible tokens/s pooled** over 27 short coding streams in experimental fast mode. Median throughput was **149.63 tokens/s**. Twelve streams reached 150, including all nine after the final restart. The rate varied with the run and the prompt. The final build's strict mode pooled 107.61 tokens/s across nine streams. The two final VS Code Agent tasks pooled 126.58 worker tokens/s.

Use [the run guide](README.md#experimental-fast-verification) to select a mode. Fast mode is opt-in. Use the default when preserving the original model's choices matters.

Tests on the same M5 Max used Jundot Qwen3.8-Flash-Next-oQ4e-mtp, a 100 GB profile, MTP depth four, grouped expert execution, the draft shortlist and one loaded engine at a time. The checkpoint files stayed unchanged. The strict path still verifies the draft against all ten routed experts. The opt-in mode uses five during target verification and can keep an ordinary proposal up to 1.5 logits behind the winner. Both changes can affect output quality. The two modes generated different text on all three primary prompts.

### Local streaming results

Each set ran the same arithmetic warmup followed by three rotations through HTML todo, Swift LRU and Python CSV. Every stream produced 384 visible tokens. No prompt IDs were reused across these nine requests. The pooled rate divides 3,447 visible tokens by the summed times between each stream's first and last visible chunks. Prompt processing, app execution and external tools are outside this metric.

| Worker | Median t/s | Pooled t/s | ≥150 |
|---|---:|---:|---:|
| Strict, packed | 124.98 | 120.21 | 0/9 |
| Fast, packed | 161.88 | 162.34 | 9/9 |
| Fast, retry fix | 154.17 | 146.04 | 6/9 |
| Strict, parallel reader | 108.55 | 107.61 | 0/9 |
| Fast, parallel reader | 145.70 | 146.43 | 0/9 |
| Fast, after Agent | 149.63 | 150.43 | 3/9 |
| Fast, restart | 155.09 | 154.97 | 9/9 |

The first fast build accepted 147 proposals that differed from the five-expert winner over 3,447 emitted tokens after the first. That count excludes differences introduced by expert selection. The second fast run included all three slow streams following a fresh load. The two early fast runs together measured 157.05 median and 153.76 pooled, with 15 of 18 at or above 150. On that second load, four additional 384-token tasks measured 126.79 pooled and extending the three primary tasks to 1,024 tokens measured 122.19 pooled. Model outputs can be truncated at either cap.

The final three fast sets used 10,341 post-first tokens. The first two sets ran on the same worker before and after VS Code. The last set used a fresh process. Final fast-mode outputs matched one another on all three repeated prompts. Each set accepted 147 proposals that differed from the reduced target’s own choice. This check does not establish equivalent quality. In a separate short test, generated code for balancing parentheses also counted brackets and braces contrary to the request.

The final parallel reader returned the same text on the four extra tasks and three extended tasks as fast mode before the reader change. The extra tasks were Swift HTTP status, TypeScript event emitter, Python breadth-first traversal and a single-file todo app. They measured 151.56, 140.23, 140.77 and 145.37 respectively, pooling at 144.34 tokens/s. The 1,024-token runs of HTML, Swift and CSV measured 148.25, 143.29 and 145.11 respectively, pooling at 145.52. Timing varied appreciably between launches, including draft time. These comparisons cannot isolate the effect of a single kernel or establish performance across arbitrary prompts.

### Profiling and changes

* Verification consumed 88.3% of the first strict run. Reading QKV and gate slices directly from the packed projection reduces intermediate copies without changing the checkpoint. Both strict runs matched the original reference text on every stream.
* With previously unseen code prompts, the mapped embedding reads averaged 6.36 ms across 399 serial gathers and 2.07 ms across 382 token-parallel gathers. These used different prompts interleaved within a worker. File cache state was uncontrolled. The final reader also divides each token into disjoint groups of four hash heads. Packed bytes matched the original at 22 lengths from one to 2,048, four repeats each.
* The grouped router agreed with the CPU on 630 rows for each of five and ten routes. Grouped and ungrouped gate/up results agreed bit for bit within each configuration. This verifies the kernel implementation. Five experts cannot reproduce the ten-expert model in general.

### VS Code Agent

The first fast build ran the same three-file prompt shown below in three new workspaces. The first three runs predate the retry-cache fix and the parallel reader for short blocks. The first requests had 22,450 to 22,457 input tokens and 27 tools. The earlier reference runs had about 20,050 input tokens for Badger. These differences limit comparisons with the prior runs.

| Run | Elapsed | Model calls | Total target prefill | Worker decode |
|---|---:|---:|---:|---:|
| Empty prefix | 33 s | 4 | 19.36 s | 132.26 t/s |
| Warm with one retry | 30 s | 5 | 11.86 s | 128.02 t/s |
| Warm | 29 s | 4 | 11.73 s | 108.27 t/s |

The worker produced 5,822 post-first tokens at 122.03 tokens/s pooled. This includes tool syntax and the rejected attempt. VS Code reported zero usage, so these are internal decode measurements. One invalid create call was rejected and automatically retried. All three apps passed syntax and simulated DOM checks for adding, persisting, completing and deleting a task. The editor trials do not establish 150 tokens/s in Agent mode or a wall-clock win over the previous oMLX tests.

A retry can create a longer shared prefix that used to displace the shorter system header. The fix keeps one additional bounded checkpoint. In a regression replay, the old worker restored 1,862 of 3,283 matching tokens on the next workspace. The new worker restored all 3,283. Target prefill fell from 1.354 to 0.556 seconds for that request. This is an isolated replay result.

With the final reader and the cache fix installed, the same VS Code Agent prompt took **32 seconds with an empty prefix and 21 seconds warm**. The two workspaces used 22,456 and 22,454 initial input IDs. Each ran four model calls without a tool retry. Target prefill totaled 20.12 and 9.05 seconds respectively. All three files passed the same syntax and functional checks in both workspaces. These two runs pooled 3,027 worker tokens over 689 rounds at **126.58 tokens/s**. Average verification was 28.56 ms and drafting 5.73 ms. Sustaining 150 with that acceptance rate needs 29.29 ms per complete round, compared with the observed 34.71 ms.

See [launch and measurement instructions](README.md#experimental-fast-verification). For reproducibility, the timing rows below include all three rotations in order. They use the same prompt order as the CLI.

| Worker | Rotation | HTML | Swift | CSV |
|---|---:|---:|---:|---:|
| Strict, packed | 1 | 112.08 | 124.98 | 106.93 |
| Strict, packed | 2 | 126.52 | 131.35 | 114.25 |
| Strict, packed | 3 | 125.38 | 131.11 | 114.68 |
| Fast, packed | 1 | 159.08 | 161.88 | 161.60 |
| Fast, packed | 2 | 171.24 | 167.57 | 167.53 |
| Fast, packed | 3 | 168.75 | 151.13 | 154.62 |
| Fast, retry fix | 1 | 139.15 | 121.81 | 126.19 |
| Fast, retry fix | 2 | 162.49 | 156.63 | 155.60 |
| Fast, retry fix | 3 | 157.46 | 154.17 | 153.78 |
| Strict, parallel reader | 1 | 108.55 | 112.83 | 97.67 |
| Strict, parallel reader | 2 | 109.86 | 116.00 | 101.29 |
| Strict, parallel reader | 3 | 108.21 | 114.81 | 102.28 |
| Fast, parallel reader | 1 | 149.53 | 146.28 | 144.62 |
| Fast, parallel reader | 2 | 148.16 | 145.70 | 145.25 |
| Fast, parallel reader | 3 | 147.30 | 145.48 | 145.67 |
| Fast, after Agent | 1 | 156.33 | 148.65 | 149.63 |
| Fast, after Agent | 2 | 151.58 | 149.03 | 149.78 |
| Fast, after Agent | 3 | 151.09 | 148.73 | 149.39 |
| Fast, restart | 1 | 156.12 | 151.59 | 156.51 |
| Fast, restart | 2 | 159.09 | 153.82 | 155.09 |
| Fast, restart | 3 | 156.28 | 152.78 | 153.67 |

## Earlier strict verification measurements

The earlier primary benchmark reached a median of **126.76 visible tokens/s** across 18 requests with grouped routing and the optional shortlist. The Swift HTTP status prompt reached **150.70 visible tokens/s** on a single 384-token follow-up. The primary workload still falls short of 150.

## VS Code Agent benchmark with prefix reuse

On 23 December 2026 the installed Badger worker completed the three warm todo runs in **25, 23 and 22 seconds**. Stock oMLX took **24, 43 and 24 seconds**. Badger's warm median was 23 seconds versus 24 seconds for oMLX, a 4.2% reduction. One second is a small margin on a whole-second display. Badger produced fewer tokens and the oMLX middle run included extra work. These results support a small improvement on this particular task. They cannot establish that Swift decodes faster in general.

All runs used VS Code Agent in separate empty folders, with a new chat and only one loaded model at a time. The checkpoint was Jundot Qwen3.8-Flash-Next-oQ4e-mtp on the same M5 Max. Stock used the existing oMLX provider with MTP active. Badger used the 100 GB profile, MTP depth four, grouped experts, the optional shortlist and four-layer verification scheduling. The two providers have different templates, tool formatting, sampling behavior and context limits. The initial requests used 19,846 input tokens for stock and about 20,050 for Badger. All fit the configured windows.

### Task

> Create a todo app with HTML, CSS, and vanilla JS in this empty workspace. Use the create tool to write exactly index.html, styles.css and app.js here. Include adding, completing and deleting tasks and localStorage persistence. Keep it concise. No other files, shell commands, browser tools or network. Finish with a one-sentence summary.

This controls scope more tightly than the earlier open-ended todo request. The previous 137 and 107 second runs are historical context only. All ten apps below had exactly the three requested files. They passed Node syntax checks and a small simulated DOM and localStorage test for adding, reloading, completing, reloading again and deleting. Visual design and browser compatibility were outside these checks.

### All trials in order

| Worker | First request cache | VS Code seconds | Model calls | Input IDs | Reused IDs | Fresh IDs | Output IDs |
|---|---|---:|---:|---:|---:|---:|---:|
| oMLX 1 | Warm | 24 | 2 | 41,675 | 32,487 | 9,188 | 2,180 |
| oMLX 2 | Warm | 43 | 4 | 86,740 | 76,814 | 9,926 | 3,924 |
| oMLX 3 | Warm | 24 | 2 | 41,782 | 33,606 | 8,176 | 2,315 |
| Badger initial 1 | Empty | 72 | 5 | 105,002 | 84,260 | 20,742 | 1,702 |
| Badger initial 2 | Warm | 24 | 4 | 83,282 | 74,781 | 8,501 | 1,685 |
| Badger initial 3 | Warm | 23 | 4 | 83,202 | 74,720 | 8,482 | 1,626 |
| Badger final 1 | Empty | 32 | 4 | 83,215 | 62,687 | 20,528 | 1,661 |
| Badger final 2 | Warm | 25 | 4 | 83,780 | 75,291 | 8,489 | 2,013 |
| Badger final 3 | Warm | 23 | 4 | 83,808 | 76,922 | 6,886 | 1,989 |
| Badger final 4 | Warm | 22 | 5 | 105,338 | 98,109 | 7,229 | 1,840 |

The timer covers submission through the final summary with the model already loaded. Cache warmth refers to prompt state at the beginning of the task. OS file caches were left intact. Stock restored 12,646, 12,646 and 13,765 IDs respectively on its first requests. The first three trials of the final Badger build had a 25 second median including its empty-cache start. We added a fourth trial to collect three warm runs as for stock. There was no cold stock control. Stock batched the three create calls. Badger returned one at a time. The stock counts came from VS Code and the oMLX log. The Badger provider showed zero usage in VS Code, so the table uses the worker's prefix log and the server's generated counts, excluding discarded guesses.

### What changed

The initial worker already reused exact prefixes but still gathered mapped rows serially and used 512-token prefill chunks. The final worker reads independent rows in parallel, uses up to 2,048 tokens per target chunk and saves both a short tail and a learned common boundary. In the last two fresh workspaces it restored all 13,616 shared initial IDs. Initial target prefill across the four final runs took 15.272, 5.805, 4.824 and 4.653 seconds. The difference between the two empty-cache runs also includes file-cache effects and different model outputs.

Across all 13 follow-up calls of the final worker, **273,783 of 275,923 input tokens were reused (99.22%)**. Across all 17 calls, the worker profiler reported 112.22 tokens/s after the first token. Target verification used 32.91 ms per round, 85.4% of the total. The worker emitted some extra IDs before cancellation arrived, so this rate differs from client-visible throughput. Reaching 150 tokens/s at this acceptance rate would require about 28.83 ms per whole round, down from 38.54 ms.

The [offline test](check_prefix.py) passed repeated prompts, cancellation followed by reuse of committed generation, changed successors, edited suffixes, unrelated prompts and learned header boundaries. On a synthetic 19,526-token prompt the edited request processed 56 fresh tokens and returned the same two output IDs in 0.218 seconds versus 11.960 seconds from an empty cache. The unchanged repeat took 0.046 seconds. A separate synthetic comparison of the packing loop matched serial and parallel bytes over 14 lengths from 1 to 2,048, four repeats each. The 37 repository tests passed.

### Reproduce the serving configuration

Stop any active model worker before starting another. In a new Agent chat choose **flash-next (Badger)** and use the task above. Repeat in fresh folders and retain the first run separately if it begins with zero reused IDs.

```sh
BADGER_EXPERTS=grouped BADGER_DRAFT_HEAD=shortlist BADGER_PROFILE=1 \
  ./badger serve flash-next --mtp-depth 4 --vscode
```

## Grouped Q4 expert routing

The default Flash Next worker now groups the gate and up projection tiles by expert. Selection still returns the same ten experts in descending score order. The kernel writes results into the original positions, so the down projection and weighted sum keep the original arithmetic. Set `BADGER_EXPERTS=original` to restore the previous execution order. The original Q8 draft head remains the default.

### What changed on the GPU

The earlier router compared every score against 512 scores for each position. The new router uses one SIMD group per position. It selects ten winners, resolves ties by expert ID and builds a separate ordering for the gate and up tiles. Both the original route order and the new execution order fit in one small Metal dispatch for two through eight positions. Larger batches use the prior path.

In isolated Metal tests, changing the amount of work per SIMD group and vectorizing Q4 loads reduced the best median from 141.27 to 140.28 microseconds. Assigning adjacent tiles to the same expert helped more. On a fixed routing pattern, the original took 140.16 microseconds and the best preordered version took 127.70. Those measurements used nine independent synthetic weight banks per command buffer, 29 randomized trials per variant, and GPU start and end timestamps. The isolated ordering test excluded the cost of finding the order. The production kernel calculates it dynamically and uses 16 row pairs per tile. Its complete cost is included in the worker and HTTP measurements.

### Paired worker comparison

We ran three comparisons on the local Jundot Qwen3.8 Flash Next oQ4e MTP checkpoint with depth four. In each comparison both original and grouped routing ran twice on the same loaded worker with a short warmup before each block. We rotated HTML todo, Swift LRU and Python CSV, capped at 384 tokens. The order was original, grouped, grouped, original, with other experimental settings tested in the middle of the second and third comparisons.

| Metric | Original | Grouped |
|---|---:|---:|
| Verification per round, weighted | 28.38 ms | 27.69 ms |
| Worker throughput, pooled | 116.32 tokens/s | 118.51 tokens/s |
| Median individual worker request | 115.51 tokens/s | 120.60 tokens/s |

The grouped path won 14 of 18 paired requests. The median change within pairs was +2.33%. Every generation matched the stored Badger sequence of 384 IDs. The paired estimate is the most useful comparison because the GPU speed varied over time. Matching these sequences does not establish parity on every input.

### Other experiments

- Verification at depths five through seven used wider fused projections. All nine longer-depth coding outputs diverged from the depth-four references, and pooled throughput declined. We retained depth four.
- Sorting the down projection too required a separate combine dispatch. It did not show a consistent gain. The production kernel still reduces experts in score order.
- Replacing the attention output projection changed greedy decisions, including at token index 15 on HTML and 326 on Swift. We kept the original attention operation. Wider Q8 reads also failed to improve the matched workload reliably.
- Fusing the rank-320 mixer projection, activation and four injection coefficients matched the output but offered no repeatable speedup over grouped routing alone.

### Correctness checks

All 54 isolated gate and up cases produced byte-identical outputs within their respective sweeps. The Metal router matched the CPU reference on 630 rows across 126 blocks, including ties, signed zero, infinities and NaNs. The original and grouped projection kernels also matched all 985,740 FP16 values across 28 blocks with shared, disjoint, partially overlapping and randomly chosen routes. These last two checks are reproducible with `verify_routes.py`.

### Streaming API results

Each primary run used one warmup followed by nine requests. We rotated the HTML todo, Swift LRU and Python CSV prompts three times with a 384-token cap, greedy decoding, MTP depth four and a four-layer submission stride. Median client throughput uses retokenized visible text after the first visible chunk. Worker timing starts after the first generated token ID. The two metrics can differ slightly. The worker served one request at a time, with no other model loaded. The timings exclude the VS Code UI, tools and editor context.

| Settings | HTML | Swift | CSV | Overall tokens/s | Draft ms | Verify ms |
|---|---:|---:|---:|---:|---:|---:|
| Grouped + shortlist, first launch | 125.90 | 135.34 | 115.62 | 125.90 | 3.61 | 26.64 |
| Original, first run | 90.59 | 95.59 | 84.61 | 90.87 | 4.75 | 37.03 |
| Original, after idle | 121.88 | 129.90 | 113.55 | 121.88 | 3.92 | 27.40 |
| Grouped + original draft | 123.09 | 131.94 | 114.26 | 123.09 | 3.98 | 26.83 |
| Grouped + shortlist, second launch | 127.63 | 133.42 | 114.57 | 127.63 | 3.45 | 26.91 |
| Grouped + shortlist, 18 requests | 126.76 | 134.21 | 115.13 | 126.76 | 3.53 | 26.78 |

All 45 primary responses matched the earlier Badger text, including both launches with the draft shortlist. This is a speed and regression check on capped output. Longer outputs and other inputs can differ, and the 384-token cap often truncates code.

The original process went from 90.87 to 121.88 tokens/s after about 35 seconds idle, with unchanged settings and 909 rounds in both runs. The machine was on AC power. A short sample during the slow run showed the GPU spending much of its active time at P5 through P8. macOS reported no thermal warning. These observations do not identify a cause. A comparison to the slow launch would greatly overstate the gain. No power or cooling settings were changed.

### Where 150 tokens/s was observed

We used three additional coding tasks after selecting the optimization. These were a Swift HTTP status enum, TypeScript issue interfaces and Python slug tests. The same prompts were used in both launches with the draft shortlist. The Swift HTTP prompt produced a 150.09 visible tokens/s response in the first launch. Counting generated IDs over the entire worker decode interval gave 149.51 tokens/s for that request.

We also alternated 384- and 1,024-token versions of the same Swift HTTP prompt. A 384-token repeat reached 150.70 visible tokens/s and 150.16 worker tokens/s. The timing difference matters near 150 because visible throughput excludes all tokens in the first streamed chunk. The worker excludes only the first generated ID.

The two runs of the three additional tasks had medians of 130.75 and 137.06 visible tokens/s. Across the 16 alternating Swift requests, the short version had a median of 140.25 and the long version 132.08. Across all 79 streaming measurements in this study, 2 reached 150 visible tokens/s and 1 reached 150 worker tokens/s. The original coding benchmark did not sustain 150 tokens/s.

### Remaining gap

Over the 18 primary requests with both optimizations we generated an average of 3.79 tokens per round after the first token. The Swift HTTP enum at 384 tokens yielded 4.56. With fewer accepted guesses the same model verification cost is spread over fewer tokens.

The primary workload at 150 tokens/s allows 25.28 ms per round. Drafting took 3.53 ms, target verification 26.78 ms and other work 0.23 ms. At fixed acceptance, verification needs to fall to 21.52 ms, a further 19.6% reduction. At fixed timing, acceptance would need to increase the output to 4.58 tokens per round. Faster draft token selection alone cannot close this gap.

## Earlier Metal profile and draft shortlist

On the M5 Max with 128 GiB, we used the full Jundot oQ4e checkpoint, four draft tokens, and a four-layer verification stride. Each launch used an arithmetic warmup and nine localhost streaming requests. We rotated the HTML todo, Swift LRU and Python CSV prompts three times with a 384-token cap. No other model worker was loaded during each run. The editor and tool definitions were outside this timing.

The first four numeric columns show median visible tokens/s. The last two are wall-clock milliseconds per verification round, weighted by round count. Visible throughput excludes the first visible chunk and is retokenized by the HTTP client. The worker separately measures time after emitting the first token ID.

| Run | HTML | Swift | CSV | Overall | Draft ms | Verify ms |
|---|---:|---:|---:|---:|---:|---:|
| Fresh baseline | 121.51 | 129.03 | 110.51 | 121.51 | 3.97 | 27.77 |
| Shortlist 1 | 120.56 | 129.07 | 112.15 | 120.56 | 3.49 | 27.87 |
| Original on new build | 118.70 | 124.06 | 105.92 | 118.70 | 4.08 | 28.51 |
| Shortlist 2 | 93.29 | 98.90 | 87.18 | 93.29 | 4.07 | 36.43 |
| Shortlist pooled | 106.76 | 114.18 | 100.27 | 106.32 | 3.78 | 32.15 |
| Original on final restart | 118.11 | 121.99 | 104.57 | 118.11 | 4.08 | 28.70 |
| Original on new build pooled | 118.41 | 123.02 | 105.48 | 118.41 | 4.08 | 28.60 |

All 45 responses matched the previous Badger text for these prompts. This limited check does not establish quality on other inputs. The earlier oMLX median of 117.14 tokens/s used the same prompts and checkpoint. It was recorded separately. Variation between launches makes a small throughput difference inconclusive. No run reached a median of 150 tokens/s.

We kept the original draft head and the original expert kernels. The two original-mode runs on the installed build gave a combined median of 118.41 tokens/s over 18 requests. The first visible text on the final restart arrived after a median of 118 ms. The complete 384-token requests took a median of 3.36 seconds. VS Code uses this local endpoint, with additional prompt and client overhead.

### What limits throughput

Each nine-request run required 909 verification rounds to emit 3,447 tokens after the initial tokens. At this acceptance rate, 150 tokens/s allows 25.28 ms per round for everything. In the final run, verification took 28.70 ms of 33.02 ms per round (86.9%). Drafting took 4.08 ms and other work took 0.24 ms. With those costs unchanged, verification needs to fall to 20.96 ms, a 27% reduction. Even eliminating draft time entirely would leave verification alone over budget.

A separate profiling build recorded Metal command buffer GPU start and end timestamps, forcing frequent commits. On a 96-token HTML sample, isolated dispatches for five-position blocks showed medians of 164.9 microseconds for the expert gate/up kernel and 84.5 microseconds for expert down/combine. Scaling those two medians across 48 layers suggests about 12 ms per block. The main Q8 projections and gated residual mixers were also substantial. The trace changes execution timing. These estimates are useful for ranking work and should not be added to the uninstrumented measurements. The tracing changes were removed from the installed binary.

### Sustained run and hardware variation

The second shortlist process stayed loaded. After the short answer checks and an idle interval, we ran another 18 requests with the same prompts and checkpoint. The median recovered to 119.97 tokens/s without restarting the process. All 18 texts matched. The 93.29 tokens/s run remains in the separate launch comparison above.

We sampled the Mac's GPU performance-state residency once per second during the 18-request run. The mean active state index and per-round verification duration had a Pearson correlation of −0.92 in this sample. For example, HTML verification took 26.96 ms at an average index of 13.0 and 29.11 ms at 10.26. The state indices rank performance levels. They do not measure clock frequency. The time alignment is approximate because the HTTP log uses whole seconds. This is observational evidence. It cannot identify what drove those changes or prove the cause of the earlier 93.29 tokens/s run. No system power or cooling settings were changed.

### Repeated experts in a verification block

A diagnostic build recorded the routing decisions for 302 full five-position blocks across the three prompts. Each position selects ten experts. Across the 14,496 layer observations, the 50 selections used an average of 31.34 different experts. The repeated fraction was 36.2% for HTML, 39.5% for Swift and 36.5% for Python. On average, only 0.94 experts were common to all five positions. The diagnostic forced evaluation of the indices and was excluded from the timings.

Counting the gate, up and down matrices, the repeated selections represent about 2.48 GB of logical Q4 weights per block. This estimate uses 48 layers, 640 × 2,560 values per matrix and 0.5625 bytes per value including scales and offsets. The GPU can cache some of those weights. Actual memory traffic and time savings require separate measurements.

We tested two Metal kernels that pair positions using the same expert in the gate and up projections. One looked up the matching position for each pair of output rows. The second computed those matches once per layer in a separate dispatch. Both kept the shared expert and down projection unchanged. Each test ran six 384-token generations after an arithmetic warmup. Every output token ID matched the original. The table uses median worker throughput and round-weighted timings. Each variant ran in its own process in the order shown.

| Expert implementation | Worker tokens/s | Draft ms | Verify ms |
|---|---:|---:|---:|
| Lookup per row pair | 110.24 | 4.58 | 29.21 |
| Original | 119.76 | 4.00 | 27.99 |
| Precomputed pairs | 115.20 | 4.41 | 27.58 |

Precomputing the matches brought verification time down to 27.58 ms, 0.41 ms below the original in these separate launches. The first long prompt also spent more time drafting. Across all six requests, pooled worker rates were essentially tied at 117.68 and 117.64 tokens/s respectively. This is too small a difference to justify a change. Neither pairing kernel is enabled.

### Experiments and decisions

1. Changing expert access order to group weight rows across positions gave slower verification on all three prompts. We retained the original layout.
2. Confidence-based truncation and deeper proposals changed the greedy output and did not improve speed consistently. We kept fixed depth four.
3. Splitting the small Q8 output matrices across positions did not yield a reliable gain. The original kernel remains in use.
4. Q4 drafting alone reduced the median draft step from 4.05 to 3.46 ms but consumed six extra verification rounds over nine pairs. The median paired speedup was 0.33%.
5. Selecting Q4 candidates within contiguous ID groups and rescoring with Q8 won six of nine pairs at a median paired gain of 1.11%. The final version interleaves IDs so adjacent candidates can both reach rescoring. It restored the original verification round counts on all three tasks. Use the optional shortlist for testing. Original mode remains the default.

The release passed 32 repository tests. The five short answer checks included recall after 2,528 input tokens and a repeated arithmetic prompt. A generated Python example passed a syntax check. Generated code was not executed.

## Verification scheduling follow-up

Badger now submits work to Metal after each group of four target layers while Swift builds the next group. The draft depth stayed at four. No quantization, vocabulary or acceptance settings changed.

### Matched worker test

A test worker alternated early and deferred submission on the same loaded weights. It reversed the order on successive pairs. Each of the three prompts ran three times per schedule with a 384-token limit. The four-layer setting won 9 of 9 pairs, with a median paired throughput improvement of 4.54% (range 3.22% to 5.33%). The two schedules produced the same 3,456 token IDs in matching positions. This is a regression check on these prompts only.

| Schedule | Median worker tokens/s | Median per-request verification time per round |
|---|---:|---:|
| Deferred | 97.94 | 34.52 ms |
| Every four layers | 103.01 | 32.64 ms |

### Streaming API runs

The installed release was tested in three separate launches, with nine measured requests each. All 27 responses matched the prior Badger text. The table shows median visible tokens per second. The first launch was slower than the control. Loads and clock rates were not held constant across launches. The control itself was below the earlier Badger median of 110.51 tokens/s. The matched worker test gives the clearest estimate of the scheduling effect. The throughput targets of 117.14 and 150 tokens/s remain unproven across the workload.

| Launch | HTML | Swift | CSV | Overall |
|---|---:|---:|---:|---:|
| Four layers, first launch | 89.75 | 97.25 | 85.76 | 89.75 |
| Original schedule | 96.99 | 102.23 | 90.23 | 96.99 |
| Four layers, second launch | 98.69 | 105.20 | 91.84 | 98.69 |

The 28 repository tests and five answer checks passed. A separate generated Python example parsed successfully. The measurements used the local endpoint, without VS Code UI overhead. See the [run guide](README.md) for the stride control.

## Previous baseline

M5 Max with 128 GiB unified memory, 23 December 2026. One active model worker at a time. The comparison uses the same local Jundot Qwen3.8-Flash-Next-oQ4e-mtp files and the earlier oMLX 0.8.7 fixed-depth-four measurements from this machine. Both used memory-mapped PLE, greedy decoding and disabled thinking.

| Prompt | Badger tokens/s | oMLX tokens/s | Badger elapsed | oMLX elapsed |
|---|---:|---:|---:|---:|
| HTML todo | 110.51 | 117.14 | 3.583 s | 3.390 s |
| Swift LRU | 119.27 | 125.79 | 3.338 s | 3.177 s |
| Python CSV | 103.84 | 108.27 | 3.814 s | 3.668 s |
| All nine requests | 110.51 | 117.14 | 3.583 s | 3.390 s |

The median visible throughput was 5.7% below oMLX. Median time to first visible content was 116 ms for Badger and 128 ms for oMLX. The goal of 150 tokens/s remains open.

## Method

After one arithmetic warmup, the client rotated the same three prompts three times. Every request streamed over loopback with a 384-token output limit. Elapsed time includes prefill and the final SSE marker. Throughput excludes the first visible chunk and uses retokenized visible text. All trials count, including the first use of new kernel shapes. The editor UI and its chat history were outside the timing. Each model generated different text, so these capped requests measure speed and cannot establish equivalent code quality.

## Cost per round

Badger logged 909 verification rounds. Of 3633 draft tokens proposed, 2544 were accepted (70.0%). The denominator includes guesses following the first rejected token in a block. Drafting took 4.06 ms per round and target verification took 30.27 ms, or 88.2% of their combined time. The timers include synchronization. They do not measure GPU execution in isolation. At the observed average output per round, reaching 150 tokens/s requires approximately 25.3 ms total per round, including cache updates and output.

## Implementation trials

The first HTTP build reached 107.84 tokens/s. Batched Q8 reads raised this to 110.51. Separate worker-only trials measured the ten-route fused expert path, conversion to FP16, the rank-320 mixer, command-buffer limits and the Q8 projection variants. The worker figures exclude the HTTP service and cannot substitute for the comparison above.

The final paired-row experiment also shortened the draft vocabulary from 65,536 to 32,768 ordinary IDs. Over 9 worker trials it reached 106.15 tokens/s median. The accepted fraction fell on each task. Because two variables changed together, this trial only rules out that combination for the tested workload. The installed version keeps the 65,536 ordinary draft IDs plus special tokens and the single-row Q8 kernel.

## Validation

The Badger suite passed all 28 tests. The expert-bank loader matched the reference on the first and cached reads. The installed service passed five short-answer checks including passphrase recall after 2,528 input tokens and another arithmetic request after the long prompt. A separate Python function response parsed with Python's AST parser. Generated code was not executed. Exact parity with oMLX and full-context behavior remain unverified.

## Persistent prefix replay in VS Code, 25 December 2026

Jundot Qwen3.8 Flash Next oQ4e MTP, strict depth four, grouped experts, draft shortlist, all 128 n-gram shards SSD-backed. The three-file todo request used the same folder path in separate VS Code Agent chats. Previous outputs were moved aside before each run. The timer starts before invoking the VS Code chat CLI and stops at the third file write. Server TTFT starts when generation begins. Decode rate divides total generated tokens after each call's first by total decode time, across the three file calls. Final chat summaries are excluded. File content and app correctness were outside this benchmark.

| Build and cache | Prompt tokens reused | First token (s) | Third file (s) | Generated tokens | Decode (t/s) |
|---|---:|---:|---:|---:|---:|
| Initial disk build, cold | 0 | 14.95 | 42.63 | 3327 | 136.19 |
| Initial disk build, restarted | 18810 | 7.41 | 29.02 | 2570 | 138.59 |
| Initial disk build, live | 18810 | 3.21 | 23.33 | 2412 | 139.59 |
| Revised, cold | 0 | 13.04 | 41.62 | 3429 | 134.81 |
| Revised, restarted | 20480 | 2.55 | 25.78 | 2501 | 122.90 |
| Revised, live | 20480 | 2.55 | 25.22 | 2609 | 130.71 |
| Revised, restarted without profiling | 20480 | 2.14 | 23.70 | 2650 | 140.75 |

The revised checkpoint occupies 1.25 GB of local cache. Reading and validating it at launch took 0.47–0.49 seconds on the two restarts, outside the request timer. The saved target position was 20,480 tokens with a draft position of 20,479. This leaves about 2,145 fresh IDs per new Agent chat in the same workspace. A changed workspace, tool list or chat template can reduce reuse. Zero-match requests still pay the prefill cost.

Output lengths varied, so the elapsed differences include different amounts of generation. Profiling the revised restart showed 32.1–32.9 ms of target verification and about 5 ms of drafting per round across the three writes. At the observed acceptance, 150 tokens/s requires 29.7–31.3 ms per round **including** drafting. Further prefix caching alone cannot close that gap. All tests retained full target verification.

## Strict Metal verification and short prompt edits (25 December 2026)

The 4-feature control and 8-feature candidate used all ten routed experts, depth four and the same draft shortlist. Each run used a new worker, a warmup, three coding requests capped at 320 tokens and six 384-token follow-ups to a 22K-token shared context. The tasks were HTML/JS todo, Swift LRU and Python CSV. Disk reuse was disabled for these direct worker runs to isolate RAM reuse. Rates exclude the first token and pool elapsed decode time. Wall-clock verification measurements include synchronization.

| Worker | Decode (tokens/s) | Verify (ms/round) | Six follow-ups, summed first-token time (s) |
|---|---:|---:|---:|
| Installed control | 127.67 | 27.78 | 4.67 |
| Rejected position tiling | 123.00 | 28.65 | 4.78 |
| Position tiling with retained tail | 106.56 | 33.87 | 1.62 |
| Eight features with retained tail | 131.03 | 27.14 | 1.26 |

These are separate launches, with considerable run-to-run variation. The first tiling trial looked promising in a repeated-buffer microbenchmark but lost its gain with different layer weights. The shipped change doubles features per threadgroup and distributes the final combination across eight lanes. The isolated Metal check matched 2,211,840 FP16 values bit for bit over 48 input sets. The two retained-tail builds produced matching token digests on all nine coding requests. Eight of nine matched the original control. The two original Swift LRU follow-ups had different outputs at different prefill boundaries. Both now reproduce the first sequence. Changing chunk boundaries can change floating-point rounding.

The control reprocessed 2,075–2,076 IDs on three of the six follow-ups. Keeping the previously matched tail brought all six down to 79–80 fresh IDs. Initial cold prefill remained about 12 seconds for 22K tokens. The 150 tokens/s sustained target is still open.

### VS Code Agent confirmation

Same todo prompt, three empty-folder starts at the same path, installed Swift build, depth four and the default shortlist. Timing starts at the VS Code CLI invocation with the worker ready, and stops on the third file write. TTFT is the worker's first generation time. Rates exclude first tokens and final summaries. No generated app was inspected or run.

| Run | First token (s) | All files (s) | Output tokens | Decode (tokens/s) |
|---|---:|---:|---:|---:|
| cold | 14.85 | 40.47 | 3032 | 138.34 |
| restart | 2.52 | 30.39 | 3109 | 125.04 |
| repeat | 2.42 | 28.90 | 3117 | 131.87 |

Startup preparation took 0.48 seconds for 1.25 GB on the restart. The first request reused 20,480 of 22,626 IDs. All runs mapped the entire 32 GB n-gram table from SSD. The prompt cache reduces prefill work. Output length and decode speed still vary.

## December 26, 2026 · mlx-community/Qwen3.8-Flash-Next-oQ8e-mtp

VS Code Agent in a new empty folder, 100 GB plan, 334 slots per target layer, all 128 PLE shards on SSD, adaptive depth up to four, shortlist drafts and full ten-expert verification. The live request was “Use the view tool once to list the workspace root. Do not run shell commands or change files. If the folder is empty, reply only EMPTY.”

The client sent 27 tools. The cold 22,637-token request emitted 33 tokens in 125.9 seconds including prefill. The verifier accepted 25 of 36 draft tokens. The editor executed one directory read. The follow-up reused 22,637 of 22,690 input tokens, evaluated 53 new tokens and returned EMPTY in 2.2 seconds. Editor total was 2m 8s. The worker reported 98.7 GB resident after the test. It saved five SSD prefix boundaries. This test did not exercise restoration after a restart or sustained coding throughput.

Keep the MLX residency refresh interval at 500 ms for this profile. Before that change the OS compressed tens of GB of Metal allocations after idle. After enabling it, the short arithmetic probe took 1.4 seconds, and a 393-token simulated function request returned valid arguments in 5.2 seconds. Different cache conditions prevent attribution of the entire timing change to refresh.

## December 30, 2026 · Q4 cold prefill

Jundot/Qwen3.8-Flash-Next-oQ4e-mtp, depth 4, shortlist, full verification, 95 GB target, no preloaded n-gram shards. Model loading is excluded. The first request restored zero tokens. OS file caches were left intact.

The [cold input check](README.md#cold-prefill-on-q4) used `architecture.md` with the one-sentence summary instruction and no idle delay. Each row used a fresh process with a 500 ms Metal residency refresh. The 11,091-token prompt returned the same first 16 token IDs each time.

| Lookahead | Prefill seconds | Waiting for packed rows, ms | Chunks prefetched |
|---|---:|---:|---:|
| Off | 8.985 | 240 | 0 |
| On | 7.693 | 22 | 5 |
| On | 7.576 | 32 | 5 |
| Off | 7.321 | 133 | 0 |

Mean prefill fell from 8.153 to 7.635 seconds (6.4%). Mean row wait fell from 186 to 27 ms. The fastest individual trial had lookahead off. The small sample and variable system load limit conclusions about total latency.

A separate development trial used the same 23,359 code tokens after 55 seconds idle. With both refresh and lookahead off it took 13.209 seconds. With both on it took 12.328 seconds. Both returned identical first 16 tokens. This pair cannot separate the two changes. A server request with 23,352 tokens took 13.363 seconds in target prefill, followed by 0.003 seconds when all IDs matched. These are synthetic measurements. The earlier 45.48-second VS Code SQL prefill needs a matched editor rerun before claiming a comparable gain.
