# Flash Next benchmark

## History-assisted verification

**Badger finished 2.62 seconds earlier in this one pair. Badger’s decode rate remained 4.2% below Splash’s.** Badger generated 1,811 fewer tokens, so the completion times do not establish a sustained speed advantage. Each application failed the mobile check on the first attempt and passed all six checks after a CSS edit and one retry.

| Measure | Badger, blended lookup | Splash 1.9.3 |
|---|---:|---:|
| All files first written | 58.028 s | 62.563 s |
| Final response | 79.500 s | 82.122 s |
| OpenCode elapsed | 79.517 s | 82.137 s |
| Requests | 8 | 9 |
| Output tokens | 10,643 | 12,454 |
| Pooled decode tokens/s | 191.10 | 199.52 |
| Cycles | 1,762 | 1,883 |
| Output tokens/cycle | 6.04 | 6.61 |
| Decode ms/cycle | 31.58 | 33.12 |
| Initial time to first token | 3.448 s | 1.789 s |
| Sum of first-token times | 4.679 s | 2.478 s |

On 1 January 2027, the 40-core M5 Max with 128 GiB ran Jundot Flash Next Q4 on AC power with a 95 GB budget. The [Badger configuration](README.md#blending-history-and-neural-proposals) used DFlash2 Q8, ranked candidates, up to seven neural proposals or 15 history proposals and approximate verification with ten anchor experts and five per later row. Splash used its adaptive DFlash2 tree. Both used compact agent mode, thinking off, temperature zero, a fresh worker and an empty live prefix cache. The runs were sequential. OS file caches were not cleared.

The [same subscription procedure](../../docs/benchmark-template.md#subscription-prompt-test) used a fresh OpenCode build session and empty pricing-page directory per engine, 65,536 context and 16,384 output limits, and no jsdom guidance. Both preflights reported Playwright 1.66.1, Chromium 161.0.8219.4 and verifier SHA-256 `fe0d509360cd41f224711fc9f7fa7388553d0ba97d2775fc427a77f87febc351`. Both exported prompts matched all 4,180 bytes. Reads, workspace edits and the exact verifier commands were allowed. Each attempted a directory listing that was denied. No approval waits, interruptions or server request failures occurred.

The worker combined history and neural proposals in 664 rounds and extended 89 of them to 16 rows. Another 37 rounds skipped the draft, with 537 of 555 copied proposals accepted. Among 28 changes to the selected path, 12 reached positions favored the copy and six favored the original prediction. Other changes either were not reached or matched neither candidate. All seven follow-ups reused every matching ID. At the observed cycle time, 200 tokens/s would require roughly 6.32 output tokens per cycle.

### Controlled checks

A separate comparison used the same wide-lookup Badger configuration with blending enabled, disabled, disabled and enabled, in that order. Each fresh worker saw the same 160-token copy warmup, followed by CSS utilities, JSON records and Python validation code. Each cell pools two generations. The second pair used the final fix to the 15-output boundary.

| Workload | Original cycles | Blended cycles | Original t/s | Blended t/s | Identical output IDs |
|---|---:|---:|---:|---:|---|
| CSS utilities | 131, 131 | 131, 131 | 267.82 | 263.82 | Yes |
| JSON records | 143, 143 | 138, 138 | 242.75 | 242.31 | Yes |
| Python validators | 152, 152 | 148, 148 | 237.19 | 238.73 | No |

The controller can reduce the number of rounds while making each one more expensive. The different validation code also shows that the approximate mode can change output. Blending remains opt-in.

On a repeated-code fixture the first blended version needed 82 cycles instead of 64. Following the source across confirmed bonus tokens brought this to 65. A final change lets a verified 16-row copy finish when 15 outputs remain, trimming the last unneeded input. Two 1,024-token checks then took 64 cycles each and preserved the control token IDs. The subscription runs preceded this last boundary change. The separate CSV generation checks took 146 cycles with either setting.

## Agent turns and repeated code

On 1 January 2027, [Badger with eight verification rows](README.md#resuming-agent-turns-on-m5) passed all six subscription checks on its first attempt. Splash 1.9.3 completed the task 23.90 seconds sooner, including a CSS repair after a mobile failure. The initial 16-row Badger experiment failed billing persistence through two repairs. Each build and configuration ran once with a fresh process and a new empty workspace.

| Measure | Badger, eight rows | Splash 1.9.3 | Badger, 16-row lookup |
|---|---:|---:|---:|
| Verification | 6/6, no retry | 6/6, one retry | 5/6, two retries |
| All three files first written (s) | 69.201 | 60.087 | 90.118 |
| Final response (s) | 101.560 | 77.656 | 120.581 |
| OpenCode elapsed (s) | 101.584 | 77.671 | 120.601 |
| Server requests | 21 | 9 | 27 |
| Generated tokens | 16,139 | 12,303 | 16,904 |
| Decode tokens / second | 191.39 | 212.69 | 188.17 |
| Generated tokens / cycle | 5.76 | 6.49 | 6.22 |
| Decode ms / cycle | 30.07 | 30.47 | 32.99 |
| Initial time to first token (s) | 3.163 | 1.721 | 3.111 |
| Sum of first-token times (s) | 6.702 | 3.770 | 16.308 |

**What limited throughput.** The eight-row worker completed a cycle slightly faster than Splash. Splash emitted about 0.73 more tokens each cycle. At 30.07 ms per cycle Badger needs about 6.02 tokens per cycle to sustain 200 tokens/s and 6.40 to match this Splash run. The eight-row worker also generated 3,836 more tokens and made 11 successful file edits compared with one for Splash. Output length, edits and verification failures all affect completion time. These are independent generations, so they cannot isolate the gain from any single change.

**Cache behavior.** All 20 follow-ups in the eight-row run reused every matching token. The previous five-expert build recorded 742 matching but reprocessed IDs over 14 follow-ups and 185.35 tokens/s. In the 16-row run, temporary tool validation feedback disappeared after generation. Both rolling checkpoints had advanced past the edit. This forced a 10,513-token prefill that took 6.86 seconds. The final build retains the last matching state across this edit. The final build also limits wide kernels to verification of actual 16-row history blocks. Previously, enabling wide lookup could change a nine-token prefill. M5 regressions cover both fixes separately. The table reports the original subscription runs before these two fixes.

**Repeated spans.** Eight-row lookup accepted 3,204 of 3,535 proposals. The wider experiment accepted 3,541 of 4,393. On a separate repeated Python code fixture, two warm 1,024-token generations at each width produced identical tokens. Increasing the width halved the cycle count from 128 to 64. Warm speed rose from 297.49 and 310.32 to 375.06 and 390.24 tokens/s. The initial 160-token wide run reached only 153.42 tokens/s, versus 305.39 for eight rows. Keep wide lookup experimental.

**Method.** The 40-core M5 Max with 128 GiB was on AC power. Each run used Jundot Flash Next Q4, a 95 GB budget, compact agent mode, DFlash2 with automatic verification rows, thinking off and temperature zero. Badger used a Q8 draft, seven neural proposals, ten anchor experts and five on later rows. This approximation can change outputs. Splash used its adaptive tree. OpenCode ran with 65,536 context and 16,384 output limits, no jsdom guidance, no approval waits and no interruptions. Each worker began with an empty live prefix cache. OS file caches were not flushed. Decode speed divides total output less one first token per request by total decode seconds.

The [complete prompt](../../docs/benchmark-pricing-page.txt) was submitted over standard input and checked byte for byte in each exported session. All four preflights matched. The [shared verifier](../../tools/pricing/verify.cjs) used Playwright 1.66.1, Chromium 161.0.8219.4 and SHA-256 `fe0d509360cd41f224711fc9f7fa7388553d0ba97d2775fc427a77f87febc351`.

### Follow-up on the corrected wide build

All six groups passed after two repairs. Persistence, dialogs and mobile initially failed. The first repair fixed dialogs and mobile, and the second fixed persistence. The corrected worker wrote all three files in 63.422 s. The final response arrived at 109.548 s and OpenCode exited at 109.574 s. It generated 14,738 tokens in 30 requests at 193.34 decode tokens/s. It averaged 6.03 tokens per cycle and 31.13 ms per cycle. Initial and summed first-token times were 3.135 and 9.483 s. The worker accepted 2,327/2,961 lookup proposals and reprocessed 0 matching input IDs.

This was a separate fresh run using the same prompt, preflight and limits. Several directory listings and an attempted write to a different workspace path were denied before the first file was created. These calls are included in the timings. No permission changes, approval waits or manual interventions occurred.

## Tiled Q8 inputs and confidence reranking

The [combined configuration](README.md#tiled-q8-inputs-and-confidence-reranking) reached **4.524 tokens per cycle** on the [three coding prompts](tools/bench_prompts.py). It took 254 cycles to stream 1,149 tokens after the first chunk, down from 267. The target was 4.5 tokens per cycle in 22.5 ms. At 4.524 tokens per cycle, 200 tokens/s allows **22.62 ms**. Neither timing series met that budget.

### Paired measurements

[Eight worker launches](../../docs/flash-inputs-final.jsonl) ran the four settings in table order and then in reverse order on the 40-core M5 Max with 128 GiB. Each launch used Jundot Flash Next Q4, DFlash2 Q8, compact mode, automatic width, the wide draft shortlist and the tiled output head. All four settings used trimming, ten routed experts on the anchor and five on each later row. Each worker received an arithmetic warmup and three 384-token greedy completions with no prompt reuse. Profiling counters were on and GPU tracing was off. The rates pool 383 visible tokens per completion and the time from the first to the last chunk. Cycle time uses the same elapsed time.

| Cumulative changes | Tokens/s by launch | Pooled tokens/s | ms/cycle | Verify ms/cycle | Tokens/cycle | Cycles | Proposals accepted |
|---|---:|---:|---:|---:|---:|---:|---:|
| Five-expert control | 165.28, 165.42 | 165.35 | 26.025 | 23.146 | 4.303 | 534 | 1,764 / 2,490 |
| Add column cost estimate | 167.04, 166.39 | 166.71 | 26.306 | 23.414 | 4.385 | 524 | 1,774 / 2,612 |
| Add tiled Q8 inputs | 169.81, 168.12 | 168.96 | 26.461 | 23.572 | 4.471 | 514 | 1,784 / 2,728 |
| Add confidence reranking | 170.92, 171.59 | 171.26 | 26.414 | 23.492 | 4.524 | 508 | 1,790 / 2,680 |

The combined policy improved throughput by 3.6% in this series. It ran more wide cycles (340 vs 290 at six or more rows), and each cycle took 0.39 ms longer on average. Accepted proposals per cycle rose from 3.30 to 3.52 while the fraction of all proposals accepted fell from 70.8% to 66.8%. The reranker made four changes in the six completions. Verification reached all four, chose the replacement twice and chose neither candidate twice. The same two decisions repeated in each launch. This is limited evidence of generalization. The tuning runs used the same prompts.

A [second paired series](../../docs/flash-inputs-repeat.jsonl) after updating the memory planner ran control, combined, combined, control. The estimate rose from 91.55 GB to 93.62 GB with input tables. The worker binary and output hashes were unchanged. Both modes ran faster in this series, with the control close to its [earlier 176.28 tokens/s](#reducing-expert-work-during-verification).

| Policy | Tokens/s by launch | Pooled tokens/s | ms/cycle | Verify ms/cycle | Draft ms/cycle | Tokens/cycle |
|---|---:|---:|---:|---:|---:|---:|
| Five-expert control | 177.58, 177.92 | 177.75 | 24.210 | 21.502 | 2.526 | 4.303 |
| Combined | 182.64, 182.68 | 182.66 | 24.766 | 22.016 | 2.553 | 4.524 |

The repeat gained 2.8%. The combined policy reached 186.44 tokens/s on the todo app, 208.65 on Swift and 159.54 on CSV. At the same acceptance it needs to save another 2.15 ms per cycle to reach 200 tokens/s, or 2.27 ms to reach 22.5 ms. With 2.55 ms for drafting and 0.20 ms for other work, the verification budget is about 19.87 ms. Pooling both paired series gives 171.33 tokens/s for the control and 176.77 for the combined policy, a 3.2% gain.

### Output and kernel checks

The control reproduced all three previous five-expert text hashes. The combined configuration changed all three. The cost estimate alone also changed all three. All repeated runs of a given configuration agreed. In [fixed-prefix replay](../../docs/flash-inputs-replay.json) against the same ten-expert completions, target disagreements rose from 51 to 53 of 1,149 tokens and rounds fell from 271 to 257. These are agreement counts. They do not establish whether a generated program works. Both the existing five-expert approximation and the different FP16 rounding of M5 input projections can affect output. Neither new option changes the expert count or relaxes target matching.

The [projection test](verify_inputs.py) matched the untiled M5 path bit for bit on 1,065,120 FP16 outputs for widths two through eight. All four implementations passed sampled CPU checks at projection boundaries. In the [48-layer synthetic sweep](../../docs/flash-inputs-kernels.csv), eight-row projections took 3.901 ms for separate MLX calls, 4.789 ms for the untiled M5 kernel and 3.756 ms for tiled inputs. These are medians of 21 randomized trials per mode after three warmups, excluding packing and graph construction. Keeping the original weights for prefill and short blocks costs an additional 2.07 GB for the packed tables. The [expert combination check](verify_tail.py) matched all 76,679,568 retained FP16 values over 288 cases after sharing the softmax across four features on the reduced-expert path.

The [separate GPU traces](../../docs/flash-inputs-stages.json) used the second 64-token Python completion on each worker. Both took 13 cycles and 81 rows, with different completions and widths. For eight-row cycles, generic quantized matmul command buffers fell from 194 to 14. The new path dispatched 36 tiled recurrent inputs and 12 tiled attention inputs. Both paths issued 35 fused recurrent output and residual operations. The sum of generic quantized matmul, recurrent and attention input projections and fused recurrent output timings fell from 8.13 ms over six eight-row cycles to 6.29 ms over seven, averaged per cycle. Tracing separates command buffers and changes dispatch grouping. That timing difference did not carry through to wall-clock cycle time.

## Reducing expert work during verification

The [new options](README.md#reducing-expert-work-during-verification) let DFlash2 shorten a verification block or spend fewer projections on later rows. Both are off by default. The first row of every cycle keeps all ten routed experts. Reducing the count on the other rows **changes the target model**. Those rows can enter the cache. Every proposed token still has to match the target prediction and there is no extra acceptance margin.

### Streaming performance

The [36 timed requests](../../docs/flash-tail-final.jsonl) ran on the 40-core M5 Max with 128 GiB, Jundot Flash Next Q4, DFlash2 Q8, compact checkpoints, vector Q4, the tiled head and the wide draft shortlist. The worker used the [vector configuration](README.md#vector-q4-and-draft-candidate-selection) with automatic rows and profiling counters. GPU tracing and route logging were off. The six fresh launches ran the three policies in table order and then in reverse order. Each received an arithmetic warmup and two passes over the [three coding prompts](tools/bench_prompts.py), with no prompt tokens reused. Each response had 384 visible tokens. Rates pool visible tokens and elapsed streaming time after the first chunk. Cycle time divides the same elapsed time by the number of verification rounds.

| Policy | Tokens/s by launch | Pooled tokens/s | ms/cycle | Verify ms/cycle | Tokens/cycle | Proposals accepted | Control texts matched |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original automatic width | 162.82, 155.76 | 159.21 | 27.440 | 24.709 | 4.369 | 3,556 / 4,752 | 12/12 |
| Trim with ten experts | 162.48, 158.23 | 160.33 | 27.249 | 24.525 | 4.369 | 3,544 / 4,696 | 4/12 |
| Trim with five on later rows | 176.50, 176.06 | 176.28 | 24.412 | 21.729 | 4.303 | 3,528 / 4,980 | 0/12 |

Trimming alone saved 1.0% of routed selections. Its small throughput difference was within launch variation. Combining it with five experts on later rows reduced routed selections by 38.7% and cycle time by 3.03 ms. Throughput rose 10.7%. The individual task rates were 168.90 tokens/s for the todo app, 199.73 for Swift and 164.18 for CSV. At 4.303 visible tokens per cycle the combined path needs 21.52 ms per cycle to sustain 200 tokens/s, another 2.90 ms below the measured time.

The [initial sweep](../../docs/flash-tail-scan.jsonl) varied only the later expert count with trimming off. A single pass per configuration yielded 155.41 tokens/s at ten, 150.70 at eight, 160.68 at five, 153.46 at three and 120.24 at one. One expert cut cycle time to 23.61 ms but required 404 cycles versus 263 at ten. The reduced acceptance outweighed the shorter cycles.

A [second sweep](../../docs/flash-tail-retest.jsonl) followed a rebuild that isolated the smaller combine kernel from M5 tensor prefill. It used one pass per worker. The original policy reached 162.95 tokens/s. With trimming, counts of ten, six, five, four and three yielded 160.68, 165.15, 178.41, 164.38 and 171.13 tokens/s respectively. At three experts the worker needed 286 cycles at 23.48 ms each. At five it needed 267 at 24.12 ms each. The latter was fastest overall on this test.

### Output and work checks

The [reference replay](../../docs/flash-tail-replay.json) used identical saved completions from the full worker. After the first token it forced the same 1,149 positions across all three tasks. The original policy disagreed with the reference at zero positions, trimming at six and trimming with five later experts at 51. Block sizes can affect numerical results with the full expert count. With a reduced expert count even the first row of the next cycle can use a changed cache. The same prompts informed the depth heuristic and the choice of count. Text hashes and replay measure agreement on those prompts. We did not grade generated programs or establish quality on other workloads.

For a separate [routing check](../../docs/flash-tail-routes.json), we read the GPU's indirect projection records for one pass per configuration. We excluded warmup and checked the layer counts against the depth histogram. All texts matched the corresponding timed runs.

| Policy | Cycles | Routed selections including single rows | Multi-row groups issued | Multi-row distinct IDs summed over layers and cycles |
|---|---:|---:|---:|---:|
| Original | 263 | 696,480 | 465,348 | 413,702 |
| Trim | 263 | 689,760 | 459,652 | 409,701 |
| Trim with five later experts | 267 | 426,960 | 298,857 | 272,859 |

The last case includes 426,480 selections in the indirect tables plus 480 on a final single row handled by the ordinary one-token kernel. Counts exclude the shared Q8 expert. Each group issues one gate/up and one down projection, and can serve up to three rows.

The [GPU profiles](../../docs/flash-tail-stages.json) used the second 64-token Python completion on each worker. Mean expert time per cycle changed from 9.819 to 7.811 ms. Gate/up took 6.113 and 4.741 ms, down took 3.421 and 2.687 ms, and combination took 0.285 and 0.383 ms. These are diagnostic timings. Tracing separates dispatches and the two completions differed, taking 21 cycles over 112 rows and 13 cycles over 81 rows respectively.

The [kernel check](verify_tail.py) exercised 288 route tables and prefill cases across widths 1–16 and later expert counts 1–9. All 76,679,568 retained FP16 values matched the reference with the same ranks masked out, including when skipped slots contained NaNs. The M5 worker test in [test_dflash2.py](../../tests/test_dflash2.py) covers short requests, a predicted stop, long prefill and prefix reuse for both ten and five experts.

## Interleaved Q4 expert weights

[This layout](README.md#interleaved-q4-expert-weights) puts each SIMD group's four columns of scale and bias pairs next to the Q4 weights it will read. Each lane processes 16 inputs in the original order. For 512 inputs the record is 1,152 bytes. Down uses a 288-byte final record for its last 128 inputs. Gate and up share a table. The existing vector kernel handles dequantization. The final version also computes four adjacent residual features per thread, sharing one softmax across them. No changes to the draft, verification tree, number of experts or checkpoint files are needed.

### Isolated checks

The [verifier](verify_fullk.py) matched all nine original weight, scale and bias planes and six prompt gather cases. It also matched 18,539,928 FP16 values bit for bit across widths 1–16 on mixed, fully shared and disjoint routes. This includes activated experts, the shared gate, down projections and the injected residual. The M5 worker test in [test_dflash2.py](../../tests/test_dflash2.py) compared generated tokens including a long sorted prefill and prefix reuse.

The [timed sweep](../../docs/flash-stream-kernels.csv) rotates the route pool across 512 experts to avoid repeatedly fetching the same small set of weights. Each case uses the same ten projections in both modes, with three warmup trials then 39 randomized trials. The timing includes routing, both expert projections and combination. It excludes packing. The percentages below compare sums of per-width median times. Positive numbers mean less time.

| Routing | Widths 2–4 | Widths 2–8 |
|---|---:|---:|
| Ten distinct experts per token with no overlap | 0.28% | 0.53% |
| One common expert and nine from a pool of 47 | 0.67% | 0.79% |
| Ten common experts | 0.38% | 1.00% |

### Isolating the weight layout

These runs used the original scalar combine kernel. Both configurations used the [vector and ranked draft settings](README.md#vector-q4-and-draft-candidate-selection) with automatic width and ten routed experts. The machine was a 40-core M5 Max with 128 GiB running Jundot Flash Next Q4 and a Q8 DFlash2 draft.

The [four profiles](../../docs/flash-stream-stages.json) used the second of two 64-token Python completions per launch with the same token IDs, 21 cycles and 112 verification rows each. Stage tracing separates command buffers. The times measure GPU execution and exclude time in the queue.

| Mean ms/cycle | Vector Q4 | Interleaved Q4 |
|---|---:|---:|
| Gate and up | 6.707 | 6.669 |
| Down | 3.690 | 3.660 |
| Combine | 0.337 | 0.314 |
| Total expert work | 10.734 | 10.642 |

The two projections saved 0.069 ms per cycle on average. The unchanged combine kernel also varied. Total expert work took 10.964 and 10.504 ms in the two vector runs and 10.600 and 10.685 ms in the interleaved runs. The difference in means is smaller than the variation between launches.

The [48 streaming requests](../../docs/flash-stream-requests.jsonl) ran as two four-launch tests. The order was vector, interleaved, interleaved, vector and then the reverse. Each launch ran an arithmetic warmup and two passes over [three coding prompts](tools/bench_prompts.py). Each response had 384 visible tokens. Pooled throughput divides the 383 tokens after each first chunk by streaming time. It excludes startup and first-token latency. The worker reused zero prompt tokens. We compared text hashes to the previous vector run. We did not grade the generated programs.

| Layout alone | First four launches, tokens/s | Reversed order, tokens/s | Pooled tokens/s | Verification ms/cycle | Text matches |
|---|---:|---:|---:|---:|---:|
| Vector | 115.01 | 125.08 | 119.83 | 32.156 | 24/24 |
| Interleaved | 109.40 | 128.28 | 118.09 | 32.700 | 24/24 |

Each worker needed 2,104 cycles and accepted 7,112 of 9,504 proposals. Preparation with interleaving took 1.81–2.63 seconds at startup. Throughput fluctuated substantially on this system. The unchanged vector configuration ranged from 104.67 to 144.15 tokens/s across its four launches. The ordering reversed between tests, so the weight layout alone did not deliver a consistent throughput improvement.

### Final build with four-feature combination

The [final 24 requests](../../docs/flash-stream-final.jsonl) used the same protocol with the control on the first and last launches. Each optimized thread applies a single set of normalized probabilities and one shared gate to four features. The gate, up and down projections use the same interleaved tables as above. No GPU tracing was active during any HTTP test.

| Mode | First launch tokens/s | Second launch tokens/s | Pooled tokens/s | Draft ms/cycle | Verify ms/cycle | Total ms/cycle | Mean first token |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vector | 162.55 | 162.18 | 162.36 | 2.530 | 24.220 | 26.908 | 121.2 ms |
| Interleaved with four-feature combine | 162.31 | 161.75 | 162.03 | 2.538 | 24.270 | 26.963 | 107.0 ms |

Each configuration accepted 3,556 of 4,752 proposals and required 1,052 cycles. All 12 interleaved responses matched the control. Preparation with the new layout took 1.81 and 1.84 seconds. The mean wait for the first token fell by 14.2 ms. Sustained throughput changed by −0.2%, within launch variation. The new path remains opt-in.

In the [final pair of GPU profiles](../../docs/flash-stream-final-stages.json), both workers again generated identical tokens in 21 cycles and evaluated 112 rows. Expert GPU time was 10.389 ms per cycle for the control and 10.525 ms for the interleaved version. The latter spent 6.368 ms on gate and up, 3.809 ms on down and 0.348 ms on combination. The small gains in the isolated tests did not persist in the full model.

At 4.369 visible tokens per cycle, 200 tokens/s requires 21.84 ms per cycle. The interleaved worker took 26.96 ms in the HTTP comparison. At constant acceptance it would need to save another 5.12 ms. Rearranging weights preserves the number of Q4 codes consumed by the active routes.

### How often experts share work

The [route counts](../../docs/flash-stream-routes.json) cover one more pass over the three coding prompts with the final configuration. The [route profiler](README.md#interleaved-q4-expert-weights) reads the GPU's dispatch records after completion. This pass excludes the arithmetic warmup and single-token prompt tails. All three texts matched the control. Layer counts at each width matched the depth histogram times 48 layers, totaling 12,624 layer executions in 263 cycles. We excluded these profiling requests from throughput measurements.

The router issued 465,348 groups for 413,702 distinct expert selections, counting distinct IDs separately for each layer and cycle. Of these groups, 292,054 served a single token (62.8%), 115,456 served two and 57,838 served three. The current cap split work into 51,646 extra groups. This is a count of projection work groups, and cache hits can reduce traffic to memory.

A four-row cap would issue 430,352 groups, a 7.5% reduction. We tested temporary three- and four-row variants with the same interleaved layout and four-feature combination. Both matched the automatic policy on 18,539,928 FP16 outputs. Each [timing comparison](../../docs/flash-stream-caps.csv) used 29 trials per case and ten projections per trial. Summing median times over widths 2–8, the four-row variant saved 3.0% on fully shared routes but cost 1.2% on mixed routes and 0.4% on disjoint routes. Fixed triples were within 0.1% on mixed routes. We kept the existing automatic caps and left the four-row prototype out of the release build.

## Vector Q4 and draft candidate selection

The [launch options](README.md#vector-q4-and-draft-candidate-selection) are independent experiments. The reference here is the **previous** hybrid Q4 worker with recurrent fusion enabled, called `base` in the data. All native variants used ten experts, a Q8 DFlash2 draft, automatic verification width, the M5 tiled head, compact checkpoints and the 95,744-token common prefix in the draft vocabulary. The tests ran on the 40-core M5 Max with 128 GiB and Jundot Flash Next Q4.

Each fresh server received an arithmetic warmup, then two passes over the [three coding prompts](tools/bench_prompts.py). Each request produced 384 visible tokens. Rates divide the 383 tokens after each first chunk by streaming time, pooled across requests. They exclude loading, prompt processing and the wait for the first chunk. We compared SHA-256 hashes of response text against the previous hybrid worker and did not grade the generated programs. GPU tracing was off for HTTP timing.

### What changed

* The vector kernel uses aligned activation reads. It decodes weight nibbles once for three-row groups and preserves the original FP32 accumulation order. The [vector comparison](../../docs/flash-vector-kernels.csv) used 39 trials with ten projections per trial. Summed median time over widths 2–8 fell by 0.82% on mixed routes and 5.04% on fully shared routes. [Validation](verify_hybrid.py) matched 36,807,210 FP16 values for the three grouping policies.
* The draft now has an optional Metal top-16 selector. It keeps FP32 logits until selection, breaks ties by token ID and merges lists without materializing a full vocabulary index. [The test](verify_draft_topk.py) checked both IDs and scores against a stable sort at nine widths. The target still sees the entire vocabulary.
* The experimental tensor path packs each expert's gate and up projections together. Each SIMD group performs a complete matrix product over the input channels of one tile. [Packing and prefill](verify_fullk.py) matched all nine original weight, scale and bias planes and six gather cases exactly. Dequantizing before the multiplication changes rounding. Across 12,359,952 checked values the maximum relative L2 error per output array was 0.094%. At eight rows the [isolated timings](../../docs/flash-fullk-kernels.csv) fell from 245.52 to 217.58 µs for mixed routes and from 195.67 to 71.70 µs for fully shared routes. With two to four mixed rows the tensor implementation was slower.

### Live measurements

The [first 30 requests](../../docs/flash-vector-first.jsonl) tested five configurations once each. The control averaged 158.10 tokens/s and vector Q4 alone averaged 164.46. Adding the new selector yielded 153.62, including one first HTML request at 103.62. This run's draft time fell from 2.65 to 2.48 ms per cycle against the control. Both single-path changes preserved all six control responses and required 526 cycles.

The [next 48 requests](../../docs/flash-vector-repeat.jsonl) ran in table order and then reversed it. The new selector was enabled in both new Badger configurations. Splash 1.9.3 used its automatic scheduler. Badger reused zero prompt tokens. Splash reused 32 per request on its second pass.

| Mode | First launch t/s | Second launch t/s | Pooled t/s | ms/cycle | Visible tokens/cycle | Control text matches |
|---|---:|---:|---:|---:|---:|---:|
| M5 tensor experts | 153.00 | 105.53 | 124.91 | 34.71 | 4.336 | 0/12 |
| Vector Q4 and ranked draft | 164.52 | 120.10 | 138.85 | 31.47 | 4.369 | 12/12 |
| Badger control | 162.36 | 142.97 | 152.05 | 28.73 | 4.369 | 12/12 |
| Splash | 195.10 | 189.42 | 192.22 | 24.98 | 4.803 | 0/12 |

There was substantial background activity during the return pass. The control slowed by 12% and vector Q4 by 27%. The last tensor launch failed its memory check before serving any request. We repeated it when the original memory check passed. The table includes all completed requests. The large variation limits how much of the observed gap can be attributed to the kernel choices.

### Back-to-back comparison under load

The [24-request comparison](../../docs/flash-vector-paired.jsonl) used the same prompts, model, strict settings and warmup in the order control, vector and ranked draft, vector and ranked draft, control. The system remained under load. One launch stopped at its memory check, then succeeded on a fresh attempt before timing. The original memory limits stayed in place.

| Mode | First launch t/s | Second launch t/s | Pooled t/s | Draft ms/cycle | Verify ms/cycle | Cycles |
|---|---:|---:|---:|---:|---:|---:|
| Badger control | 115.53 | 115.23 | 115.38 | 4.430 | 32.952 | 1,052 |
| Vector Q4 and ranked draft | 117.46 | 114.35 | 115.89 | 4.216 | 32.996 | 1,052 |

Both configurations accepted 3,556 of 4,752 proposals. All 12 responses matched the control exactly. Draft time fell by 4.8% and total cycle time by 0.17 ms. The pooled throughput difference was +0.44%, smaller than the variation across launches. The sign reversed on the second pair. This supports a faster draft stage, with no reliable end-to-end lead. At 4.369 tokens per cycle, 200 tokens/s still requires 21.84 ms for the entire cycle. Even the faster 164.52 tokens/s launch spent 23.91 ms in target verification alone.

### GPU stages and acceptance

The [instrumented GPU runs](../../docs/flash-vector-stages.json) use the second of two 64-token Python completions on each worker. All three produced identical token sequences in 21 cycles. The control and vector kernel verified 112 rows each. The tensor worker verified 110. Separate command buffers let us attribute time by stage, but greatly increase queue delays. The numbers below measure GPU execution per cycle, excluding queue delays.

| Stage | Hybrid control | Vector and ranked draft | Tensor and ranked draft |
|---|---:|---:|---:|
| Draft vocabulary projection | 0.498 ms | 0.498 ms | 0.496 ms |
| Draft top 16 | 0.197 ms | 0.026 ms | 0.039 ms |
| Expert gate and up | 6.826 ms | 6.701 ms | 8.270 ms |
| Expert down | 3.749 ms | 3.788 ms | 3.847 ms |
| Expert combination | 0.293 ms | 0.328 ms | 0.393 ms |
| Total expert work | 10.868 ms | 10.817 ms | 12.510 ms |

The selector saved 0.170 ms per cycle in this trace. The new vectorized projections saved 0.051 ms including combination. Expert work still dominates. The tensor kernel's advantage on fully shared synthetic inputs did not carry over to these routes.

For branching, `oldtree` and `tree` in the first comparison both used the vector kernel, FP32 selection, shared caches and an eight-row ceiling. The new [depth-dependent calibration](TreeCost.swift) raised recovered tokens from 21 to 43 and reduced cycles from 526 to 518. Proposals rose from 2,547 to 2,615. Throughput fell from 160.15 to 156.26 tokens/s. Each matched the control text on only one of six requests. Both runs used strict verification, but changes to the verification shape can alter target rounding.

The [identical-prefix replay](../../docs/flash-vector-replay.json) forced the same three 384-token completions. The ranked single path took 263 cycles across 1,451 rows with no target disagreements. The previous tree needed 253 cycles across 1,505 rows. The calibrated tree took 260 cycles across 1,530 rows. It recovered 25 branch tokens instead of 10, but also cut off a correct next proposal 41 times instead of 17. Both tree runs had six target disagreements. Each tree planner adapted to the measured cost of verification, so these counts can vary across launches. Forced replay is a diagnostic only.

## Hybrid experts and measured trees

On 31 December 2026 the 40-core M5 Max with 128 GiB ran Jundot Flash Next Q4 with DFlash2. Badger used strict ten-expert verification, the M5 tiled head, compact recurrent checkpoints, direct Q4 columns and the 95,744-token draft shortlist. The [launch command](README.md#hybrid-experts-recurrent-fusion-and-measured-tree-scheduling) adds hybrid experts and recurrent fusion (`both`). The tree variant (`all`) adds `BADGER_COST_TREE=1` with the default eight-row ceiling. Splash 1.9.3 ran through `./badger serve flash-next --splash`.

Each launch used an arithmetic warmup, then two passes over the [three coding prompts](tools/bench_prompts.py). One server ran at a time with GPU tracing off. All requests reached 384 visible tokens. The pooled rate divides 4,596 tokens per configuration by total time between the first and last text chunks. Cycle time uses that same interval. The second pass reused 32 prompt tokens per request in Splash and zero in Badger. Time to first token is excluded. Control matches compare response text hashes by task. We did not grade the generated programs.

### First comparison

The [first 48 requests](../../docs/flash-hybrid-requests.jsonl) ran in table order then in reverse. The control used the [previous throughput settings](README.md#m5-vocabulary-tiling-and-cycle-latency).

| Mode | First launch t/s | Second launch t/s | Pooled t/s | Tokens/cycle | ms/cycle | Cycles | Control text matches |
|---|---:|---:|---:|---:|---:|---:|---:|
| Badger control | 162.09 | 140.74 | 150.66 | 4.369 | 29.00 | 1,052 | 12/12 |
| Hybrid experts and fusion | 162.14 | 150.83 | 156.28 | 4.369 | 27.95 | 1,052 | 12/12 |
| Both kernels and measured tree | 163.98 | 146.38 | 154.68 | 4.493 | 29.04 | 1,023 | 6/12 |
| Splash | 160.53 | 176.67 | 168.21 | 4.685 | 27.85 | 981 | 0/12 |

The two kernels preserved all 3,556 accepted proposals out of 4,752. Mean verification time fell from 26.04 to 25.03 ms per round. The 3.7% pooled throughput gain came almost entirely from the second launch. The tree used 42 branching rounds and recovered 39 tokens. It saved 29 rounds overall, but the extra cost per round outweighed the savings.

### Repeat after fixing the end of the tree

The target normally contributes one token after the accepted draft. The planner now reserves space for that token at the output limit. The [next 36 requests](../../docs/flash-hybrid-final.jsonl) ran in the order below and then in reverse. The kernels and Splash were unchanged. This comparison used the same control hashes as the first.

| Mode | First launch t/s | Second launch t/s | Pooled t/s | Tokens/cycle | ms/cycle | Cycles | Control text matches |
|---|---:|---:|---:|---:|---:|---:|---:|
| Splash | 197.23 | 175.11 | 185.51 | 4.833 | 26.05 | 951 | 1/12 |
| Both kernels and measured tree | 161.93 | 160.95 | 161.44 | 4.484 | 27.78 | 1,025 | 4/12 |
| Hybrid experts and fusion | 162.01 | 162.81 | 162.41 | 4.369 | 26.90 | 1,052 | 12/12 |

Splash completed more useful tokens per cycle and finished each cycle faster. Even on the first pass with zero prefix reuse, Splash averaged 186.55 tokens/s and the two kernels averaged 163.77. One Splash CSV response matched the control exactly. It took 78 cycles, compared with 92 for the two kernels and 89–90 for matching tree responses. The other prompts can diverge between workers. The launch variation and output differences limit how precisely we can attribute the gap.

The tree recovered 40 tokens in 50 branching rounds. Compared with the two kernels alone, it raised tokens per cycle by 2.6% at a 3.3% cost in cycle time. It helped on the HTML task (158.58 vs 153.04 tokens/s) and slowed Swift (179.13 vs 182.46) and CSV (149.37 vs 154.87). All three changes remain optional.

At 4.369 tokens per cycle, Badger needs 23.55 ms to tie this Splash result and 21.84 ms to reach 200 tokens/s. Target verification alone took 24.07 ms per cycle. Eliminating all draft time would still leave a gap. At the current 26.90 ms cycle time, 200 tokens/s requires 5.38 visible tokens per cycle.

In [two additional launches](../../docs/flash-hybrid-wide.jsonl) with `BADGER_DFLASH_TREE_ROWS=16`, the planner reached 13 and 15 rows. The first launch averaged 152.13 tokens/s, including a 105.02 tokens/s CSV response with 33.43 ms of verification per cycle. The second averaged 164.04. Combined, the wider ceiling used 1,022 cycles at 28.49 ms, averaging 157.86 tokens/s with 5/12 control matches. It recovered 58 tokens, but only saved three cycles overall compared with the eight-row ceiling. The extra width did not close the gap.

### Identical-prefix diagnostics

The [replay results](../../docs/flash-hybrid-replay.json) use the same three saved 384-token control completions for each policy. The [replay tool](README.md#replay-a-saved-coding-completion) hashes the prompt and response tokens for comparison and forces the saved continuation at each step. The diagnostic counts disagreements at reached target positions. It uses measured verification time plus a fixed 2.6 ms allowance for drafting to avoid learning replay overhead. Only live generation measures throughput.

| Prompt | Control or kernels alone, cycles | With tree, cycles | Rows without / with tree | Correct next proposal cut off, without / with tree | Tree target disagreements |
|---|---:|---:|---:|---:|---:|
| HTML task list | 97 | 95 | 473 / 484 | 15 / 11 | 4 |
| Swift | 74 | 75 | 480 / 501 | 6 / 4 | 2 |
| CSV | 92 | 89 | 498 / 508 | 14 / 8 | 1 |

Control and the two kernels alone had zero disagreements. The tree saved four cycles across the three references and verified 42 more rows. It reduced premature cuts from 35 to 23. In 49 remaining misses, the correct successor ranked second in the draft. Changing row counts can change floating-point reduction order and greedy tokens. A replay follows the reference even after a disagreement, while generation continues with the actual target choice.

### GPU profile and numerical checks

The [GPU profiles](../../docs/flash-hybrid-stages.json) use the second of two 64-token Python completions per worker. All five captures used 112 rows over 21 rounds and produced identical token IDs. Separate command buffers allow stage attribution but add overhead. With ordinary batching, elapsed time per cycle fell from 27.11 ms to 25.87 ms and GPU coverage fell from 26.07 ms to 24.90 ms. The tree chose no forks on this short example.

| GPU stage | Control ms/cycle | Both kernels ms/cycle |
|---|---:|---:|
| Expert gate and up | 6.27 | 6.03 |
| Expert down | 3.59 | 3.38 |
| Expert combine | 0.28 | 0.27 |
| Recurrent projections and residual injection | 3.66 | 3.41 |
| Recurrent update | 0.87 | 0.85 |
| Recurrent checkpoint replay | 0.50 | 0.53 |
| Residual mixer | 3.29 | 3.21 |

The 9.69 ms for expert gate, up, down and combine remains the largest measured cost. The new recurrent kernel folded 735 of 987 separate residual injections into the projection in this trace. These are instrumented GPU measurements from a different workload than the HTTP comparisons.

The [expert verifier](verify_hybrid.py) compared all three hybrid policies with ordinary Q4 columns for mixed and fully shared routes at widths 2–16. It matched 36,807,210 FP16 values bit for bit. The [calibration sweep](../../docs/flash-hybrid-kernels.csv) used 19 trials of 10 projections per timed case. Summing the medians across the sampled widths, automatic grouping saved 0.90%, fixed pairs 0.60% and fixed triples 0.95%. Automatic grouping led on the mixed routes alone. The small differences make live testing important.

The [recurrent verifier](verify_fused_residual.py) checked packed and split inputs, both gate strides and widths 2–8. It matched 1,433,600 FP16 residual outputs and all recurrent states and checkpoints exactly.

A separate [18-request grouping check](../../docs/flash-hybrid-caps.jsonl) ran fixed pairs, fixed triples and automatic grouping in that order, each with fusion enabled. Each had a single launch with 2,298 timed tokens. All three used 526 cycles and reproduced all six control responses. Pairs averaged 157.19 tokens/s, triples 151.38 and automatic grouping 142.74. On the second pass alone the rates were 163.97, 162.05 and 141.29. The final launch also had higher mean time to first token (139 vs 120 ms). The large variation between launches of the same automatic policy makes this a weak basis for choosing a permanent setting.

## Flash Next Q4 cycle time

**The optimized worker averaged 29.28 ms per round with 4.369 visible tokens per round.** The opt-in 21 ms controller averaged 21.26 ms with 2.080 tokens per round. For total generation time, use the [throughput command](README.md#m5-vocabulary-tiling-and-cycle-latency) without the controller.

| Mode | First launch t/s | Second launch t/s | Pooled t/s | Tokens/cycle | ms/cycle | Cycles | Control text matches |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous aligned kernel | 157.30 | 135.52 | 145.60 | 4.369 | 30.01 | 1,052 | 12/12 |
| Parallel mixer and tiled vocabulary | 161.97 | 138.28 | 149.19 | 4.369 | 29.28 | 1,052 | 12/12 |
| Same worker with `BADGER_CYCLE_MS=21` | 101.74 | 94.21 | 97.83 | 2.080 | 21.26 | 2,210 | 3/12 |

On 31 December 2026 the 40-core M5 Max with 128 GiB ran the Jundot Flash Next Q4 checkpoint with strict ten-expert verification, compact recurrent checkpoints and the 95,744-token draft prefix. The [36 timed requests](../../docs/flash-cycle-budget.jsonl) used the [three coding prompts](bench.py) with a 384-token cap. Each fresh server received the arithmetic warmup followed by two passes over the prompts. We ran the table in order then in reverse, one worker at a time, with GPU tracing off. Each mode produced 4,596 visible tokens after the first chunks. Pooled rates divide those tokens by total streaming time. No prompt tokens were reused. Text comparisons use a SHA-256 hash per response. The programs were not graded.

The earlier 29.32 ms result came from a different pair of launches. In this comparison the control and optimized worker both slowed on the return pass. Cycle times were 27.77 and 26.97 ms on the first pass, then 32.24 and 31.59 ms on the return pass. The pooled improvement was 0.73 ms per round, or 2.5% in throughput. Both workers verified 5.517 rows per round and accepted 3,556 of 4,752 proposals. Draft time fell from 2.93 to 2.82 ms and verification time from 26.92 to 26.32 ms. At that acceptance rate, 200 tokens/s requires 21.84 ms, another 7.44 ms below the pooled result.

The latency controller verified two rows in 1,702 rounds and three in 508 rounds. It accepted 2,394 of 2,718 proposals. This higher fraction yielded fewer useful tokens per round. Throughput fell by 34.4% versus the optimized worker. Shorter verification shapes can change target rounding, and elapsed time affects the choice of shape. The two launches averaged 21.05 and 21.45 ms. The controller is a soft target and cannot meet every deadline.

### Kernel and cache checks

The residual mixer distributes the final sigmoid and multiplication over SIMD lanes while preserving the accumulation order. The recurrent path skips allocating initial state when both cache entries exist. The M5 vocabulary head groups 32 output rows and 64 input channels per tile. One aligned load supplies each lane's four weight words and the four tensor steps share the same scale and bias. The additional table occupies 644 MiB. The [mixer comparison](verify_mixer.py) matched 2,088,960 FP16 results and the [vocabulary comparison](verify_tiled_head.py) matched 36,829,888 FP16 logits at widths 2–16, including the fixed and adaptive draft tails. A separate experimental normalization fusion matched synthetic inputs but changed two of three coding responses, so we discarded it.

The [GPU traces](../../docs/flash-cycle-stages.json) cover a different workload, the second of two 64-token Python completions. With normal command batching, both throughput workers used 112 rows in 21 cycles and emitted identical token IDs. Cycle time fell from 27.12 to 26.32 ms. GPU intervals covered 25.32 ms of the latter, with 0.61 ms waiting for submission. The latency run used 77 rows across 31 cycles and averaged 21.08 ms. Its second completion matched the control, but its two completions differed from one another.

| GPU stage | Control ms/cycle | Optimized ms/cycle |
|---|---:|---:|
| Residual mixer | 3.54 | 3.19 |
| Target vocabulary head | 1.49 | 1.16 |
| Draft vocabulary head | 0.59 | 0.46 |
| Expert gate, up, down and combine | 9.96 | 9.96 |
| Recurrent projection | 3.47 | 3.47 |

Stage tracing submits each operation separately and adds overhead. The table is useful for attributing changes. The normal timeline measures the overall cycle. Even removing the entire measured submission gap would leave the verification work above the 21 ms goal on this trace.

## Aligned column reads on Flash Next Q4

**Native Badger reached 148.99 visible tokens/s against Splash at 196.49.** The aligned kernel improved pooled native throughput by 3.1% in this comparison and kept all 12 control response hashes. The previous binary ranged from 134.47 to 156.26 tokens/s, so the size of the end-to-end gain is uncertain. The 200 tokens/s target remains open.

| Engine | First launch t/s | Second launch t/s | Pooled t/s | Tokens/cycle | ms/cycle | Cycles |
|---|---:|---:|---:|---:|---:|---:|
| Badger, previous column reads | 156.26 | 134.47 | 144.55 | 4.369 | 30.22 | 1,052 |
| Badger, aligned column reads | 148.92 | 149.06 | 148.99 | 4.369 | 29.32 | 1,052 |
| Splash 1.9.3 | 195.69 | 197.29 | 196.49 | 4.869 | 24.78 | 944 |

On 31 December 2026 the 40-core M5 Max with 128 GiB ran the Jundot Flash Next Q4 checkpoint. Both native binaries used the [compact checkpoint command](README.md#compact-checkpoints-packed-q4-and-draft-coverage) with `BADGER_WIDE_SHORTLIST=1`. The launcher selected three-row compact replay. Splash ran with `./badger serve flash-next --splash`. Each server ran alone and used its own DFlash2 implementation with automatic width. We launched the three modes in table order and then reversed it. Each launch received the arithmetic warmup and two repetitions of the [three coding prompts](bench.py). The [36 request records](../../docs/flash-aligned-q4.jsonl) include text hashes, timing, reuse and acceptance. These are throughput tests. We did not grade the generated programs.

Each pooled rate divides 4,596 visible tokens after the initial chunks by total stream time. The first timed HTML request on the new shader ran at 111.5 tokens/s versus 149.3 on its repeat. Both are included. Pooling just the second repetition of each launch gives 143.72 tokens/s for previous reads, 152.77 for aligned reads and 197.48 for Splash. Native Badger reused no prompt tokens. Splash reused 32 on every repeated request. Without any prefix hits, the first repetitions averaged 145.39 tokens/s for the aligned kernel and 195.50 for Splash. Mean time to first token on those uncached prompts was 124 ms versus 47 ms.

At the measured 4.369 tokens/cycle, Badger needs 22.23 ms per cycle for parity and 21.84 ms for 200 tokens/s. Both the cycle time and the number of useful tokens matter. Splash evaluated 9.53 rows/cycle against Badger's 5.52. It accepted 3,659 of 8,049 proposals, compared with 3,556 of 4,752 for Badger. The counts include any accepted suffix beyond an output cap. The rate calculation uses only visible tokens.

A [separate GPU profile](../../docs/flash-packed-stages.json) used two identical 64-token Python completions per worker and summarized the second completion. The old and aligned workers both used 112 verification rows in 21 cycles and returned identical token IDs. Gate/up, down and combine together fell from 10.24 to 9.95 ms per cycle in stage mode. On the aligned worker the sum of the three median intervals increased from 6.77 ms at three rows to 13.88 ms at eight. A launch with normal command batching covered 26.12 of 27.12 ms per cycle with GPU intervals. The gap before submission was 0.62 ms. Even eliminating that gap would leave most of the difference to 200 tokens/s. These traces measure a different workload from the HTTP tests.

### Expert kernel trials

The existing Q4 word layout allows an aligned 8-byte load of sixteen weights at once. The column kernel now reads them together and keeps its original FP32 accumulation order. This does not require transposing model weights at startup. The routed gate, up and down projections passed [2,332,935 FP16 checks](verify_columns.py) against paired execution. The [packed comparison](verify_packed.py) also matched 6,179,976 exact-mode values.

The [isolated GPU samples](../../docs/flash-q4-kernels.csv) compare identical inputs in randomized order, excluding three warmup trials per shape. Each trial evaluated ten projections or projection sequences. At three to eight rows, the aligned kernel reduced combined median paired time by 2.6–3.5% in the 37-trial mixed-route test. At 16 rows the decrease was 8.3%. The separate sharing experiment compared the original pair with groups of three, groups of four and a four-row variant that processes activations sequentially (`chunk`). With mixed routes and with all tokens selecting the same ten experts, none consistently beat pairs. The worker keeps paired execution. For the earlier checkpoint, shortlist and overlap tables below, ordinary columns used the earlier scalar loads.

## Shortlist and draft overlap under repeated requests

The [36 repeated requests](../../docs/flash-shortlist-final.jsonl) used the 95,744-token fixed shortlist and three-row compact recurrent checkpoints with the original column kernel. Each server received an arithmetic warmup, then two rounds of the HTML, Swift and CSV prompts in `bench.py`. We launched Badger, Splash and Badger with `BADGER_DFLASH_OVERLAP=1`, then reversed the order. No tracing or concurrent inference ran during the comparison. Each mode emitted 4,596 measured tokens after the first visible chunk of each response.

| Mode | First launch t/s | Second launch t/s | Pooled t/s | Tokens/cycle | ms/cycle | Cycles |
|---|---:|---:|---:|---:|---:|---:|
| Native, wider shortlist | 156.22 | 141.93 | 148.73 | 4.369 | 29.37 | 1,052 |
| Native, wider shortlist and overlap | 151.22 | 150.64 | 150.93 | 4.336 | 28.73 | 1,060 |
| Splash 1.9.3 | 194.92 | 171.90 | 182.69 | 4.813 | 26.34 | 955 |

There were 1,048 early draft submissions over 1,060 cycles with overlap. This confirms submission order alone. The observed 1.5% pooled gain reversed between launch pairs and the Swift response changed. The two other responses matched. Overlap remains opt-in.

The first round of requests in each launch reused no prefix on either engine. Their pooled rates were 154.58 tokens/s for the wider list, 153.81 with overlap and 184.71 for Splash. On repeats Splash reused 32 input tokens per request and native Badger reused none. Mean time to first token on Splash fell from 47.93 ms to 23.01 ms. Without overlap, Badger took 118.44 and 129.64 ms respectively. The throughput figures above exclude first-token latency.

## Wider and adaptive draft vocabularies

A follow-up on the same M5 Max removed the router-reuse and QKV-fusion experiments from the shortlist comparison. The [42 coding requests](../../docs/flash-shortlist-requests.jsonl) used the same warmup, limits, prompt order and forward/reverse protocol as the [checkpoint comparison](#compact-checkpoints-and-packed-expert-weights). The two passes varied substantially. The compact control emitted identical text in 272 cycles per pass at 152.05 then 128.58 tokens/s. These measurements do not establish a stable 9.6% speedup for the wider vocabulary.

| Configuration | Forward t/s | Reverse t/s | Pooled t/s | Tokens/cycle | ms/cycle | Text matches |
|---|---:|---:|---:|---:|---:|---:|
| Compact, fixed 65,536 | 152.05 | 128.58 | 139.34 | 4.224 | 30.32 | 6/6 |
| Compact, fixed 95,744 | 155.71 | 149.95 | 152.77 | 4.369 | 28.60 | 4/6 |
| Adaptive from 65,536 | 149.14 | 144.33 | 146.69 | 4.271 | 29.12 | 0/6 |
| Adaptive from 95,744 | 155.73 | 144.76 | 150.05 | 4.369 | 29.12 | 4/6 |
| Fixed 95,744 + column cost prior | 156.01 | 139.07 | 147.06 | 4.542 | 30.88 | 2/6 |
| Fixed 95,744 + shared tree | 155.62 | 139.64 | 147.20 | 4.524 | 30.73 | 2/6 |
| Splash | 174.77 | 191.94 | 182.95 | 4.728 | 25.84 | 0/6 |

All native runs used [three-row compact checkpoints](README.md#compact-checkpoints-packed-q4-and-draft-coverage). The fixed 95,744 run adds `BADGER_WIDE_SHORTLIST=1`. Adaptive runs add `BADGER_ADAPTIVE_SHORTLIST=1` to the corresponding fixed run. The cost and tree runs add the same settings as in the checkpoint comparison. All three prompt token sequences were identical with `--compact-agent` enabled and disabled in the Flash Next chat template, at 33, 38 and 36 tokens. These requests used no tools.

The adaptive mode starting from 65,536 chose the narrow range 138 times and expanded to 95,744 for 400 cycles. The larger starting prefix covered all 526 cycles without expansion. These prompts do not measure the larger multilingual ranges. In the fixed runs the wider list saved 18 cycles, from 544 to 526, in both series. The cost prior saved another 20 but made each cycle longer. The shared tree rescued 60 tokens at a cost of 48 forks. The fixed wider list remains opt-in because two of six responses changed.

## Compact checkpoints and packed expert weights

On 31 December 2026 the M5 Max with 128 GiB ran the same Jundot Flash Next Q4 checkpoint on native Badger and Splash 1.9.3. **Compact checkpoints from three rows reached 152.27 tokens/s. Splash reached 172.19 tokens/s.** In this series they spent almost the same time per cycle. Splash emitted more tokens per cycle. Both fell short of 200 tokens/s.

| Mode | Forward t/s | Reverse t/s | Pooled t/s | Tokens/cycle | ms/cycle | Text matches |
|---|---:|---:|---:|---:|---:|---:|
| Columns, compact from four rows | 149.31 | 151.12 | 150.21 | 4.224 | 28.12 | 6/6 |
| Packed, original reduction | 143.75 | 144.02 | 143.89 | 4.224 | 29.36 | 6/6 |
| Packed, split reduction | 135.35 | 136.48 | 135.91 | 4.046 | 29.77 | 2/6 |
| Full recurrent checkpoints | 137.23 | 138.03 | 137.63 | 4.224 | 30.69 | 6/6 |
| Compact from three rows | 152.04 | 152.51 | 152.27 | 4.224 | 27.74 | 6/6 |
| Three rows + router reuse | 149.50 | 150.10 | 149.80 | 4.224 | 28.20 | 6/6 |
| Add fused draft QKV | 147.19 | 149.70 | 148.44 | 4.224 | 28.46 | 6/6 |
| Add wider draft vocabulary | 150.60 | 153.30 | 151.94 | 4.369 | 28.75 | 4/6 |
| Wider vocabulary + column cost prior | 144.98 | 152.96 | 148.86 | 4.542 | 30.51 | 2/6 |
| Wider vocabulary + wide verification | 133.94 | 146.83 | 140.09 | 4.271 | 30.49 | 2/6 |
| Wider vocabulary + shared tree | 146.16 | 151.83 | 148.94 | 4.524 | 30.37 | 2/6 |
| Splash | 167.03 | 177.68 | 172.19 | 4.768 | 27.69 | 0/6 |

The [72 request records](../../docs/flash-packed-requests.jsonl) cover one forward and one reverse pass, with a separate server launch for each row and pass. Each launch ran an arithmetic warmup and the three coding prompts in [bench.py](bench.py) at 384 visible tokens per prompt. Rates divide 2,298 tokens after the first visible token of each request by total streaming seconds per mode. The comparison excludes startup, prompt processing and first-token latency. All modes used compact agent mode, no tools, greedy decoding, and no GPU tracing. Matching counts compare hashes of generated text with the first column control on the same prompt. No tests graded the generated programs. Output differences can affect acceptance. The two engines use their own precision and caching settings.

Use the [compact command](README.md#compact-checkpoints-packed-q4-and-draft-coverage) for the fifth row. Set `BADGER_COMPACT_THREE=0` for the first row and also turn off `BADGER_COMPACT_DELTA` for full checkpoints. The packed runs replace `BADGER_COLUMN_MOE` in the first row with `BADGER_PACKED_Q4`, with and without `BADGER_PACKED_EXACT`. The next three rows after compact add `BADGER_ROUTER_REUSE`, `BADGER_DRAFT_QKV` and `BADGER_WIDE_SHORTLIST` cumulatively. Each of the last three native rows adds one experiment to that wider configuration. The prior uses `BADGER_COLUMN_COST=1`. Wide verification uses `--wide-verify`. Shared tree uses `BADGER_DFLASH_TREE=1 BADGER_PRUNE_TREE=1 BADGER_SHARED_BRANCH=1 BADGER_DFLASH_TREE_ROWS=8 BADGER_DFLASH_OVERLAP=1`. Splash used `./badger serve flash-next --splash`.

### What changed

* Moving from full to three-row compact checkpoints improved pooled throughput by 10.6%. The last step from four to three rows gained 1.4% with the same 544 cycles and the same output hashes. These are two launches per mode. Small changes may reflect machine load.
* The wider shortlist saved 18 cycles compared with the same configuration using the shorter list. Expanding the tree rescued 60 tokens over 48 forks, but increased cycle time. Splash processed about 8.92 rows per cycle versus 5.46 for native compact. Splash accepted 1,819 of 3,817 proposals versus 1,758 of 2,424 for compact. A higher percentage accepted did not translate to higher throughput.
* Initial repacking made 33–38 token prefills take 1.33–1.43 s because the worker transposed entire layers back to row-major order. Direct packed prefill and the one-row column path brought mean first-token latency to 114 ms for both packed modes. Four-row compact with ordinary columns averaged 118 ms. The first prototype also changed prompt-tail arithmetic. The corrected exact mode matched all six responses.
* [Packed kernel tests](verify_packed.py) matched 576,000 MLX prefill values and 6,179,976 original-reduction FP16 values bit for bit. The split reduction's largest relative RMS error was 0.0093%. The [router test](verify_router_reuse.py) matched all 207,360 FP32 logits. Full-model tests covered long prefill, prefix replay, three-row checkpoints and Q8 and BF16 draft projections. The [M5 test](verify_m5.py) compares every projected shortlist row with the full head at widths three to sixteen.

### GPU profile by stage and verification width

The [eight traces](../../docs/flash-packed-stages.json) cover the second of two 64-token Python completions per worker with prefix reuse disabled. All generated the same 64 token IDs. The wall timings come from `profile_worker.py` in timeline mode, which preserves command batching. They include MLX scheduling. Stage mode records more frequent timestamps and bypasses direct Metal encoding to expose separate kernels. Its intervals cannot be added to the ordinary timeline.

| Mean stage interval in ms/cycle | Columns | Compact from three | Packed split | Compact + wider list |
|---|---:|---:|---:|---:|
| Expert gate and up | 5.98 | 5.87 | 7.53 | 6.35 |
| Expert down | 3.48 | 3.41 | 3.26 | 3.62 |
| Combine | 0.30 | 0.29 | 0.29 | 0.27 |
| Recurrent projections | 4.00 | 3.94 | 4.03 | 3.48 |
| Residual mixer | 3.63 | 3.54 | 3.43 | 3.54 |
| Other target quantized operations | 1.87 | 1.94 | 1.55 | 2.82 |
| Target head | 1.49 | 1.47 | 1.47 | 1.48 |
| Router and selection | 1.04 | 1.01 | 0.99 | 1.06 |
| Recurrent update | 0.87 | 0.82 | 0.82 | 0.84 |
| Recurrent replay | 0.43 | 0.73 | 0.44 | 0.45 |
| Draft head | 0.42 | 0.42 | 0.42 | 0.59 |

Columns and three-row compact each evaluated 101 rows in 22 cycles. The packed split run evaluated 98 in 22. Its isolated speedup did not carry over to a full model with 48 layers. The wider list evaluated 112 in 21. Comparing per-cycle means across different row counts mixes the effect of the kernel and the workload.

The compact timeline covered 24.64 of 25.65 ms with GPU intervals. The wider-list timeline covered 26.40 of 27.38 ms, with 0.61 ms uncovered before command submission and 0.37 ms after. Buffer coverage is the union of elapsed intervals. It does not show whether all GPU cores were busy.

With the wider list, median wall time rose from 22.49 ms at three rows to 33.12 ms at eight. On the separate stage trace, the sums of median expert intervals at those widths were 6.95 and 14.30 ms. Only five and seven cycles contributed respectively. The observed growth in expert work is much larger than the uncovered submission interval. Splash logged cached step estimates of 18.88 and 22.37 ms at the same widths. Those estimates come from its own calibration workload, so they are useful for comparing scheduling decisions but are not a matched kernel benchmark.

### Splash source comparison

The local checkout matched [incoai/splash at 0f6074d](https://github.com/incoai/splash/tree/0f6074d4fb75d46f692ba410fe993916ae7b6cec). Flash Next uses [ten routed experts out of 512](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/model/Qwen4Exp.hpp#L48-L84). Its [column kernel](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/metal/kernels/common/gguf_column_tile.h#L8-L32) assigns neighboring output columns to adjacent lanes. Its draft checks [recent token coverage](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/model/DFlashDraft.cpp#L115-L133) when choosing between [vocabulary ranges](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/model/QwenHybridLayout.hpp#L35-L38). Badger's optional adaptive vocabulary also offers a smaller 65,536-token starting prefix. Neither implementation restricts the target head in this comparison.

## Column-parallel experts and planned verification

On 31 December 2026 the M5 Max with 128 GiB ran Flash Next Q4 and DFlash2. **Column-parallel experts reached 142.05 tokens/s against 139.54 for direct Metal.** Both launch orders favored the new kernel. The 1.8% pooled gain is small compared with variation between launches. Splash 1.9.3 reached 192.93. None of the tested configurations reached 200 tokens/s pooled.

| Mode | First pass t/s | Reverse pass t/s | Pooled t/s | Tokens/cycle | ms/cycle | Cycles | Text matches |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct Metal | 146.76 | 132.99 | 139.54 | 4.224 | 30.27 | 544 | 6/6 |
| Column-parallel experts | 150.82 | 134.24 | 142.05 | 4.224 | 29.74 | 544 | 6/6 |
| Best-first tree | 134.93 | 125.68 | 130.14 | 4.089 | 31.42 | 562 | 0/6 |
| Tree with shared cache | 142.58 | 124.50 | 132.93 | 4.089 | 30.76 | 562 | 0/6 |
| Planned single path | 129.87 | 113.05 | 120.88 | 4.436 | 36.70 | 518 | 2/6 |
| Planned single path with tuning | 133.97 | 131.24 | 132.59 | 3.948 | 29.78 | 582 | 1/6 |
| All five switches | 127.19 | 114.06 | 120.27 | 3.798 | 31.58 | 605 | 1/6 |
| Splash | 191.03 | 194.87 | 192.93 | 4.758 | 24.66 | 483 | 0/6 |

The [48 HTTP records](../../docs/flash-planned-verify.jsonl) cover a forward and reverse pass in table order. Each server ran alone with stage tracing off. Each fresh launch received an arithmetic warmup and three coding prompts from `bench.py` (HTML, Swift and CSV) at 384 visible tokens each. Rates pool 2,298 tokens after the first over streaming time per mode. The warmup excludes one-time plan preparation from the table. The second pass slowed for every native mode. These measurements do not isolate background workload, temperature or GPU frequency. Programs were not graded.

The [example command](README.md#column-parallel-experts-and-planned-verification) enables the column kernel. Remove `BADGER_COLUMN_MOE` for the direct control. Tree and planned runs added `BADGER_DFLASH_OVERLAP=1` to that control. Both tree runs enabled the best-first selector and tree verification with the default eight-row ceiling. The shared run added `BADGER_SHARED_BRANCH=1`. Planned single path used `BADGER_GPU_PLAN=1`, with `BADGER_TUNE_ROWS=1` added in the tuning experiment. The combined mode added both of those flags and column-parallel experts to the shared tree. Splash used `./badger serve flash-next --splash`.

The column kernel preserved the control's output hashes and accepted 1,758 of 2,424 proposals. Verification averaged 26.86 ms per cycle versus 27.36 for direct Metal. At this acceptance, 200 tokens/s requires 21.12 ms for the entire cycle. The [synthetic test](verify_columns.py) matched all 2,332,935 FP16 activation, gate and residual values for widths two through sixteen.

The two best-first configurations matched each other exactly on all six requests but differed from the direct control. Each rescued 26 tokens in 68 fork cycles and still needed 18 more cycles than the control. The untuned single-path plan used up to eight rows every cycle. It needed fewer cycles but took longer to verify them. Tuning cut the cycle time and lost useful tokens per cycle. For scheduled and overlapping runs, work moves across the host draft/verify boundary, so compare total stream time rather than interpreting the host timer as pure GPU time. All new switches remain opt-in.

### Column kernel checks

On the [separate stage trace](../../docs/flash-column-stages.json) the two workers generated identical IDs on both 64-token Python completions. The warmed requests each ran 22 cycles over 101 rows. The gate/up, down and combine intervals summed to 9.43 ms per cycle for the direct control and 9.28 ms for columns. Routing took 0.95 and 0.99 ms respectively. Stage tracing uses the non-indirect fallback to label each operation. The HTTP runs above used indirect dispatch for columns. Do not infer end-to-end speed from the stage sums.

The model-backed comparisons also exercised cached replay and branch isolation across the 2,048-token sparse-attention threshold. The eight-row best-first verifier produced identical token IDs with separate caches, shared caches and shared caches with planned column execution. A separate 16-row isolated test reached all 16 rows and selected a sibling in three of seven cycles in each of two repeated requests.

## Limiting speculative expert work

On 31 December 2026 the M5 Max Q4 worker with DFlash2 verified 2.2% fewer rows and rejected 9.9% fewer proposals with the [expert budget](README.md#limiting-speculative-expert-work). It needed 24 more cycles. **Keep the budget off for speed.**

| Mode | Verified rows | Unused rows | Cycles | Target ms/cycle | Pooled tokens/s |
|---|---:|---:|---:|---:|---:|
| Direct Metal | 5,936 | 1,332 | 1,088 | 25.52 | 149.34 |
| Direct Metal with budget | 5,804 | 1,200 | 1,112 | 25.13 | 148.25 |

The [24 HTTP records](../../docs/flash-expert-budget.jsonl) use the single-path command with direct Metal enabled. Each fresh server received an arithmetic warmup and two rotations of the 384-token HTML, Swift and CSV requests in `bench.py`. Runs with the budget came first and last (147.98 and 148.52 tokens/s). The middle two control runs reached 149.15 and 149.53. Rates pool tokens after the first over streaming time. All 12 budgeted outputs matched the control hashes. The programs were not graded.

A separate stage trace of a 64-token Python completion produced identical token IDs. The warmed worker with the budget used 98 rows over 24 cycles versus 101 over 22. Each of the two expert stages therefore ran 1,152 times instead of 1,056. Fewer rows do not guarantee fewer dispatches. The synthetic aligned Q4 loads, alternative tile schedules and shared down-projection splits did not give a consistent enough advantage to ship.

## Recurrent projection and residual update

On 31 December 2026 the 128 GiB M5 Max ran Flash Next Q4 with DFlash2. The [fused recurrent projection](README.md#persistent-verification-and-draft-lookahead) removed 35 dispatches per cycle on average. It did not give a repeatable throughput improvement, so it remains opt-in.

| Mode | Launch rates in time order (tokens/s) | Pooled tokens/s | ms/cycle | Text matches |
|---|---|---:|---:|---:|
| Direct Metal | 145.08, 125.33, 138.13, 144.19 | 137.71 | 30.68 | 12/12 |
| Direct + recurrent | 146.03, 119.91, 141.99, 123.53 | 131.90 | 32.03 | 12/12 |
| Direct + recurrent + mixer | 146.53, 144.57, 132.40, 125.55 | 136.71 | 30.90 | 12/12 |
| Direct + mixer | 109.06, 125.88 | 116.87 | 36.15 | 6/6 |
| Splash | 186.66, 188.66 | 187.66 | 25.20 | 1/6 |

The [48 requests](../../docs/flash-recurrent-requests.jsonl) used the [single-path command](README.md#persistent-verification-and-draft-lookahead) with `BADGER_DIRECT_METAL=1`, toggling `BADGER_FUSE_RECURRENT` and `BADGER_FUSE_MIX`. Splash used `./badger serve flash-next --splash`. Each server ran alone with stage tracing disabled, an arithmetic warmup and three 384-token coding requests from `bench.py`. The first group ran direct, recurrent, both and Splash, then reversed order. The second ran mixer, both, direct and recurrent, then reversed order. Rates pool tokens after the first over stream time. Each Badger launch accepted 879 of 1,212 proposals in 272 cycles. All matched the first direct launch by text hash. Splash often generated different text. No programs were graded. Large swings between launches limit comparisons across groups and with earlier runs.

The [GPU stage trace](../../docs/flash-recurrent-inject.json) compares the second of two identical 64-token Python requests on each worker with direct Metal enabled and prefix reuse off. Both workers generated the same IDs in 22 cycles over 101 verification rows. With one dispatch per traced buffer, the count fell from 30,602 to 29,832. The 770 fused projections reduced separate residual updates from 1,034 to 264. Residual updates fell from 0.175 to 0.037 ms per cycle. Recurrent projections including the fused operation rose from 3.960 to 4.040 ms. Total GPU coverage moved from 27.33 to 27.31 ms per cycle. Stage tracing changes submission timing, so these intervals should only be compared within the trace experiment.

The [kernel check](verify_recurrent_inject.py) compared 2,723,840 FP16 values bit for bit across three to sixteen rows, with both the four-column gate and the packed 324-column mixer output. All matched.

## GPU stages and verification

On 31 December 2026 the M5 Max with 128 GiB ran Flash Next Q4 with DFlash2. **Direct Metal reached 100.82 tokens/s against Splash 1.9.3 at 129.78.** None of the new modes beat direct Metal. They remain disabled by default.

### End-to-end coding throughput

| Mode | First pass t/s | Reverse pass t/s | Pooled t/s | Tokens/cycle | ms/cycle | Cycles | Text matches |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single path | 107.98 | 91.03 | 98.78 | 4.224 | 42.76 | 544 | reference |
| Direct Metal | 110.02 | 93.04 | 100.82 | 4.224 | 41.90 | 544 | 6/6 |
| Persistent Metal | 96.52 | 93.76 | 95.12 | 4.224 | 44.41 | 544 | 6/6 |
| Persistent with density | 45.23 | 50.70 | 47.81 | 4.303 | 90.01 | 534 | 2/6 |
| Draft lookahead | 91.26 | 92.77 | 92.01 | 4.209 | 45.74 | 546 | 6/6 |
| Pruned tree | 88.40 | 91.00 | 89.68 | 4.369 | 48.72 | 526 | 2/6 |
| Pruned tree with all three changes | 45.89 | 50.48 | 48.07 | 4.256 | 88.52 | 540 | 0/6 |
| Splash | 129.81 | 129.75 | 129.78 | 4.671 | 35.99 | 492 | 0/6 |

The [48 HTTP records](../../docs/flash-gpu-pipeline.jsonl) include text hashes, timings, lookahead decisions and acceptance counts. Every launch ran alone with GPU tracing off. The first pass followed table order. The second reversed the entire sequence. Each fresh server received an arithmetic warmup and the HTML, Swift and CSV prompts in `bench.py` capped at 384 visible tokens. Pooled rates use 2,298 tokens after first streamed tokens per configuration. Text matches compare with the first single-path launch. All Badger configurations repeated their own text on all three requests. We did not grade the programs. Background load varied, so small differences are uncertain.

Use the [single-path control](README.md#persistent-verification-and-draft-lookahead) and the documented switches for each setting. Direct Metal uses `BADGER_DIRECT_METAL=1`. Persistent enables it automatically. Both tree modes used pruning, overlap and a 16-row ceiling. The combined mode added persistent bindings, density and lookahead. Splash used `./badger serve flash-next --splash`.

Lookahead changed six primary paths across the two single-path launches. The target accepted 1,756 of 2,430 proposals versus 1,758 of 2,424 without lookahead. Density saved ten cycles but more than doubled cycle time. Direct Metal spent 36.91 ms per cycle in target verification including host submission and waits. At 4.224 tokens per cycle, matching Splash would require a whole cycle of 32.55 ms. Reaching 200 tokens/s would require 21.12 ms.

### Worker GPU traces

The [stage and timeline summaries](../../docs/flash-gpu-stages.json) use the [profiling tools](README.md#profiling-gpu-stages-on-flash-next-q4) on a different workload, a 64-token Python completion. Each mode ran twice on a freshly loaded worker with prefix reuse disabled. Measurements use the second request. The baseline, timeline and persistent runs all generated identical IDs in 22 rounds over 101 target rows. Density generated different IDs over 18 rounds and 100 rows.

| Baseline stage | Mean GPU interval per cycle in ms |
|---|---:|
| Expert gate and up | 6.28 |
| Recurrent projections | 4.13 |
| Expert down and combine | 3.71 |
| Residual mixers | 3.48 |
| Other quantized projections | 1.91 |
| Target vocabulary head | 1.55 |
| Routing and selection | 0.98 |
| Recurrent update | 0.81 |
| Attention projections | 0.71 |
| Normalization | 0.55 |
| Recurrent replay | 0.41 |
| Attention operations | 0.19 |
| Draft phase, all stages | 3.09 |

The table lists selected target stages and the full draft phase. Attribution uses named kernels, known matrix shapes and the host draft boundary. General MLX operations are grouped separately when their purpose cannot be identified. Stage mode separates primitives, raising wall time to 47.27 ms per cycle. Its summed GPU intervals can overlap across streams. The table cannot be subtracted from HTTP wall time or used to infer physical memory bandwidth.

At five rows, median gate/up time rose from 6.72 to 22.53 ms under density. Down and combine took 3.98 ms originally. Density took 20.69 ms for down and another 0.43 ms for combine. The slowdown appeared at every observed width from three through eight. These are small samples with different generated paths, including five baseline and two density rounds at width five.

| Normal batching | Command buffers | Wall ms/cycle | GPU coverage ms | Gap before submission ms | Gap after submission ms |
|---|---:|---:|---:|---:|---:|
| Baseline | 3,115 | 31.81 | 27.06 | 3.27 | 1.48 |
| Persistent direct Metal | 2,250 | 28.18 | 26.29 | 1.20 | 0.69 |

Coverage measures the union of this worker's GPU command-buffer intervals. The uncovered time includes work by the host and potentially other GPU clients. These two short timelines compare persistent direct Metal with ordinary MLX batching. They do not isolate the effect of scratch reuse alone. The longer coding runs above include a separate direct Metal control.

## Tree pruning

On 31 December 2026, pruning increased 16-row tree throughput by **32.7%**, from 63.79 to 84.64 tokens/s on the M5 Max with 128 GiB. Single-path Badger remained faster at 96.86 tokens/s. Splash 1.9.3 reached 119.90 tokens/s. Pruning is opt-in because changing verification shapes also changed generated text.

| Configuration | Pass 1 tokens/s | Pass 2 tokens/s | Pooled tokens/s | Cycles | Stream ms/cycle | Accepted / proposed |
|---|---:|---:|---:|---:|---:|---:|
| Single path | 108.42 | 87.53 | 96.86 | 544 | 43.61 | 1758 / 2424 |
| Tree up to 16 rows | 64.76 | 62.85 | 63.79 | 500 | 72.04 | 1800 / 3954 |
| Tree with pruning | 89.14 | 80.57 | 84.64 | 526 | 51.62 | 1774 / 2530 |
| Splash | 123.51 | 116.50 | 119.90 | 490 | 39.11 | 1812 / 3443 |

The [24 HTTP request records](../../docs/flash-prune.jsonl) include output hashes and timings. Pass one followed table order and pass two reversed it. Each fresh server ran alone with an arithmetic warmup followed by one rotation of the HTML, Swift and CSV prompts in `bench.py`. Each request streamed 384 visible tokens. Pooled throughput uses 2,298 tokens after first tokens across both passes. Other applications were active and rates varied between launches. These are throughput and replay checks without program grading.

All Badger runs used Flash Next Q4, DFlash2, automatic depth, paired experts, M5 heads, Q8 draft, draft shortlist and compact checkpoints. Both tree runs used overlap and a 16-row budget. To reproduce the pruned run add `BADGER_PRUNE_TREE=1 BADGER_DFLASH_TREE_ROWS=16` to the [branching command](README.md#experimental-branching-and-overlap). Splash used `./badger serve flash-next --splash`.

Pruning reduced the number of fork cycles from 290 to 42 and the maximum width from 16 to 11. Counting the anchor per cycle, the target processed 3,056 rows instead of 4,454, a 31.4% reduction. It accepted 26 fewer proposals and needed 26 more cycles. All three Badger modes repeated their own results exactly. Only CSV matched between the two tree modes. The `matches` field compares each response with the first single-path response for its task.

The scheduler estimates the extra emitted tokens from each prefix of the alternative paths. It compares estimated tokens per millisecond against the primary path alone. The cost estimate adds 0.75 times the fitted per-row cost for opening a tree and 0.5 times that cost for every row above eight. These are heuristics. Accepted tokens still require full ten-expert target verification.

A separate down-projection prototype shared Q4 weights across adjacent tokens while preserving score order. It matched all 8,355,840 FP16 outputs in the synthetic comparison but slowed all nine timed combinations of 4, 5 and 8 rows and pools of 10, 25 and 80 experts. It was excluded from the worker.

## Paired gate/up and narrower down projections

On 31 December 2026 the M5 Max with 128 GiB ran Flash Next Q4 with DFlash2. **The single-path control was fastest among the Badger configurations in both passes.** Both [new switches](README.md#profiling-and-tuning-paired-q4-experts) remain off. The test used all ten experts and strict verification.

| Configuration | Pass 1 tokens/s | Pass 2 tokens/s | Pooled tokens/s | Cycles | Mean verify ms |
|---|---:|---:|---:|---:|---:|
| Single-path control | 98.36 | 139.71 | 115.44 | 544 | 32.71 |
| Balanced paired rows | 92.96 | 138.04 | 111.10 | 544 | 34.05 |
| Four-feature down tiles | 84.05 | 135.01 | 103.60 | 544 | 36.48 |
| Both | 76.54 | 122.00 | 94.07 | 544 | 40.41 |
| Splash 1.9.3 | 108.17 | 165.60 | 130.86 | 496 | unavailable |

The [30 HTTP requests](../../docs/flash-expert-tiles.jsonl) used one arithmetic warmup per server followed by HTML, Swift and CSV coding prompts with 384 visible tokens each. The control used compact checkpoints, automatic depth, paired experts, M5 heads, Q8 draft and shortlist. The first pass followed table order. The second reversed Badger launch order and again ended with Splash. Only one server ran at a time. Pooled rates divide 2,298 tokens after the first streamed tokens by total streaming time. Background load varied significantly. The timings establish no consistent advantage for either switch.

All 18 experimental responses matched the control text hashes and cycle counts. Splash produced different text. We did not grade program correctness. In the faster pass the control needed 272 cycles versus Splash's 246. Badger spent 27.36 ms per cycle on verification alone, including host work and waiting. At the same 4.22 tokens per round, matching 165.60 tokens/s would require 25.51 ms for the whole cycle. Reaching 200 would require 21.12 ms.

### Isolated GPU measurements

Each value is the mean of two per-launch medians in microseconds per synthetic layer. The [Metal command-buffer timings](../../docs/flash-expert-gpu.csv) use eight weight banks and five shared routed experts per token. At 16 rows only the gate/up layout changes, so the final two columns there measure run-to-run variation.

| Rows | Gate/up base | Gate/up balanced | Down base | Down with narrow tiles enabled |
|---:|---:|---:|---:|---:|
| 4 | 111.82 | 126.77 | 63.85 | 59.73 |
| 6 | 167.78 | 138.91 | 85.55 | 82.94 |
| 8 | 175.16 | 220.67 | 110.71 | 108.58 |
| 16 | 311.78 | 314.25 | 205.96 | 207.61 |

The narrow down kernel saved a few microseconds here. Separate MLX tests with five tokens and expert pools of 10, 25 and 80 took 79–83 µs with narrow tiles versus 66–68 µs with the original tiles. The synthetic improvement did not carry through to the full worker. The kernel checks across one to sixteen rows matched 23,679,232 gate and activation values across four modes and 8,355,840 down outputs bit for bit.

## M5 verification experiments

On 31 December 2026, Splash 1.9.3 reached **128.68 tokens/s** and the fastest native Flash Next Q4 configuration reached **99.82 tokens/s**. The [new paths](README.md#experimental-m5-verification) remain experimental and disabled by default.

The M5 Max with 128 GiB ran one server at a time in the order below. Each received an arithmetic warmup and one rotation of the HTML, Swift and CSV coding tasks in `bench.py` with 384 visible tokens each. Throughput pools 1,149 tokens after first tokens. Cycle time divides the same streamed interval by all reported cycles, so it approximates wall time per round. Other applications were active and both engines ran slower than in the earlier direct Metal comparison. One rotation cannot establish a stable speedup.

| Mode | Tokens/s | ms/cycle | Cycles | Accepted / proposed | Text matches |
|---|---:|---:|---:|---:|---:|
| Single path | 99.82 | 42.32 | 272 | 879 / 1212 | reference |
| Split Q8 head | 84.98 | 49.71 | 272 | 879 / 1212 | 3/3 |
| Chained M5 experts with indirect dispatch | 58.24 | 70.97 | 278 | 874 / 1268 | 0/3 |
| Hardware calibration | 86.93 | 49.14 | 269 | 882 / 1243 | 0/3 |
| 16-row tree with overlap | 60.01 | 76.59 | 250 | 900 / 1977 | reference |
| Tree with deferred cache updates | 65.16 | 70.53 | 250 | 900 / 1977 | 3/3 |
| Tree with grouped forks and all experiments | 47.34 | 91.24 | 266 | 885 / 1868 | 0/3 |
| Splash | 128.68 | 36.59 | 244 | 906 / 1729 | 0/3 |

The [24 request records](../../docs/flash-six.jsonl) compare visible text hashes against the single path for split, chain, calibration and Splash, and against the 16-row tree for deferred and combined runs. No program correctness grading was performed. Tree proposals include unused alternatives, so acceptance fractions alone can mislead.

Splash streamed 4.71 tokens per cycle compared with 4.22 for the single path. The 16-row tree reached 4.60 but spent much longer verifying each block. The single path already spent about 37 ms per round inside target verification. At its observed acceptance, the entire cycle would need to fit in 21.1 ms to reach 200 tokens/s. Eliminating the roughly 4.5 ms draft time alone would leave most of the gap.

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
