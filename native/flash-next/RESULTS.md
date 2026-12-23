# Flash Next benchmark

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
