# Optimizing the next Badger model

Choose the task first. The best measured DeepSeek V4.1 profile for **short VS Code tasks** completed the median warm chat in **45.37 s**. A larger expert cache raised file generation from **18.94 to 20.34 t/s** but increased the median chat to **61.80 s**. Use time to a working file for an editor, first visible text for interactive answers and sustained decode for long generation. Keep correctness and peak memory as acceptance criteria in all three cases.

Start with the [benchmark template](benchmark-template.md). See the [independent sources and local audit](optimization-validation.md) for the limits of these comparisons. The [architecture guide](../architecture.md) explains how requests move through Badger. The [loader guide](architecture.md) covers tensor layout. The [automatic optimizer](automatic-optimization.md) documents the switches and fallbacks. Results below are local observations on the 128 GiB M5 Max. Recheck the thresholds on the next checkpoint.

## Add a model with Codex

Open the Badger Inference repository root in Codex, where `./badger`, `AGENTS.md` and `./test` live. Give Codex the exact publisher and checkpoint, your hardware, a memory target, and a task whose correctness you can check. Replace the bracketed fields in this request.

> Add support for [publisher/checkpoint or local directory] to Badger on [chip, unified memory] with a [GB] process target. My priority is [workload and latency goal]. Read AGENTS.md, architecture.md and docs/optimization-playbook.md. Inspect the checkpoint configuration, tokenizer, chat template and tensor headers. Check for an existing adapter first. Use the publisher-qualified model ID. Keep inference independent of oMLX and reuse local weights where available. Tell me the disk requirement before downloading missing weights.
>
> If an adapter is missing, implement the smallest correct reference path and tests before optimizing. Check token IDs, stop conditions, tool calls and cache rollback. Profile prefill, decode, GPU waits and SSD reads. Change one bottleneck at a time. Keep approximations opt-in. Run ./test and compare cold and warm trials one engine at a time using the same prompt and verifier. Record timings, memory, correctness, failures and the exact launch command. Document limitations and distinguish simulated checks from real hardware runs.

Start with these read-only checks for weights already on disk. Set `MODEL` to the checkpoint directory. The inspection or dry run may reject a new architecture. Keep the diagnostic for the adapter work.

```sh
./badger list
./badger inspect "$MODEL"
./badger auto-add "$MODEL" --ram-gb 95 --dry-run
```

If the adapter matches, repeat the last command without `--dry-run` to register an unconfigured model. Use its reported alias for `./badger verify ALIAS` and `./badger plan ALIAS`. Header checks alone cannot establish correct generation. For unfamiliar architectures, check the reference implementation and weight layout before reusing any kernel. Codex needs the weights and compatible hardware to measure real inference. A new model may require its own loader, attention implementation or Metal kernels.

## Which optimizations apply

| Workload | What Badger does | What to measure |
|---|---|---|
| Flash Next Q4 on M5 | Swift schedules target verification. Metal groups rows using the same experts, shares packed weight reads and fuses residual updates. DFlash2 proposes several tokens and the target checks them together. | Compare [normal and fast](flash-presets.md) with full expert counts. Track committed tokens per round, draft time and target verification time. |
| Flash Next embedding tables | Read selected n-gram rows from mapped shards. With zero preloaded shards the OS can still cache recently accessed pages. This is separate from paging routed experts. | Compare first-token time, page faults and peak memory after a cold start and a repeat. |
| Qwen Coder Next | The [Swift worker](../native/README.md) uses fused Metal decoding for supported resident weights. Prompt lookup can propose spans already present during edits. | Compare identical edits with lookup off and on. Include the cost of rejected spans. |
| DeepSeek V4.1 | [Standalone DSpark](standalone-dspark.md) drafts from target hidden states. Badger keeps expert slots in RAM, streams misses from SSD and restores state after rejected proposals. | Track bytes per token, misses and replay time. Predictive prefetch slowed the recorded trials and stays opt-in. |
| Repeated tool turns | Compatible workers reuse matching prompt state. Flash Next can retain recurrent checkpoints. Compact Agent guidance reduces unnecessary narration and repeat calls. | Compare exact repeats and changed suffixes. Count tool calls and retries, then verify the finished files. |

A speedup in one row does not establish a gain on another architecture. For new ports, keep the same acceptance checks and use the [coding suite](agent-suite.md) to detect regressions outside the tuning task.

## Pick the first experiment

| What the trace shows | Next paired test | Evidence to keep |
|---|---|---|
| No request reaches Badger | Check endpoint, alias, readiness, input budget including tools and output reserve. Compare Ask with Agent | [Client diagnostics](vscode.md#troubleshooting), provider limits and first accepted request |
| Long pause before token one | Same prompt, changed suffix, changed header, then repeat after idle | Exact common IDs, restored IDs, snapshot time, fresh prefill, pressure and retries |
| Fast worker, slow file | Record every call and actual tool result. Hold prompt and permissions constant | File-ready time, final turn, output size, approvals, invalid calls and retries |
| Slow generation with many expert misses | Equal-size cache with and without retention, then vary capacity | Logical bytes per output token, misses by layer, wasted predictions and measured read time |
| Slow generation with mostly hits | Replay the same routes using wide slots and a compact gather. Test the resident kernel separately | First wait for route IDs, GPU execution, synchronization and whole-step time |
| Slower at long context only | Fix the output length. Sweep context length with identical suffixes, then test sparse traversal or staged reads | Attention time, KV size, mapped embedding reads and draft initialization |
| Draft acceptance looks high but speed is flat | Target only, then increasing depth on identical tasks | Committed tokens per round, verify, repair, extra misses and total time |
| Higher throughput changes answers | Replay the first differing block against the reference, including state after rollback | Scores, chosen IDs, stop reason, tools and functional tests |

## Size the working set

1. Identify the exact publisher, folder, revision, tokenizer, template and model family with `./badger list --by-size` and `./badger inspect "$MODEL"`. Check every projection's packing, group size, scale and bias layout, dimensions and expert axis in the index and shard headers. Record weight precision separately from activation and accumulation precision. [Alias conventions](configuration.md#model-naming-and-provenance) distinguish `NexVeridian-Qwen3-Coder-Next-8bit` from the similarly named LM Studio download. Local conversions use `OBadger-…-4bit` and retain their source metadata.
2. Classify bytes once. Split resident base, routed rows, mapped history or embedding tables, optional draft head and unused components. Use decimal GB for `--ram-gb` and bytes for calculations. A GiB is 1,073,741,824 bytes. A mapped file can still cause page faults and occupy physical memory.
3. Reserve context state, temporary projections, staging, snapshot copies, draft state and OS headroom before buying slots. For plain FP16 KV, a first estimate is `4 × KV heads × head dimension × attention layers × total positions` bytes per sequence. Use the adapter's own accounting for compression, recurrent layers and sliding windows. Measure peak memory during wide prefill, cache growth, shrink and tool follow-up as well as steady decode.
4. Compare [placement](../badger_inference/planning.py) with [implementation selection](../badger_inference/optimization.py). `--mode auto` decides residency. `--optimize auto` selects eligible implementations. Confirm the chosen path in startup logs. A smaller test budget can exercise hybrid on a model that fits. Keep this separate from a normal resident comparison.
5. If the layout is unknown, start with [porting a checkpoint](../architecture.md#4-port-a-checkpoint-in-stages). Automatic onboarding recognizes registered adapters. A new tensor format, routing rule, history state or tool grammar needs implementation and reference tests. The [Q4 estimate](automatic-optimization.md#before-choosing-a-larger-q4-checkpoint) changes a size calculation only.

### Estimate the cost of a miss

Sum the bytes of one expert's gate, up and down rows, including scales and other packing metadata. Multiply each bank's row size by its routed count and sum across layers for one ordinary cold token. During speculative verification, deduplicate only inside the same bank. Divide actual demand misses across the whole decode by **committed output tokens over the same interval**. Include wasted prefetch separately.

| Example | Calculation | Consequence |
|---|---|---|
| DeepSeek V4.1 cold scalar step | 40 × 6 × 18,800,640 bytes | 4.512 GB logical expert payload before reuse |
| DeepSeek expanded warm file phase | 16.71 misses/token × 18,800,640 bytes × 20 t/s | About 6.28 GB/s of useful logical demand at the target rate |
| Muse cold scalar step | 62 × 8 × 15 MiB | 7.80 GB logical expert payload |
| Muse alternating tasks | 54.2 misses/token × 15 MiB × 20 t/s | About 17.05 GB/s before unused predictions |

These numbers describe missing rows. OS cache hits, duplicate reads, overlap and page granularity change actual device traffic. Compare with device counters over the same period. A fast `plan --probe-io` sample can come from cached pages. For variable row sizes, sum bytes by layer instead of multiplying a global average. If the required traffic is excessive, first reduce misses or increase verified tokens per read.

## Profile from the outside in

**Pass 1 — time a real turn.** Use one loaded engine and one client. Mark user submission, each attempt, first token, first visible text, last token, successful file result and final turn. Count a disconnected attempt even when it emits nothing. Distinguish a file tool's buffered JSON from visible text. Keep a second clock for permissions. See the [174.7 s DeepSeek trace](deepseek-glm.md#why-a-23-ts-file-call-took-nearly-three-minutes).

**Pass 2 — attribute the delay.** Use `BADGER_PROFILE=1` where supported. Log prompt rendering, tokenization, prefix match, actual restore, suffix prefill, time to first token and decode. Inside a step mark the first dependency on router IDs, cache lookup, eviction, reads, copies, expert projections, attention, draft, target verification and repair. Attach a request and block number. Use monotonic time within a process and corresponding request events to align processes. Keep wall time around the full step. Several component intervals can overlap.

**Pass 3 — isolate one cause.** Fix weights, token IDs, cache occupancy, routes, shapes and stream boundaries. Replay a representative layer or block. Compare one change in both orders. With lazy MLX execution a host timer around graph construction sees submission work. Reading IDs may pay for all preceding GPU work. In a diagnostic build, materialize inputs before the timed region and force outputs at its end. Record both submission and completion. Use a Metal System Trace for GPU gaps and a CPU sample for blocking reads or host overhead when available. Remove extra barriers for the final comparison.

**Pass 4 — retest end to end.** A faster microbenchmark earns a full generation test. A faster generation earns an Agent test. Repeat the baseline after the candidate to expose thermal changes, memory pressure or warmer file pages. Keep the trace and the uninstrumented result separate. [The template](benchmark-template.md#recompute-the-deepseek-comparison) includes a check of the published numbers.

### Reuse the existing profilers

Run offline weight tests with the serving process stopped. For live tests, send requests to the one running server. Use the linked commands for the matching family and keep their original token and warmup definitions.

| Question | Tool or procedure | What to inspect |
|---|---|---|
| Is the Swift loop blocked on GPU work? | Run `./bench --profile --fp16 --tokens 40 --repeats 3 --tune-metal` from `native/` as in the [resident guide](../native/README.md) | Compare scheduling depths, graph time, asynchronous submission, ID reads and the final drain against asynchronous Python |
| Which part of speculation is expensive? | [DFlash profiling](../native/dflash/README.md#profiling-long-agent-prompts) and [Flash Next profile summary](../native/flash-next/README.md#profiling-the-worker) | Proposal width, acceptance histogram, time per verification and rejected-prefix repair |
| Did prompt batching change the prediction? | [DeepSeek prefill replay](deepseek-glm.md#repeat-the-prompt-checks) and [Muse paired verification](../native/muse/PAGING.md#controls-and-verification) | Same input IDs, final logits, state tensors, offsets, read counts and peak allocation |
| Does a kernel help on fixed routes? | [DeepSeek fixed-input comparison](deepseek-glm.md#measuring-metal-decode-with-the-same-inputs) using [the decode profiler](../examples/benchmark_deepseek_decode.py) | Compare prediction digests and whole-step time. Synchronization time can be nested in bank time |
| Does lookup help beyond edits? | [Edit replay](deepseek-glm.md#repeat-the-edit-comparison), [DSpark on new code](deepseek-glm.md#repeat-a-live-comparison) and [Muse rotation](muse-spark.md#reproduce-on-any-configured-text-alias) | Same output length and quality, accepted proposals per call, time after first token and total time |
| Did the client benefit? | [Stream client](../examples/benchmark_stream.py) followed by the [real editor procedure](benchmark-template.md#exercise-the-actual-editor) | Record the first visible chunk and the actual file tool success independently |

## Choose the implementation

### Resident experts and Metal kernels

- Start with asynchronous MLX using the same precision and scheduler. Compare one-token decode with the actual verification widths. Measure gate/up, down, shared experts, routing, attention and vocabulary projection separately. Move code to Swift, C or Metal when the trace identifies work that can be removed or overlapped.
- Fuse only compatible shapes. Reuse activation loads across neighboring output rows, group repeated experts across proposals and avoid materializing a full dequantized bank. Test odd tile tails, alignment, duplicate IDs and tied scores. A small projection can be slower if grouping or extra reductions cost more than the saved reads.
- Test the true critical path. The V4.1 top-six selection kernel took about 3 μs in isolation. An equivalent SIMD router produced no measurable whole-run improvement. The host wait also included earlier GPU work. [Routing and verification evidence](../architecture.md#dspark-for-newly-generated-code).
- For long attention, compare split reductions and traversal of the model's own sparse blocks. Preserve masks, window boundaries, causal order and clipped blocks. Introducing a sparser attention policy changes the model. For mapped embeddings, compute the exact n-gram IDs and gather packed rows while independent GPU work runs. Limit queued work and synchronize before consuming dependent results.

### Offloaded experts and native reads

- Keep a global expert ID to local slot mapping per bank. Deduplicate demand IDs, pin all live consumers, select victims, then read all projections and scales. Publish a slot only after every read succeeds. Reconstruct original route order, duplicates and weights. If demand exceeds capacity, finish a smaller group before recycling slots. Exercise slot zero, partial reads, cancellation and resize.
- Measure hit rate by layer and by phase. Compare uniform capacity with a fixed total redistributed over layers. For unequal row sizes budget bytes. Decay popularity when tasks change. Preserve frequent decode rows across suffix prefill only if unrelated held-out tasks remain healthy. Keep predicted reads bounded, separate and discardable. Only the model router can select an expert.
- Try sorted positional reads, then the [native reader](../native/muse/rows.c). Use disjoint buffers. During reads, run shared and already-resident projections or the previous layer's remaining work. Drain readers and GPU consumers on success, cancellation and error before reuse. A faster reader alone can leave the GPU idle on the same dependency.
- Compare [double-buffered suffix staging](../badger_inference/adapters/deepseek_prompt.py) with [decode overlap](../badger_inference/adapters/deepseek_overlap.py) independently. Measure slot retention, time to first token, decode and peak allocation. For warm V4.1 suffixes, the same 7,735 reads took 27.29 s of prefill before staging and 17.11 s after. The final logits and slot assignments matched.
- Grow after the prompt only with measured headroom. Shrink before wide prompts. Confirm released allocations and discard stale views. Reject a growth policy if peak memory exceeds budget or the reference scores drift. The V4.1 trial at 104 slots per layer averaged over the tower peaked at **110.77 GB** against 110 GB. The revised 100-slot average peaked at **107.76 GB** on the controlled cold prompt.

### Prefix state and speculative decoding

Treat prompt reuse, expert residency and proposal acceptance as three independent measurements. A new chat can reuse a system prefix. A warm model can miss every saved boundary. Record matching IDs, restored position and the uncached suffix. Save only complete states. Match IDs after rendering the actual message template and tools. Never replay a response or action to manufacture a hit.

| Model | State that must agree at the committed position | Failure test |
|---|---|---|
| Qwen3-Coder-Next | Full attention offsets, convolution window and recurrent matrices | Reject part of a block, branch at a saved boundary, then change one earlier ID. Compare with [fresh inference](../examples/verify_recurrent.py) |
| Flash Next | KV, sparse index, recurrence, convolution, n-gram history, last target feature and draft offset `n−1` for an aligned nonempty target prefix of length `n` | Cancel mid-generation and branch. Check [prefix replay](../native/flash-next/check_prefix.py) and clipped sparse blocks |
| Muse Spark | Every layer's KV tensors and offsets, plus unchanged route and row order | Compare sequential and staged long prompts. Confirm the first tile advanced attention once |
| DeepSeek V4.1 | Compressed attention, compressor tails, Engram history and complete offsets. Rebuild per-request draft history at the correct absolute position | Force a rejection, a short tool suffix, a prefix mismatch and a failed restore. Fall back to a clean state if invalid |

Use ordinary greedy decoding as the reference. For edits try verified prompt lookup, and for new code test a compatible draft model or native MTP head. Cap proposals by confidence, available context and output room. Verify with the target's real routing and causal masks. Commit only the matching prefix and the target correction when appropriate. Restore all dependent state on rejection. Test zero accepted, all accepted, mid-block stop, output limit and cancellation. Pattern continuation on sequences is a separate [specialized workload](../native/Q8-pattern.md).

Log proposed, accepted and emitted tokens separately. The useful rate is `total emitted tokens / total elapsed seconds` for the same measured rounds. Include corrections in emitted tokens. A depth that increases acceptance can still lose through larger route unions, extra reads, expensive rollback or less memory for experts. Compare fixed depths before trying an adaptive policy. Keep any path that relaxes the target's acceptance rule in its own quality category.

## What transferred between models

### Qwen3-Coder-Next

- **Resident NexVeridian Q8.** Start with the [Swift scheduler profile](../native/README.md). Separate graph construction, asynchronous submission, ID reads and final drain. Depths 1, 2 and 4 converged near 91 t/s in the early profile. FP16 compute and larger command buffers changed the wait. In a later [nine-stream test](../native/Badger-vs-oMLX.md) fused Swift measured 105.12 versus 72.28 visible t/s for oMLX, but first text took 129 versus 62 ms. Templates and cache histories differed. The data cannot isolate a language effect.
- **Q8 with DFlash.** A separate draft model, split attention reductions, a four-row down projection and compiled recurrent repair reduced verification work. Reuse evaluated intermediates across rejected prefixes. With a 0.60 draft cutoff, three warm VS Code runs had a 151.48 t/s worker median. Pooling the cold and warm runs gave 149.51. These [generation tests](../native/dflash/README.md#q8-expert-and-recurrent-verification-update) did not execute the apps. A [separate file-writing comparison](../native/Agent-Q8.md) measured 29 versus 46 seconds median with compact guidance and shorter outputs. Keep these two claims separate.
- **Hybrid Q4.** Forcing the local 44.84 GB conversion into a 24 GB budget exposed the cost of wide slot gathers. After compacting the selected rows, two optimized series measured 21.34 and 27.80 visible t/s versus 10.28 with optimization off. Five short responses per series reused prompts. Use the [Q4 measurements](automatic-optimization.md#five-streamed-requests-with-a-24-gb-target) and [raw rows](automatic-q4.csv) to design a test on novel prompts.

### Qwen3.8 Flash Next

The Jundot oQ4e checkpoint keeps expert banks resident and maps 32 GB of history embeddings. The [strict follow-up](../native/flash-next/RESULTS.md#strict-verification-follow-up-on-24-december) tested paired shared Q8 loads, sparse KV traversal, adaptive MTP depth 2–4 and asynchronous scheduling during embedding work. All 2,496 IDs matched in each comparison. Six short streams pooled 122.02 t/s before, 122.64 with the revised fixed depth and 120.46 adaptive. One long sample per build improved from 80.66 to 91.88 and 94.78. Retain fixed depth as the short-task control. One strict four-call Agent task spent 82.2% of round time verifying proposals.

The [experimental fast path](../native/flash-next/RESULTS.md#earlier-flash-next-throughput-on-24-december-2026) used five of ten experts and allowed a 1.5-logit tolerance. Output changed on all three prompts. It pooled 150.53 visible t/s over 27 short streams with 12 reaching 150. Two editor tasks pooled 126.58 worker t/s. Never use the fast result as a strict-equivalence baseline.


### Muse Spark Open

The staccs 260.26 GB conversion at 100 GB tested frequency decay, recent route traces, bounded prefetch, paired Q2 projections, the native reader and six verified draft tokens. For long prompts, run the next layer's first attention tile as soon as its input is ready. Use its actual routes to stage reads during the prior layer's remaining work. On a 9,731-token replay the same 12,413 logical reads saved 15.5% in one order and 2.2% in reverse. A shorter trial lost time. See [thresholds and cache policy](../native/muse/PAGING.md#what-changed).

Across nine mixed coding requests the [paired build comparison](../native/muse/PAGING.md) improved visible decode from 5.76 to 6.29 t/s. Six warm repetitive edits reached 25.90 t/s. Fresh VS Code Ask trials tied at 65 s. A change to rejection rules that altered HTML was dropped. For file tasks test [explicit file lists](muse-spark.md#explicit-lists-of-new-files), matching tool result IDs and denial handling. A claim of success with zero calls is a failed task.

### DeepSeek V4.1 Flash 1214

For the [511.91 GB conversion](deepseek-glm.md#checkpoint-specifications-and-memory), first batch the long prompt and overlap Engram gathers. Use the checkpoint's causal encoder-decoder shortcut only on verified layouts. Then map global routes to slots in the fused Metal path, reuse complete prefixes, test lookup for edits and DSpark for new code. Reserve the draft head before counting slots. Next compare balanced capacity, retention, hot projections during reads, temporary staging and growth one at a time. Recheck the private oMLX interfaces after upgrades. Earlier DeepSeek V4 and GLM profiles have different adapters and tool capabilities.

[Launch settings and rollback](deepseek-glm.md#overlapping-ssd-reads-with-metal) cover this exact configuration. In the [controlled Agent series](deepseek-overlap.csv), warm file decode rose from 14.58 t/s pooled with DSpark to 20.34 with expanded staging. Two of three final runs were just under 20 before rounding. The smaller staged profile won median chat latency. The cause of the long restore time with expansion remains open.

## Decide whether to keep a change

Keep a reference command and a reversible switch. Record the smallest shape and capability checks that make the optimization valid. Test a deliberately unsupported case and confirm fallback. For changes intended to preserve results, investigate any score or state difference even when the first chosen token matches. For deliberate numerical changes, publish the changed precision, route count or acceptance policy alongside functional results. Reject silent drops of experts, broken tool calls, out-of-budget peaks and throughput claims based only on the fastest tail of a run.

Add the new model's completed [report](benchmark-template.md) and sanitized trial rows beside the runbooks. Link the exact launch, rollback, failed experiments and remaining bottleneck. Preserve the test that would disprove the current recommendation.

## Diagnose expert misses before deepening prefetch

1. Run the [fixed OpenCode suite](deepseek-suite.md) on AC with one engine active. Keep title behavior, RAM target and tool history consistent. Record cached tokens separately for each case. A restarted server can reuse SSD snapshots.
2. Measure useful predicted rows divided by scheduled rows (precision) and by all missing rows (coverage). Count the time spent waiting for useful predictions. On the [DeepSeek repeat](deepseek-prefetch.md), removing this entire wait could save only 0.087 ms/token. Reaching 25 tokens/s from 20.76 required 8.2 ms/token.
3. Use sampled Metal fences to isolate the wait after hot work completes. Disable them for the timed comparison. System GPU utilization includes all apps. Never sum overlapping timers. Check demand bytes, total bank time, pooled tokens/s and time to usable files.
4. Replay identical ordered expert requests under several eviction rules and equal memory budgets. Learn from earlier requests and reserve later tasks for evaluation. Include non-repeated work. Keep traces local and separate from shareable metrics.
5. Validate the selected policy in the live engine. Hold protected rows until use, drain outstanding work before resizing, preserve full weight precision and verify the real router. Include the cost of moving rows and any extra scratch memory. Keep the simpler policy when results are inconclusive.

## Compare prediction and residency

Track useful prefetch coverage alongside precision. Count scheduled bytes including unused guesses separately from required bytes. Replay the policy on a second trace before changing defaults. Report resize cost and output length alongside decode rate. See the [DeepSeek experiment](deepseek-prediction.md).
