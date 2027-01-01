# Qwen3.8 Flash Next on Badger

For Q4, start with [launch presets and optimization notes](../../docs/flash-presets.md). `./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --preset fast --vscode` enables M5 DFlash2 with ten experts throughout. `--preset fastest` changes later rows to five experts and can change output. `--preset normal` selects built-in MTP. The manual commands below isolate particular experiments.

The default Swift adapter supports the full Jundot Qwen3.8-Flash-Next-oQ4e-mtp and mlx-community Qwen3.8-Flash-Next-oQ8e-mtp checkpoints on Apple Silicon. It supports text chat, client-provided functions, one active request, greedy sampling and optional multi-token prediction (MTP). Thinking is off by default. Use `./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --reasoning-effort xhigh --compact-agent --mtp-depth 4` to enable it. The server accepts `low`, `medium` and `xhigh`. Compact mode is independent of reasoning effort. Explicitly forced tool calls start inside the XML envelope and skip thinking. The adapter counts hidden tokens in usage and logs only their count before parsing visible text or calls. When a thinking request omits the output limit, the worker allows up to 32,768 generated tokens within the configured total context. Explicit limits still use the profile output cap. Vision, sampling controls and the pruned or repacked variants are outside this adapter.

For two to four concurrent requests or experimental Neural Engine prefill on Q4, see [Flash Next MLX settings](../../docs/qwen-batching.md#flash-next-q4). This uses the same local checkpoint and maps the n-gram table. The Swift MTP and prefix caches remain available with the default flags.

For experimental four- to eight-layer predictive reads on Q8 and Q4, see [the MLX SSD pager](../../docs/flash-ssd.md).

## DFlash2 on Flash Next Q4

The Swift Q4 worker can replace MTP with the [Flash Next DFlash2 draft](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/tree/99c1a314258760758f7a3a0a40172da1029d7289). It uses the same full Jundot target and runs on the GPU. Download the 1.21 GB draft once or use an existing directory containing its `model.safetensors`. Badger checks the exact weights by SHA-256. The architecture and mask ID are fixed for this revision.

```sh
./native/flash-next/build
draft="$HOME/.cache/badger-inference/flash-next-dflash2"
mkdir -p "$draft"
curl -fL https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/resolve/99c1a314258760758f7a3a0a40172da1029d7289/model.safetensors -o "$draft/model.safetensors"
./badger plan Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --dflash2 "$draft"
BADGER_PROFILE=1 ./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --dflash2 "$draft"
```

The option also works with `./badger run Jundot-Qwen3.8-Flash-Next-oQ4e-mtp "Write a Python CSV parser" --dflash2 "$draft"`. Omit it to use embedded MTP. Run `python3 native/flash-next/smoke.py` against the local server to check short answers and a long prompt. With profiling enabled, compare emitted tokens per round, accepted proposals, draft time and verification time. At the output limit the worker can verify a bonus token that it does not emit.

Add `--verify-rows auto` to use adaptive Swift verification. A Metal kernel scores the draft path and returns confidence estimates with the token IDs. The worker selects a prefix of two to seven proposals, capped by the remaining output budget, using timings measured on an M5 Max. It also enables fused draft convolution unless you set `BADGER_DFLASH_FUSED=0`. The target still checks every selected proposal with all ten experts. Different block sizes can change floating-point results and generated text. Omit the flag or pass `--verify-rows all` for fixed width. See the [coding benchmark](RESULTS.md#adaptive-dflash2-verification).

For an experimental request-local scheduler, use `--verify-rows measured` with Swift DFlash2. It starts from the same timing estimates as `auto`, then fits round duration against width and adjusts confidence with observed matches up to the first rejection. Timing noise can change the selected width and generated output across runs. With Splash, use its own `--verify-rows auto` for measured costs.

### Profiling GPU stages on Flash Next Q4

Rebuild the worker with `./native/flash-next/build` and set `MODEL` to the Flash Next Q4 checkpoint. These tools run a 64-token Python completion twice with the same token IDs and the prefix cache disabled. The first request warms up the worker. Choose unused trace paths because the profiler preserves existing files.

```sh
draft="$HOME/.cache/badger-inference/flash-next-dflash2"
tools=native/flash-next/tools
traces=$(mktemp -d)
for mode in stages timeline
do
    python3 "$tools/profile_worker.py" "$MODEL" "$draft" "$mode" "$traces/$mode.log" >"$traces/$mode.ids"
    python3 "$tools/summarize_gpu.py" "$traces/$mode.log"
done
cmp "$traces/stages.ids" "$traces/timeline.ids"
```

The same modes are available through `BADGER_GPU_TRACE` on the native worker. Output goes to standard error. The profiler uses Metal command-buffer GPU start and end timestamps. It does not require Instruments or administrator access.

* `stages` commits after each MLX primitive that dispatched work. Labels identify named custom kernels and common MLX operations. The reported intervals include all dispatches in the primitive. This mode bypasses direct command grouping and persistent scratch so that router, gate/up and down timings remain separate. It retains the selected expert arithmetic. Compare throughput with tracing off.
* `timeline` retains ordinary command batching. `covered_ms` counts overlapping GPU intervals once. `before_submit_ms` is the uncovered time before the next buffer was submitted. `after_submit_ms` is uncovered time between submission and GPU start. These gaps can include CPU work, synchronization and other clients' GPU activity. They cannot prove device-wide idle time. `tail_ms` covers the final gap until the worker reads the winners.

The summary uses the last decode, from the first draft start to the end of the last verification. The draft and verification boundaries use host timestamps, so disable draft overlap for phase attribution. For the same replay with persistent bindings, prefix the timeline command with `BADGER_PERSISTENT=1`. Compare the emitted IDs before interpreting timings.

### Adaptive verification with one alternative

Rebuild with `./native/flash-next/build`. Add `BADGER_ADAPTIVE_FORK=1` to the [M5 agent command](#resuming-agent-turns-on-m5) to try one alternative at an uncertain position. Add `BADGER_BLEND_LOOKUP=1 BADGER_WIDE_LOOKUP=1` to include the history settings used in the [comparison](RESULTS.md#adaptive-verification). Adaptive verification is off by default. The example uses ten experts on the anchor and five on later rows. That approximation can change the output. Use `BADGER_TAIL_EXPERTS=10` to keep all ten.

* The Metal selector follows each runner-up through its own remaining positions. The 21 conditional successors fit in the same 71 integers as the original three early alternatives. There is no second draft pass.
* The worker estimates primary acceptance and the runner-up's share of misses by depth and confidence within each request. It uses target predictions through the first mismatch. It preserves history-selected widths and skips branching if history or reranking changed the path.
* The planner first looks for a branch that pays for each additional millisecond at 0.20 tokens/ms plus a 0.10-token margin. It considers 4, 6, 8, 10 or 12 packed rows and can displace one proposal from the adjusted primary.
* Add `BADGER_COMPACT_FORK=1` alongside `BADGER_ADAPTIVE_FORK=1` to enable the experimental [compact fallback](RESULTS.md#compact-branch-fallback). If no branch qualifies, it considers 3–8 packed rows, including odd widths. It prices each extra millisecond halfway between the primary's predicted rate and 0.20 tokens/ms, capped at 0.20. It may trade up to two primary rows for the alternative, charging their expected accepted tokens against the gain. It retains the same 0.10-token margin. Each path fits in eight rows including the anchor.
* One target pass groups routes from both paths so matching experts can share weight reads. The target selects the continuation and only the winning prefix enters the cache. Independent history copies can still occupy 16 rows.
* `BADGER_PROFILE=1` reports fork attempts, winners, rescued tokens, displaced proposals and width/visits/ms estimates. At the first primary mismatch, `runnerHits` counts target predictions matching the runner-up, including bonus predictions. `covered` counts how often that runner-up was already in the packed tree. Some matches occur beyond the chosen primary depth or on a history-selected path.
* Timing includes draft, synchronized verification and host commit. With the compact fallback enabled, estimates for packed branches up to eight rows and wider branches learn separately. Timing excludes the first observation of each shape, replay, GPU traces and isolation checks. Both GPU trace modes use the same fixed timing priors. Timing estimates persist across ordinary requests. Candidate labels do not.
* This mode requires the command's trimmed auto scheduling, tiled inputs and head, ranked draft, compact recurrent state, paired resident Q4 columns, hybrid mode 1 and direct Metal. Leave the separate tree and overlap switches off. Use `BADGER_TREE_CHECK=isolated` for a diagnostic run that perturbs each sibling and checks the other path's target predictions and draft features.

### Blending history and neural proposals

For the [paired subscription run](RESULTS.md#history-assisted-verification), rebuild with `./native/flash-next/build` and add `BADGER_BLEND_LOOKUP=1 BADGER_WIDE_LOOKUP=1` to the [M5 agent command](#resuming-agent-turns-on-m5). Both switches default to off. Leave out `BADGER_WIDE_LOOKUP` to blend within eight verification rows. The five-expert configuration is approximate. Set `BADGER_TAIL_EXPERTS=10` to keep all ten experts.

* Blending requires resident Q4, `BADGER_DFLASH_LOOKUP=1`, `BADGER_DRAFT_TOPK=1` and `BADGER_TRIM_DRAFT=1`. If the worker is stale, the launcher rejects the handshake. The server logs `Flash blended history enabled` on activation.
* The worker searches up to 12 previous occurrences of the last four prompt or verified output IDs. The draft selector reports whether the history token ranks first, elsewhere in the top 16, or outside the shortlist. This uses the same GPU read as the neural proposal.
* Each request learns how often the target accepts matches of similar length, position and rank. The scheduler scores one path at a time by expected accepted length per millisecond. A neural choice can replace a copy. A copy can replace a conflicting neural choice only after at least eight matching IDs. The worker stops using a neural suffix conditioned on a discarded token.
* The worker can skip drafting for a complete copy with estimated success of at least 90%, or when at least three previous passages agree on the whole continuation after a match of at least 12 IDs. The target still checks every proposal. The next lookup follows the same source only if the target also confirms the bonus token. Control IDs and client stops terminate history continuations.
* `BADGER_PROFILE=1` reports blended rounds, wide extensions, skipped drafts, changed paths and reached wins and losses. Only target-confirmed positions up to the first mismatch train the estimates. Neither the index nor the estimates cross request boundaries.

Run `python3 native/flash-next/check_depth.py` for the controller checks and `python3 native/flash-next/verify_draft_topk.py` with MLX for raw candidate ranks and path parity. The M5 test `test_wide_lookup` covers copy, stop, rollback and prefix restoration on a local checkpoint.

### Resuming agent turns on M5

Rebuild with `./native/flash-next/build`. This is the eight-row configuration from the [subscription task comparison](RESULTS.md#agent-turns-and-repeated-code). **It uses approximate verification** with ten experts on the anchor and five on later rows. For all ten experts on every row, set `BADGER_TAIL_EXPERTS=10`. The flags below are opt-in.

```sh
draft="$HOME/.cache/badger-inference/flash-next-dflash2"
BADGER_AGENT_RESUME=1 BADGER_BLOCKED_QSA=1 BADGER_DRAFT_KV=1 BADGER_DFLASH_LOOKUP=1 \
BADGER_TILED_INPUTS=1 BADGER_CONFIDENCE_RERANK=1 BADGER_COLUMN_COST=1 \
BADGER_TRIM_DRAFT=1 BADGER_TAIL_EXPERTS=5 BADGER_PROFILE=1 \
BADGER_VECTOR_Q4=1 BADGER_DRAFT_TOPK=1 BADGER_HYBRID_MOE=1 BADGER_FUSED_RESIDUAL=1 \
BADGER_TILED_HEAD=1 BADGER_WIDE_SHORTLIST=1 BADGER_DIRECT_METAL=1 \
BADGER_COLUMN_MOE=1 BADGER_COMPACT_DELTA=1 BADGER_COMPACT_THREE=1 \
  ./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --dflash2 "$draft" --verify-rows auto \
    --paired-experts --m5-matmul heads --draft-q8 --draft-shortlist
```

* `BADGER_AGENT_RESUME=1` saves the committed target and draft state when an agent turn ends. A previous checkpoint covers rewritten arguments. An additional reference preserves the last matching state when temporary feedback changes the prompt. Matching is by token ID. A continuation of up to 256 new IDs runs in one prefill pass. This can change rounding. Requires the in-memory prefix cache and single-path DFlash2 without GPU planning.
* `BADGER_BLOCKED_QSA=1` splits 2,049–8,192 pooled key blocks into groups of at most 2,048. A Metal kernel merges the best 512 scores from each group in the original tie order. Other shapes use the original selector. Run `python3 native/flash-next/verify_qsa.py "$KERNELS" --bench` with MLX and the path to the patched `Qwen4ExpKernels.swift`.
* `BADGER_DRAFT_KV=1` joins the saved draft window, newly committed rows and eight transient queries in one operation. Only views of the committed rows survive the proposal. Consecutive commits and prefix restoration also work without a proposal between them.
* `BADGER_DFLASH_LOOKUP=1` can now accompany trimming, reranking and reduced expert counts. These combinations require a 24-token match unless blending is enabled. Every proposed continuation goes through target verification. This changes verification widths and can change the output.
* For repeated-code experiments, adding `BADGER_WIDE_LOOKUP=1` allows 15 history proposals plus an anchor. Neural drafts still propose up to seven tokens. This requires lookup, trimming, tiled inputs and compact delta checkpoints. For the original copy-only configuration the initial wide build failed the persistence check. The corrected build passed after two repairs and took longer overall than the eight-row run.

### Tiled Q8 inputs and confidence reranking

Rebuild the Q4 worker with `./native/flash-next/build`. To reproduce the [combined run](RESULTS.md#tiled-q8-inputs-and-confidence-reranking), use the command below. **This benchmark uses approximate verification** with the same [five routed experts on later rows](#reducing-expert-work-during-verification) as its control. Omit `BADGER_TAIL_EXPERTS=5` to use all ten. Compact recurrent checkpoints and the fused recurrent output projection stay enabled.

```sh
draft="$HOME/.cache/badger-inference/flash-next-dflash2"
BADGER_TILED_INPUTS=1 BADGER_CONFIDENCE_RERANK=1 BADGER_COLUMN_COST=1 \
BADGER_TRIM_DRAFT=1 BADGER_TAIL_EXPERTS=5 \
BADGER_VECTOR_Q4=1 BADGER_DRAFT_TOPK=1 BADGER_HYBRID_MOE=1 BADGER_FUSED_RESIDUAL=1 \
BADGER_TILED_HEAD=1 BADGER_WIDE_SHORTLIST=1 BADGER_DIRECT_METAL=1 \
BADGER_COLUMN_MOE=1 BADGER_COMPACT_DELTA=1 BADGER_COMPACT_THREE=1 \
  ./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --dflash2 "$draft" --verify-rows auto \
    --paired-experts --m5-matmul heads --draft-q8 --draft-shortlist
```

* `BADGER_TILED_INPUTS=1` uses the M5 tensor unit for packed Q8 inputs on six to eight verification rows. It prepares the 36 recurrent and 12 attention projections once at startup. The extra in-memory tables take 2.07 GB. Prefill, short blocks and the recurrent output kernel keep their existing paths. The M5 kernel rounds dequantized weights to FP16 and accumulates in FP32. Greedy output can change. Use single-path DFlash2 with `--m5-matmul heads` and leave INT8 activations off.
* `BADGER_CONFIDENCE_RERANK=1` lets one runner-up replace a draft choice in the first three positions. It compares the conditional continuations, uses recent confirmed tokens from this request, and allows a near tie at the last proposal after 16 tokens of history. A net loss on reached replacements disables the lower margin. Neither the row budget nor the target match rule changes. Use automatic single-path DFlash2 without a competing scheduler. Enable `BADGER_PROFILE=1` to see proposed changes, changes reached by verification, wins for the replacement and losses to the original. The target may also choose neither.
* The existing `BADGER_COLUMN_COST=1` gives the scheduler a lower estimated cost for extra rows. The original five-expert control leaves this and both new switches unset.

Run `python3 native/flash-next/check_depth.py` for the scheduler and reranker tests. Run `python3 native/flash-next/verify_inputs.py --bench --trials 21` with a Metal-enabled MLX Python on M5 to compare the input kernels. The verifier reads the checked-in patch by default.

### Reducing expert work during verification

To reproduce the [expert count comparison](RESULTS.md#reducing-expert-work-during-verification), rebuild the worker and add one or both environment variables to the [vector Q4 command](#vector-q4-and-draft-candidate-selection). Leave them unset for the original policy.

* `BADGER_TRIM_DRAFT=1` adjusts the number of proposals using the draft confidence at each position. It allows a single proposal on low-confidence starts. It stops before a proposed stop token or the last required prediction. The preceding row already predicts that token, and the target decides whether to stop. With only one output left after prefill or a previous cycle, it skips the draft entirely. This setting keeps all ten routed experts unless you also set a smaller count. Changing block widths can change greedy output.
* **Approximate** `BADGER_TAIL_EXPERTS=5` keeps the ten highest-scoring routed experts on the first input of each cycle and uses the best five on every subsequent input. Valid counts are 1–10, with 10 as the default. The router omits the other projections, then the combine kernel renormalizes the retained scores. Prompt prefill and the shared Q8 expert are unchanged. The target still checks every proposal. Accepted rows can change both the output and subsequent cache state. Use the default for full-model verification.

Both options require single-path DFlash2 with `--verify-rows auto`. Leave tree, lookahead, overlap, fast verification and other row schedulers off. Reducing the expert count also requires resident hybrid Q4 columns without packing or interleaving. Add `BADGER_PROFILE=1` to log verification rows, unused proposals and routed selections across the 48 layers. The count excludes the shared expert. For GPU dispatch counts, see the [route profiler](#interleaved-q4-expert-weights).

Run the [kernel check](verify_tail.py) with a Metal-enabled MLX Python and the patched source. It compares the vectorized projections with a full scalar-load reference, masking the same ranks in the final sum. The [controller check](check_depth.py) only needs Swift and Python.

```sh
python3 native/flash-next/check_depth.py
python3 native/flash-next/verify_tail.py --kernels "$KERNELS" --tails 1 2 3 4 5 6 7 8 9
```

### Interleaved Q4 expert weights

To test the [interleaved layout](RESULTS.md#interleaved-q4-expert-weights), add `BADGER_STREAM_Q4=1` to the [vector Q4 command](#vector-q4-and-draft-candidate-selection) after rebuilding. It requires strict resident Q4 columns with `BADGER_HYBRID_MOE` set to 1, 2 or 3. Keep `BADGER_PACKED_Q4`, `BADGER_PACKED_EXACT` and `BADGER_FULLK_MOE` off. The vector and ranked draft flags are optional. Unset `BADGER_STREAM_Q4` to restore the previous layout.

At startup the worker interleaves Q4 weights, scales and biases in memory. It leaves the checkpoint untouched. Both gate and up use the same table. The down projection has a separate table. The combine kernel applies the same routing probabilities to four consecutive features per thread. The worker preserves the original FP32 accumulation order and uses the existing Q8 shared expert. Short prompts read the tables directly. Large sorted prefills temporarily restore the standard weight layout one layer at a time.

Use a Metal-enabled MLX Python and set `KERNELS` to the patched `Qwen4ExpKernels.swift`. The check covers the inverse mapping, prompt gathers and grouped projections with 1–16 rows. The timed sweep rotates the selected experts across a 512-expert bank.

```sh
MLX_MAX_MB_PER_BUFFER=128 MLX_MAX_OPS_PER_BUFFER=16 \
  python3 native/flash-next/verify_fullk.py --kernels "$KERNELS" --stream --bench --trials 39
```

For a separate diagnostic run, add `BADGER_PROFILE=1 BADGER_PROFILE_ROUTES=1` to either hybrid command and capture standard error. Use direct Metal with persistent bindings, GPU plans and stage tracing disabled. The worker reads the private route table after GPU completion and logs one line of counts per layer. It records no expert IDs. Keep this diagnostic off during timing.

`python3 native/flash-next/tools/summarize_gpu.py --routes worker.log` totals all multi-row records in the supplied log, including multi-row prompt work and warmups. Trim the log to the requests of interest first. The output reports distinct routed experts, issued groups and group sizes. The `cap4` count estimates how many groups a four-row cap would issue. These counts describe scheduling and cannot measure physical memory reads.

### Vector Q4 and draft candidate selection

Rebuild the Flash Next worker with `./native/flash-next/build`. The [M5 comparison](RESULTS.md#vector-q4-and-draft-candidate-selection) used the following configuration for vectorized expert weights and ranked draft tokens.

```sh
draft="$HOME/.cache/badger-inference/flash-next-dflash2"
BADGER_VECTOR_Q4=1 BADGER_DRAFT_TOPK=1 \
BADGER_HYBRID_MOE=1 BADGER_FUSED_RESIDUAL=1 \
BADGER_TILED_HEAD=1 BADGER_WIDE_SHORTLIST=1 \
BADGER_DIRECT_METAL=1 BADGER_COLUMN_MOE=1 BADGER_COMPACT_DELTA=1 BADGER_COMPACT_THREE=1 \
  ./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --dflash2 "$draft" --verify-rows auto \
    --paired-experts --m5-matmul heads --draft-q8 --draft-shortlist
```

* `BADGER_VECTOR_Q4=1` requires hybrid experts. Aligned loads bring in four activations at once. For one or two routed rows the kernel scales those values by powers of two. For three it shifts the weight nibbles once and reuses the decoded values. Accumulation stays in FP32.
* In the resident vector Q4 kernel, the last 128 inputs of the 640-input down projection are shared across four groups of eight SIMD lanes. Each group handles a different output column. The kernel moves the four partial dot products back to their original lanes before reduction. This preserves the FP32 accumulation order. Streamed and packed layouts retain their own addressing. Both projections omit the shared Q8 branch for triples and for singletons at even verification widths.
* `BADGER_DRAFT_TOPK=1` uses the M5 tiled vocabulary head with automatic DFlash2 rows. It preserves FP32 scores in the draft, keeps the top 16 per 512 logits and merges sorted lists on the GPU. Equal scores prefer the lower token ID. The target retains its original precision and full vocabulary. Draft rankings and verification widths can change.
* To test the [tree planner](TreeCost.swift), add `BADGER_COST_TREE=1 BADGER_RANK_TREE=1`. Its estimate of acceptance uses a shared slope on the log odds of a draft candidate and a separate bias for each position. Every 32 reached parents it updates those coefficients from target-confirmed choices in this request. Siblings share the probability remaining after the primary choice. This uses the existing eight-row ceiling unless explicitly overridden.
* To test the experimental M5 tensor kernel, remove both `BADGER_HYBRID_MOE=1` and `BADGER_VECTOR_Q4=1` and add `BADGER_PACKED_Q4=1 BADGER_FULLK_MOE=1`. Leave `BADGER_PACKED_EXACT` disabled. Each SIMD group computes a complete projection tile along the input dimension and shares weights across tokens that chose the same expert. The worker repacks weights in memory at startup. Short prompts gather from the table directly, while large sorted prompt batches restore the original weight layout one layer at a time. The kernel rounds dequantized weights to FP16 before FP32 accumulation and can change greedy output.

Use Metal-enabled MLX Python and the patched `Qwen4ExpKernels.swift` file to reproduce the isolated checks. The selector check reads the Swift source directly.

```sh
python3 native/flash-next/verify_draft_topk.py
python3 native/flash-next/verify_hybrid.py --kernels "$KERNELS" --vector
python3 native/flash-next/verify_hybrid.py --kernels "$KERNELS" --compare-vector --bench --trials 39
python3 native/flash-next/verify_fullk.py --kernels "$KERNELS" --bench --trials 19
```

### Hybrid experts, recurrent fusion and measured tree scheduling

Rebuild with `./native/flash-next/build`. The [comparison](RESULTS.md#hybrid-experts-and-measured-trees) uses the existing M5 throughput configuration with two optional kernels.

```sh
draft="$HOME/.cache/badger-inference/flash-next-dflash2"
BADGER_HYBRID_MOE=1 BADGER_FUSED_RESIDUAL=1 \
BADGER_PROFILE=1 BADGER_TILED_HEAD=1 BADGER_WIDE_SHORTLIST=1 \
BADGER_DIRECT_METAL=1 BADGER_COLUMN_MOE=1 BADGER_COMPACT_DELTA=1 BADGER_COMPACT_THREE=1 \
  ./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --dflash2 "$draft" --verify-rows auto \
    --paired-experts --m5-matmul heads --draft-q8 --draft-shortlist
```

* `BADGER_HYBRID_MOE=1` uses ordinary resident Q4 columns. Each GPU workgroup shares expert reads among the rows routed to that expert. The cap is two rows through width five and three thereafter. Singletons and remainders use smaller groups. Modes `2` and `3` pin the cap for all widths. Mode `0` keeps the original kernel. Do not combine hybrid routing with packed columns.
* `BADGER_FUSED_RESIDUAL=1` computes FP32 sums of each eight rounded activation values in the recurrent update. The Q8 output projection uses those sums and injects into the four residual streams directly. The new projection covers three to eight rows and extends to two in cycle latency mode. Unsupported shapes use the existing paths.
* Add `BADGER_COST_TREE=1` to the command to enable the [adaptive planner](TreeCost.swift). The launcher selects shared caches and best-first candidate scoring. The planner compares straight prefixes with up to three alternative paths. It estimates useful tokens per millisecond for each legal allocation of rows to those paths. The default ceiling is eight rows. Set `BADGER_DFLASH_TREE_ROWS` from 4 to 16 to change it. The planner can select fewer rows.
* Timing starts with the measured M5 curve and adapts to synchronized cycles through cache commit and emission. It ignores first-use compilation for each width and path type. Only aggregate timings carry over between requests. Confidence feedback is request-local and includes the confirmed token beyond the final proposal. Greedy output may vary with verification shape. Use automatic rows, strict verification and no competing scheduler, lookup, pruning or draft lookahead.

To calibrate on another machine, set `KERNELS` to the patched `MLXLMCommon/Models/Qwen4ExpKernels.swift` from the isolated build. Run with an MLX Python environment and no other GPU workload.

```sh
python3 native/flash-next/verify_hybrid.py --kernels "$KERNELS" --bench --trials 19 --csv /tmp/flash-hybrid.csv
python3 native/flash-next/verify_fused_residual.py --kernels "$KERNELS" --bench
```

The suggested policy has the lowest sum of isolated medians across the tested shapes. Compare live requests before enabling it for a workload.

### Replay a saved coding completion

With your server running, save a raw capture using `python3 native/flash-next/bench.py /tmp/flash-capture 1`. Stop the server before loading a second model. Set `MODEL` to the Q4 checkpoint directory and `draft` to the DFlash2 directory. The replay tool loads the tokenizer from the checkpoint and verifies that the saved text round-trips. Use the same file and repeat index for both policies.

```sh
replay=native/flash-next/tools/replay_prefix.py
python3 "$replay" "$MODEL" "$draft" /tmp/flash-capture.json --task all --output /tmp/straight.json
BADGER_HYBRID_MOE=1 BADGER_FUSED_RESIDUAL=1 BADGER_COST_TREE=1 \
BADGER_DFLASH_TREE=1 BADGER_BEST_TREE=1 BADGER_SHARED_BRANCH=1 \
  python3 "$replay" "$MODEL" "$draft" /tmp/flash-capture.json --task all --output /tmp/tree.json
```

The raw worker requires the three tree flags explicitly. Compare `reference_sha256` per task. The diagnostic follows supplied tokens and records disagreement with the actual verifier. Rank 1 is the preferred candidate, 2–16 are alternatives, 0 indicates a top-16 miss and −1 a shortlist miss. `cut_correct` counts rounds where the planner stopped immediately before a correct top candidate. The saved diagnostics omit token IDs and text. They cannot establish generation throughput. Use live HTTP measurements for speed.

### M5 vocabulary tiling and cycle latency

Rebuild with `./native/flash-next/build`. For the [cycle comparison](RESULTS.md#flash-next-q4-cycle-time), the throughput configuration on the M5 Max was

```sh
BADGER_PROFILE=1 BADGER_TILED_HEAD=1 BADGER_WIDE_SHORTLIST=1 \
BADGER_DIRECT_METAL=1 BADGER_COLUMN_MOE=1 BADGER_COMPACT_DELTA=1 \
  ./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --dflash2 "$HOME/.cache/badger-inference/flash-next-dflash2" \
    --verify-rows auto --paired-experts --m5-matmul heads --draft-q8 --draft-shortlist
```

* `BADGER_TILED_HEAD=1` packs the Q8 vocabulary matrix once into 32-row by 64-channel tiles shared by the target and draft. The extra table occupies 644 MiB. Budget for it when selecting the resident model size. This mode requires M5 heads or full tensor multiplication and is incompatible with `BADGER_SPLIT_HEAD`.
* To favor shorter gaps between bursts of tokens, prefix this command with `BADGER_CYCLE_MS=21`. The request starts at up to three verification rows. After each round the worker uses elapsed time through cache rollback and emission to adjust the next cap by at most one row. The controller respects the draft confidence limit, always verifies at least the anchor and one proposal, and resets for each request. It has no effect on the configured expert count. The ordinary M5 and compact kernels extend to two rows in this configuration.
* The target is a soft average in milliseconds from 1 to 1000. A busy device can exceed it even at minimum width. Smaller blocks usually lower tokens per second and may change greedy output through different matrix reduction orders. Use strict single-path DFlash2 with automatic rows. Disable prompt lookup, tree mode, lookahead, calibration, expert budgeting, GPU plans and row tuning.

Run `python3 native/flash-next/verify_tiled_head.py --bench` with Metal-capable MLX Python on M5 to check the full vocabulary, fixed and adaptive shortlists against the original M5 kernel. The check reads the kernel source from `flash.patch`.

### Compact checkpoints, packed Q4 and draft coverage

Rebuild with `./native/flash-next/build`. This command uses compact recurrent checkpoints starting at three rows and keeps the original Q4 weight layout. The [coding measurements](RESULTS.md#compact-checkpoints-and-packed-expert-weights) compare each change with the same prompts.

```sh
BADGER_PROFILE=1 BADGER_DIRECT_METAL=1 BADGER_COLUMN_MOE=1 \
BADGER_COMPACT_DELTA=1 BADGER_COMPACT_THREE=1 \
  ./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --dflash2 "$HOME/.cache/badger-inference/flash-next-dflash2" \
  --verify-rows auto --paired-experts --m5-matmul heads --draft-q8 --draft-shortlist
```

For the [latest comparison with Splash](RESULTS.md#aligned-column-reads-on-flash-next-q4), also set `BADGER_WIDE_SHORTLIST=1`. The column kernel reads sixteen Q4 weights per aligned load. The wider list can change output text and stays optional.

The following experimental environment variables accept `0` or `1`. They default to off except for the three-row threshold under the conditions below.

* `BADGER_COMPACT_THREE` needs `BADGER_COMPACT_DELTA=1`. At three rows the recurrent kernel records compact updates and replays the accepted prefix on a partial rejection. The Badger launcher enables this automatically with compact checkpoints, ordinary column experts, paired M5 heads and single-path automatic verification on Q4. Set `BADGER_COMPACT_THREE=0` to restore the four-row threshold. Tree mode already uses compact checkpoints. The separate `--compact-agent` option affects tool prompts and agent interactions. It is on by default for Flash Next.
* `BADGER_WIDE_SHORTLIST` expands the draft head from 65,536 to 95,744 leading token IDs. Both fixed lists also include the final 288 IDs. The target still scores all 248,320 IDs.
* `BADGER_ADAPTIVE_SHORTLIST` tracks the most recent 64 committed tokens, including the anchor and prompt tail. It expands the draft prefix from 65,536 to 95,744, 148,288 or the full vocabulary when those IDs occur. Combine with `BADGER_WIDE_SHORTLIST` to start at 95,744. Partial adaptive projections include the last 320 IDs. Both switches require `--draft-shortlist`. A different proposal or verification width can change greedy text through rounding.
* `BADGER_ROUTER_REUSE` shares router weights across up to four tokens for the FP16 512-by-2,560 router. `BADGER_DRAFT_QKV` joins the five DFlash2 layers' Q, K and V projections. Committed features read only the K and V rows. Both BF16 and Q8 drafts are supported.
* `BADGER_COLUMN_COST` starts the adaptive column scheduler at 25.5 ms plus 1.84 ms per proposed row. This is an M5 Max estimate. Measured scheduling can still learn from new timings.
* `BADGER_PACKED_Q4` implies column-parallel experts. It requires strict DFlash2, resident grouped Flash Next Q4 weights and the same M5 settings as `BADGER_COLUMN_MOE`. The worker rearranges each routed projection in memory at startup without changing the checkpoint on disk. Each tile holds 64 output columns. Short prefills read the packed representation directly. At 2,048 routes or more, the worker temporarily restores row-major weights one layer at a time for the sorted MLX matrix kernel. The parallel reduction changes rounding.
* `BADGER_PACKED_EXACT` requires `BADGER_PACKED_Q4=1`. It keeps the original per-lane reduction order for comparison. The name refers to those reductions. Test coverage does not establish identical output on every prompt.

Run `verify_packed.py --kernels PATH` and `verify_router_reuse.py --kernels PATH` with MLX Python on Metal. Use the patched `MLXLMCommon/Models/Qwen4ExpKernels.swift` in the isolated build as `PATH`. Add `--bench` for isolated timings. `verify_m5.py` checks the draft head against full projections. `check_depth.py` covers vocabulary boundaries, expiry and scheduling without loading the model. The GPU trace summary reports median host draft, verify and total cycle times by row count, including in timeline mode.

### Column-parallel experts and planned verification

Rebuild the Q4 worker after pulling the patches. The following command tests the column-parallel kernel with single-path DFlash2 on an M5 Max.

```sh
BADGER_PROFILE=1 BADGER_COMPACT_DELTA=1 BADGER_COMPACT_THREE=0 BADGER_DIRECT_METAL=1 BADGER_COLUMN_MOE=1 \
  ./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --dflash2 "$HOME/.cache/badger-inference/flash-next-dflash2" \
  --verify-rows auto --paired-experts --m5-matmul heads --draft-q8 --draft-shortlist
```

All five switches below default to off. See the [coding results](RESULTS.md#column-parallel-experts-and-planned-verification). Every experiment uses strict verification with all ten routed experts. Changing the verification shape can affect floating-point rounding and the resulting text.

* `BADGER_COLUMN_MOE=1` uses two indirect projections. The GPU records the active experts, original routing slots and dispatch dimensions. Each expert gets 80 column tiles in both passes. Singletons use a specialized loop and repeated routes share Q4 loads in pairs. The gate/up pass writes activations to the plan's scratch buffer. The down pass consumes those activations before combining in the original score order. This needs M5 heads, moe or full mode. Disable chained experts and density. Check for `Badger column-parallel experts active` in the worker log. For an isolated exactness check, run `python3 native/flash-next/verify_columns.py --kernels /path/to/patched/Qwen4ExpKernels.swift --bench` with MLX.
* `BADGER_BEST_TREE=1` needs `BADGER_DFLASH_TREE=1`. Metal scores the four most likely successors for each possible predecessor from the top 16 at seven draft positions. Swift ranks reachable edges together, so a sibling can replace a weak tail token. The tree supports a primary path and three alternative continuations branching from the primary. It learns from siblings only when their parent was reached. By default it compares expected yield across widths up to eight rows including the anchor. Set `BADGER_DFLASH_TREE_ROWS=4` through `16` for a fixed ceiling. Disable pruning and lookahead.
* `BADGER_SHARED_BRANCH=1` needs tree verification. Forks read the same committed cache. Packed attention shares complete sparse blocks, while each suffix previews only its own partial blocks. The worker commits the selected path's KV, sparse keys, n-gram history and recurrent checkpoints. The serial attention fallback still builds private copies when required.
* `BADGER_GPU_PLAN=1` prepares verification traces and direct Metal pipelines once on copies of the initial prompt cache. This adds first-request latency. The worker reuses scratch on the owning MLX encoder. Short n-gram lookups run as CPU stream operations with dependencies on the GPU token history. Single-path verification uses the requested maximum depth unless tuning is enabled. It submits the draft before constructing the target graph, passes GPU candidate IDs directly to the target and reads them back with the target winners. Tree planning still reads the scored candidates on the host before packing branches. Use `BADGER_DFLASH_OVERLAP=1` to queue the next draft early.
* `BADGER_TUNE_ROWS=1` selects a width before each cycle from four through eight rows (bounded by the configured cap) and the explicit tree ceiling when larger. It scores recent useful tokens per millisecond, excludes first use, bounds timing outliers and revisits alternatives every 16 cycles. Aggregates stay with this worker. Single-path tuning requires GPU plans. Tree tuning uses the best-first selector. Timing-dependent widths can change across requests. Profile entries give width, visit count, smoothed tokens and smoothed milliseconds.

Use `--verify-rows auto` for plans and tuning. Disable `BADGER_EXPERT_BUDGET`, `BADGER_DRAFT_LOOKAHEAD` and `BADGER_CALIBRATE`. For a tree with either switch, enable the best-first selector. For the combined experiment, prefix the example above with the following flags.

```sh
BADGER_DFLASH_TREE=1 BADGER_DFLASH_OVERLAP=1 BADGER_BEST_TREE=1 \
BADGER_SHARED_BRANCH=1 BADGER_GPU_PLAN=1 BADGER_TUNE_ROWS=1
```

Run `python3 native/flash-next/check_depth.py` for deterministic scheduling tests. For model checks set `BADGER_TEST_M5=1`, `BADGER_TEST_FLASH_Q4` to the model directory, `BADGER_TEST_DFLASH2` to the draft directory and `BADGER_DFLASH_FUSED=1`, then run `python3 -m unittest discover -s tests -p test_dflash2.py`.

### Limiting speculative expert work

For the M5 Max Q4 worker, prefix the [single-path command](#persistent-verification-and-draft-lookahead) with `BADGER_DIRECT_METAL=1 BADGER_EXPERT_BUDGET=1`. This experiment reduces unused expert rows. Leave the budget off for throughput. See the [timings](RESULTS.md#limiting-speculative-expert-work).

The controller starts with the usual adaptive depth. It drops trailing proposals when the probability of reaching them falls below the expected number of tokens that the same time could buy in later cycles. It estimates that rate from recent accepted prefixes and the existing modeled costs, resetting with each request. It keeps at least two proposals when available, honors shorter output limits and verifies every selected row with all ten experts. Changing batch widths may affect floating-point rounding and generated text.

Use strict DFlash2 with `--verify-rows auto`. Disable tree verification, draft lookahead and calibration. With `BADGER_PROFILE=1`, the worker logs total verification rows including anchors and how many proposals did not survive verification. Run `python3 native/flash-next/check_depth.py` for the controller tests.

### Persistent verification and draft lookahead

Use the following as the single-path control. Prefix the command with the switches below for individual runs. All three default to off. See the [measurements](RESULTS.md#gpu-stages-and-verification).

```sh
BADGER_COMPACT_DELTA=1 BADGER_PROFILE=1 ./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp \
  --dflash2 "$HOME/.cache/badger-inference/flash-next-dflash2" \
  --verify-rows auto --paired-experts --m5-matmul heads --draft-q8 --draft-shortlist
```

* `BADGER_PERSISTENT=1` enables direct Metal verification and reserves a private scratch buffer per compiled plan on first use. The owning MLX encoder reuses it across calls. Other encoders use fresh scratch. The plan keeps the pipeline states, binding layout and offsets. Each dispatch binds current arrays in one Metal call and retains MLX hazard tracking. Command buffers are still submitted per evaluation. The persistent scratch increases resident memory.
* `BADGER_DENSITY=1` uses five dispatches for the router, selection, two projections and combine. The GPU compacts routes for each distinct expert. On a single path, one to three routed tokens share SIMD weight loads. Four through eight use one live eight-row fragment of the M5 matrix tile. Nine through sixteen use both fragments. Shared Q8 experts and all packed branch experts always use matrix arithmetic to prevent sibling-dependent rounding. The worker requires strict DFlash2 and M5 heads, moe or full. Disable chained experts. Generated text can change.
* `BADGER_DRAFT_LOOKAHEAD=1` scores up to three alternative continuations from the DFlash2 selector. It chooses the path with the largest estimated emitted tokens per millisecond, keeps the displaced primary as a possible branch and discards alternatives conditioned on an obsolete prefix. It requires adaptive rows. The target still verifies all submitted tokens. Profile output reports how often the primary changed.

### Experimental branching and overlap

After rebuilding the native Q4 worker, enable either switch independently. Both default to off. See the [cycle comparison and GPU trace](RESULTS.md#fused-tree-verification).

```sh
BADGER_DFLASH_TREE=1 BADGER_DFLASH_OVERLAP=1 BADGER_COMPACT_DELTA=1 BADGER_PROFILE=1 ./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp \
  --dflash2 "$HOME/.cache/badger-inference/flash-next-dflash2" \
  --verify-rows auto --paired-experts --m5-matmul heads --draft-q8 --draft-shortlist
```

- `BADGER_DFLASH_TREE=1` requires `auto` or `measured`. The selector ranks runner-up paths from the first three draft positions. It scores each continuation using its own predecessor and reserves a row only after its parent has one. The default probability thresholds are 0.25 for opening a branch and 0.16 for extending it. Up to 16 unique rows include the anchor, the main path and up to three suffixes. Each path has at most seven proposals. The measured scheduler excludes fork rounds from its linear width fit.
- Add `BADGER_PRUNE_TREE=1` to compare each candidate tree with the single path by expected emitted tokens per millisecond. The optional `BADGER_DFLASH_TREE_ROWS` value is then a ceiling, with no space reserved for alternatives. The scheduler can skip branching, or continue a promising alternative beyond the primary depth up to the request limit and seven proposals. The model still verifies every selected row with all ten experts. Different batch shapes can change greedy output. See the [pruning comparison](RESULTS.md#tree-pruning).
- For a width experiment without pruning, add `BADGER_DFLASH_TREE_ROWS=16` (range 4–16). This keeps the calibrated depth but caps it to reserve at least one alternative row. When the best alternative has estimated probability of at least 0.05, the worker fills the remaining budget in descending probability order. Stop IDs, insufficient continuations and the remaining output length can leave rows unused. Omit this override for the more selective adaptive policy. Wider verification can change generated text.
- One recurrent Metal dispatch per linear layer walks the packed tree. It saves full state at branch points and leaves, and compact updates for partial rollback. One attention dispatch per attention layer reads the shared KV prefix and only the query’s ancestors. Sparse attention uses each path’s selected key blocks. Cache updates, sparse block selection and the n-gram embedding remain path-specific. M5 vocabulary projection tiles cover all 16 rows. The eight-row M5 expert format falls back to grouped expert execution for larger trees.
- `BADGER_DFLASH_OVERLAP=1` starts draft cache projections on a separate MLX stream when the fifth target tap is available. Only selected rows receive positions and enter the draft cache. The next proposal can run while the host commits target state and streams output. Fixed width also lets the host construct the target graph before reading proposal IDs. Adaptive width still waits for confidence. Lookup hits skip neural drafting.
- `BADGER_PROFILE=1` reports forks, sibling selections, accepted tokens on sibling suffixes (`rescued`), early launches and peak tree width. Rescued tokens are local to a fork. A serial decoder may recover them on its next round. With overlap, host phase timings include shifted work and waits. Use total streaming time per round for comparisons.
- `BADGER_TREE_CHECK=1` reruns every path separately from the same cache and fails on a differing target winner. Changing matrix widths can change close decisions. `BADGER_TREE_CHECK=isolated` preserves the width, replaces every off-path token and requires the path’s target winners and all five feature taps to match exactly. Both diagnostics add a target pass per path. Leave them off for timing.

The [tree kernel check](verify_tree.py) reads the patched `Qwen4ExpKernels.swift` file from the MLX Swift LM checkout. Run it with an MLX-enabled Python on the Mac. It checks independent recurrent paths and checkpoints, plus FP32 reference attention before, across and beyond the 2,048-token sparse threshold. `python3 native/flash-next/check_depth.py` tests the actual Swift selection policy without model weights.

### Experimental M5 verification

Rebuild with `./native/flash-next/build`. The following Flash Next Q4 command enables the combined experiment. For the single-path control, keep only `BADGER_PROFILE` and `BADGER_COMPACT_DELTA` and the same command arguments.

```sh
BADGER_PROFILE=1 BADGER_COMPACT_DELTA=1 BADGER_DFLASH_TREE=1 \
  BADGER_DFLASH_TREE_ROWS=16 BADGER_DFLASH_OVERLAP=1 BADGER_GROUP_FORK=1 \
  BADGER_CHAIN_EXPERTS=1 BADGER_SPLIT_HEAD=1 BADGER_DEFER_PATH=1 \
  BADGER_CALIBRATE=1 ./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp \
  --dflash2 "$HOME/.cache/badger-inference/flash-next-dflash2" \
  --verify-rows auto --paired-experts --m5-matmul heads --draft-q8 --draft-shortlist
```

The four switches below default to off. See the [measurements](RESULTS.md) before enabling them.

* `BADGER_CHAIN_EXPERTS` enables direct Metal encoding. The GPU compacts the selected experts and writes the indirect grid size. One threadgroup per active expert runs both M5 matrix projections for up to 16 rows, keeping the intermediate activations in threadgroup memory. This limits parallelism and can change generated text. Check for `Badger indirect expert dispatch active` in the log.
* `BADGER_SPLIT_HEAD` screens greedy Q8 target logits with five high bits. It recomputes full scores for every tile that could win for any row according to the error bounds. The packed copy adds about 636 MB and dense refinement can cost more than one full projection.
* `BADGER_DEFER_PATH` delays dense KV updates and recurrent checkpoint assembly until branch selection. Other branch state still uses separate caches.
* `BADGER_CALIBRATE` adjusts automatic primary depth using observed block times and acceptance by confidence and depth. The first timing at each width is excluded. Measurements expire when the worker exits. Branch selection still uses the existing policy.

### Direct Metal verification

Rebuild with `./native/flash-next/build`. The build installs a C++ encoder and a small MLX bridge in the isolated Swift package checkout. No system MLX installation changes. To run the experimental path on Flash Next Q4, use the following command.

```sh
BADGER_DIRECT_METAL=1 BADGER_PROFILE=1 BADGER_COMPACT_DELTA=1 ./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp \
  --dflash2 "$HOME/.cache/badger-inference/flash-next-dflash2" \
  --verify-rows auto --paired-experts --m5-matmul heads --draft-q8 --draft-shortlist
```

On eligible FP16 verification blocks with ten experts, Badger records the router, top-k selector, gate/up and down/combine kernels as one MLX operation when tracing each shape. The C++ encoder caches the four Metal pipelines and their argument bindings. On replay it binds the current inputs, allocates one scratch buffer with 256-byte aligned offsets and issues four dispatches through MLX's Metal command encoder. The stream retains the scratch allocation until the GPU finishes. Only the final residual goes back to the surrounding graph. Attention, recurrent state, vocabulary projection, DFlash2 and rollback still use the existing runtime.

With profiling enabled, look for `Badger direct Metal verification active: 4 dispatches` after generation starts. This message prints once per worker and includes the first scratch size. Unsupported kernel chains keep the regular MLX path. Trees above eight rows retain the existing attention-layer fallback unless `BADGER_GROUP_FORK=1` is also set. Remove `BADGER_DIRECT_METAL` to restore the default. See [the measured runs](RESULTS.md#direct-metal-verification).

### Wide expert grouping and GPU submission

Two independent experiments are available in the native Flash Next Q4 worker. Both default to off. See the [matched coding runs](RESULTS.md#wide-expert-grouping-and-gpu-submission) before enabling them.

- `BADGER_GROUP_FORK=1` routes the MoE following attention through the compiled verification path for 9–16 tree rows. Recurrent layers already use it. This keeps all ten experts and uses grouped gate, up and down projections when the layer supports them. It leaves smaller trees, single-path decoding, the original expert backend and reduced-expert mode unchanged. The projection and reduction order can change generated tokens.
- `BADGER_VERIFY_PIPELINE=1` calls MLX asynchronous evaluation after layer one and then every `BADGER_VERIFY_STRIDE` layers, leaving the last group for the output head. With 48 layers and stride 12, submission points are 1, 13, 25 and 37. With the original schedule and default stride 4, they are 4, 8, …, 48. These are host submission points. MLX can split each group across several Metal command buffers. Setting the stride to zero disables intermediate submissions under either schedule.

To reproduce the grouped tree run, add `BADGER_GROUP_FORK=1 BADGER_DFLASH_TREE_ROWS=16` to the [branching command](#experimental-branching-and-overlap). To test scheduling alone, add `BADGER_VERIFY_PIPELINE=1 BADGER_VERIFY_STRIDE=12` to the [single-path command](#recurrent-checkpoints).

### DFlash2 history lookup

For source edits and repeated text, try the following configuration after rebuilding the Swift worker.

```sh
BADGER_DFLASH_LOOKUP=1 BADGER_COMPACT_DELTA=1 BADGER_PROFILE=1 ./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp \
  --dflash2 "$HOME/.cache/badger-inference/flash-next-dflash2" \
  --verify-rows auto --paired-experts --m5-matmul heads --draft-q8 --draft-shortlist
```

The worker indexes only this request’s prompt and target-confirmed output. Without blending, a match of at least 16 tokens (24 with trimming, reranking or fewer experts) with a complete continuation can skip the neural draft for that round. The target verifies each proposed token as usual. After a mismatch the worker follows the target correction. A poor match suspends lookup for three rounds. The worker batches draft cache updates for up to 16 rounds and flushes pending features before the next neural draft or prefix snapshot. Profile logs include lookup attempts and accepted tokens. Omit `BADGER_DFLASH_LOOKUP` to disable the index. `BADGER_FLASH_COPY=0` disables both this path and MTP copying.

For experiments with `--verify-rows auto` or `measured`, `BADGER_DFLASH_POWER` sets the exponent applied to draft probabilities before estimating acceptance. The range is 0.5 to 2.0. Lower values favor longer blocks. Keep the default 1.5 for the measured coding workload. Changing block widths can change text through floating-point rounding. See [throughput and acceptance results](RESULTS.md#dflash2-acceptance-and-splash).

### Recurrent checkpoints

The Swift DeltaNet kernel stages convolution and normalization for up to eight tokens together. Only the recurrent state update needs to run in token order. This uses three threadgroup barriers per block.

To try compact checkpoints, rebuild with `./native/flash-next/build` and run the following command.

```sh
BADGER_COMPACT_DELTA=1 BADGER_PROFILE=1 ./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp \
  --dflash2 "$HOME/.cache/badger-inference/flash-next-dflash2" \
  --verify-rows auto --paired-experts --m5-matmul heads --draft-q8 --draft-shortlist
```

For verification blocks of four to eight tokens with a checkpoint after the first token, each intermediate recurrent checkpoint stores two 128-element vectors and a scalar decay in FP32 per value head. A partial acceptance replays the retained updates from the original state. Full acceptance uses the final state directly. The original state must remain available until acceptance. Shorter blocks use full checkpoints. This setting is independent of compact agent prompts. Set `BADGER_COMPACT_DELTA=0` to use full checkpoints at every width.

To compare two patched versions of `MLXLMCommon/Models/Qwen4ExpKernels.swift`, run `python3 native/flash-next/verify_delta.py BEFORE.swift AFTER.swift` in a Metal-enabled MLX environment. The check compares FP16 outputs, FP32 states and every rollback position with packed and separate projections. The isolated kernel timings exclude replay. See [HTTP results](RESULTS.md#recurrent-checkpoints) for end-to-end measurements.

### Experimental Swift Metal kernels

Rebuild with `./native/flash-next/build` and start with the paired expert path alone.

```sh
./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --dflash2 "$HOME/.cache/badger-inference/flash-next-dflash2" \
  --verify-rows auto --paired-experts
```

These options require native Swift Q4 DFlash2 with grouped routing. The worker confirms the selection at startup. Omit the options to restore the original kernels.

| Option | Scope |
|---|---|
| `--m5-matmul draft` | Use Metal 4 tensor multiplication for the DFlash2 vocabulary projection. Leave target math unchanged. |
| `--m5-matmul heads` | Use tensor multiplication for both draft and target vocabulary projections. |
| `--m5-matmul full` | Also use tensor multiplication for eligible recurrent projections of six through eight rows. Includes wide packing. Incompatible with `--activations int8`. |
| `--m5-experts` | Group all tokens routed to each Q4 expert and evaluate gate, up and down projections with M5 tensor operations. Also covers the shared Q8 expert. Choose this or `--paired-experts`. |
| `--draft-q8` | Pack eligible DFlash2 draft projections to affine Q8 in RAM during startup. Keeps the draft files and target weights unchanged. |
| `--draft-shortlist` | Use an M5 draft vocabulary of 65,536 common IDs and the last 288 IDs, including all control tokens. Requires `--m5-matmul`. The target still scores the full vocabulary. |
| `--paired-experts` | Pairs tokens that selected the same routed expert. A SIMD group computes both Q4 gate and up projections for each pair. Each token keeps its original route order and activation slot. Unpaired routes use the usual path. |
| `--wide-verify` | Extends the packed recurrent input projection from five to eight rows. This can change rounding and output tokens. |
| `--activations int8` | Quantizes input activations in groups of 64 for eligible Q8 recurrent projections during verification. The output projection supports three through eight rows. The input projection uses the packed width limit. Products accumulate in INT32 before affine correction. The draft, prefill, routed experts and vocabulary projection retain their original precision. Output can change. |

The INT8 path uses ordinary Metal arithmetic. It does not use M5 tensor operations. With Splash use `--activations auto` for its separate prefill implementation. See the [kernel measurements](RESULTS.md#swift-verification-kernels).

Run `python3 native/flash-next/verify_int8.py` with MLX and NumPy to compare quantization and affine projections against a CPU reference. Run `verify_routes.py --kernels PATH` with the patched `Qwen4ExpKernels.swift` to check paired gate and up outputs.

### Shared expert reads and projection fusion

The following switches are independent and off by default. Add either or both to the [compact checkpoint command](#recurrent-checkpoints) or the [tree command](#experimental-branching-and-overlap).

- With `--paired-experts`, `BADGER_MOE_REUSE=1` lets four tokens share the same Q8 gate and up weights for the always-active expert in blocks of eight to sixteen rows. The router finds each Q4 partner while ranking the routes. Unsorted calls, smaller blocks and the alternative contiguous layout keep their original paths.
- `BADGER_FUSE_RECURRENT=1` combines the 6,144-to-2,560 Q8 recurrent output projection and the update of four residual streams during checkpoint and tree verification. It preserves the FP16 rounding step before the residual multiply and leaves normalization unchanged. This is opt-in for FP16 rows with affine group-64 weights, from three rows through the configured projection limit. INT8 and M5 matrix projection paths retain their separate update. To reproduce the [comparison](RESULTS.md#recurrent-projection-and-residual-update), add `BADGER_DIRECT_METAL=1` to the [single-path command](#persistent-verification-and-draft-lookahead), then toggle recurrent fusion. Check both gate layouts with `python3 native/flash-next/verify_recurrent_inject.py --kernels /path/to/patched/Qwen4ExpKernels.swift --bench` in an MLX environment.
- `BADGER_FUSE_MIX=1` folds the scaled SiLU into the FP16 store of the Q8 hyperconnection down projection. The up projection reads the first 320 columns directly. Any four injection columns remain unmodified. The original grouped RMS normalization stays in place. The optimization applies to eligible three-to-eight-row blocks, extending to sixteen in tree mode.

To check the embedded Metal kernels, point `KERNELS` at the patched `MLXLMCommon/Models/Qwen4ExpKernels.swift` in the build checkout and run the following commands with MLX on Metal.

```sh
python3 native/flash-next/verify_routes.py --kernels "$KERNELS" --bench
python3 native/flash-next/verify_mix.py --kernels "$KERNELS" --bench
```

The [measurements](RESULTS.md#shared-expert-reads-and-projection-fusion) separate projection time from HTTP throughput.

### M5 tensor multiplication

```sh
./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --dflash2 "$HOME/.cache/badger-inference/flash-next-dflash2" \
  --verify-rows auto --paired-experts --m5-matmul heads
```

Requires macOS 26 or newer and an Apple GPU supporting family 10. This path uses Metal Performance Primitives `matmul2d` on the GPU. It expands 64-element affine Q8 groups into FP16 register tiles and accumulates in FP32. A SIMD group handles 32 output channels and pads unused activation rows with zeros. Eligible blocks have three to eight rows. Other shapes retain the existing implementation. Prefill, the recurrent state update and routed Q4 expert math are unchanged.

All modes can change draft proposals. The heads and full modes also change target rounding. To compare with the reference, omit `--m5-matmul` and keep other options identical. See the [M5 measurements](RESULTS.md#m5-tensor-multiplication).

Run `python3 native/flash-next/verify_m5.py` with MLX and NumPy on an M5 to compare sampled output channels with a CPU reference. Add `--bench` for isolated timings. Set `BADGER_TEST_M5=1` alongside `BADGER_TEST_FLASH_Q4` and `BADGER_TEST_DFLASH2` to include draft and full modes in live replay and cache tests.

### Expert grouping and draft experiments

Set `BADGER_Q4_CONTIGUOUS=1` with `--paired-experts` to try the experimental Q4 layout. Leave the variable unset for the faster measured coding configuration. In the experimental path the router finds the rank and next candidate in one scan. It pairs adjacent routes only when the expert IDs match. At five to eight verification rows the gate and up kernels assign consecutive projection rows to each routed Q4 entry. Smaller blocks and the shared Q8 expert keep the interleaved layout.

To compare the two paired layouts, set both paths below to the current patched `Qwen4ExpKernels.swift`. You can also supply an older baseline with the same paired route encoding and eight-feature down kernel.

```sh
python3 native/flash-next/verify_routes.py --bench --baseline "$OLD_KERNELS" --kernels "$NEW_KERNELS"
```

The benchmark alternates versions over eight weight banks and checks the final FP16 output. It measures the gate, up and down projections including the fused combine. Routing and allocation of the weight banks happen before timing. Compare with the [full coding runs](RESULTS.md#paired-q4-routing).

Use `--m5-experts` with the native DFlash2 worker to evaluate the grouped path. The router stores each token’s selected slot in four bits per expert. Only the first occurrence launches useful matrix work. Four SIMD groups split the reduction over 64-element chunks and combine FP32 partials before activation. The final mix uses the original ten logits in their original order. Grouping saves weight reads on overlapping routes, but partially filled tiles and an extra combine pass cost time.

Run `python3 native/flash-next/verify_m5_experts.py` with MLX and NumPy on an M5 to check synthetic routing, sampled expert projections, shared gates and the final mix against separate reference operations.

To try the smaller draft while keeping paired experts, run

```sh
./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --dflash2 "$HOME/.cache/badger-inference/flash-next-dflash2" \
  --verify-rows auto --paired-experts --m5-matmul heads --draft-q8 --draft-shortlist
```

The draft can miss uncommon identifiers or non-English text more frequently. The target corrects rejected proposals. Different verification widths and tensor rounding can change generated text. The [paired benchmark](RESULTS.md#grouped-experts-and-draft-bandwidth) reports both initial and warm timings.

### Target verification

The target exposes the mean residual stream after layers 5, 15, 25, 35 and 45 (zero-based). The BF16 draft keeps 2,048 committed positions, uses noncausal attention over the anchor and seven mask rows, and selects a greedy path from 16 candidates per position. The target checks the selected rows together using all ten routed experts. On disagreement it discards the speculative suffix and supplies its own next token. Target and draft state are restored together at live prompt and generation checkpoints. Disk prefix reuse, intermediate prefill checkpoints and adaptive MTP are disabled in this mode. DFlash2 history lookup is optional.

Use one request at a time with Swift Q4 auto placement. Explicit MTP depth, approximate verification, ANE, MLX batching and SSD expert paging are incompatible. This implementation does not use Splash at runtime.

## Q8 with SSD expert paging

Build with `./native/flash-next/build` and register the local checkpoint once. Keep only one inference engine running.

```sh
./badger auto-add "$HOME/.omlx/models/mlx-community/Qwen3.8-Flash-Next-oQ8e-mtp" --ram-gb 100
q=mlx-community-Qwen3.8-Flash-Next-oQ8e-mtp
./badger plan "$q"
./badger verify "$q"
./badger serve "$q" --vscode --mtp-depth 4
```

The Q8 worker requires an explicit slot count from Badger and confirms it in the startup handshake. The 194.9 GB checkpoint includes unused vision weights. Of the 193.96 GB text and MTP tensors, the 100 GB plan with 65,536 total context reserves 8.05 GB for KV and scratch. Fixed weights take 8.01 GB. Each additional expert per layer costs 48 × 5,222,400 bytes. With enough available RAM the worker preloads 334 of 512 rows in each layer (83.73 GB). The remaining 44.62 GB of experts and all 57.60 GB of n-grams are SSD backed. All figures are decimal GB. The target is a planning budget. Monitor the worker's physical footprint as Metal memory may be absent from RSS.

The Swift pager uses MLX-owned shared buffers. External no-copy allocations bypass MLX wiring and caused severe compression during testing. The loader retains packed Q8 weights and converts BF16 scales and biases to FP16. The target reads all ten selected experts. A large prefill sorts resident routes first, partitions by available slots and restores the original route order. Replacement excludes the current group and waits for its predecessor's output. A failed read stops the worker. The draft head stays resident.

Q8 defaults to adaptive MTP up to four, shortlist drafting and strict verification. Sparse attention, parallel mapped PLE lookups and prefix caching remain enabled. Q8 uses Metal gatherQuantizedMM and explicit CPU routing boundaries. Whole-layer compiled traces and the fused Q4 expert decoder cannot handle cache misses. Approximate five-expert verification and PLE preload are disabled for Q8. Long cold prompts may read tens of GB per prompt chunk. The Swift log's Q8 cumulative counters report unique expert hits and loads per group. The generic Python row counters do not track Swift reads.

## Q4 controls and measurements

## Run from the repository root

The installed binary is ready to use. For a clean checkout, install Xcode and the standard Badger dependencies and run `./native/flash-next/build`. It resolves the pinned Swift packages and patches a private checkout under `native/.build-flash-next`. The Coder and DFlash workers have separate builds.

Create the profile once, skipping this step if `./badger list` already shows the alias.

```sh
./badger auto-add "$HOME/.omlx/models/Jundot/Qwen3.8-Flash-Next-oQ4e-mtp" --ram-gb 100
```

Stop other large model workers before loading. Keep the checkpoint in place while running.

```sh
./badger plan Jundot-Qwen3.8-Flash-Next-oQ4e-mtp
./badger verify Jundot-Qwen3.8-Flash-Next-oQ4e-mtp
./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --mtp-depth 4 --vscode
```

Select **Jundot-Qwen3.8-Flash-Next-oQ4e-mtp (Badger)** in a new VS Code chat. Reload the window if the profile is missing. Use `./badger status Jundot-Qwen3.8-Flash-Next-oQ4e-mtp` in a second terminal. Stop with Ctrl-C. To remove the VS Code registration use `./badger vscode Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --remove`.

For a one-shot run with the server stopped, use `./badger run Jundot-Qwen3.8-Flash-Next-oQ4e-mtp "Write a Swift stack" --tokens 256 --mtp-depth 4`. Depth zero uses greedy target decoding, one uses the library's single draft step and two through six enable Badger block verification.

## Experimental fast verification

The normal launch keeps ten experts and requires every accepted proposal to match the target's top token. A packed projection lets the recurrent Metal kernel read QKV and the three gates from one buffer during short verification blocks. This optimization runs in both modes. It leaves the original checkpoint files alone.

For a speed and quality tradeoff, stop the current worker and run the following from the repository root.

```sh
BADGER_FLASH_FAST=1 BADGER_DRAFT_HEAD=shortlist BADGER_PROFILE=1 ./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --mtp-depth 4 --vscode
```

The alias and port stay the same. Choose **Jundot-Qwen3.8-Flash-Next-oQ4e-mtp (Badger)** in a new VS Code chat. The startup log says `Approximate Flash Next verification enabled`. To restore strict verification, stop the worker and restart without `BADGER_FLASH_FAST`.

* The optional mode uses the five highest-scoring routed experts out of the usual ten and renormalizes their weights during block verification. The shared expert remains active. Prompt processing and the MTP head keep their original routing.
* A proposed ordinary token can win if the five-expert target scores it within 1.5 logits of the top choice. This is roughly 22% or more of the top token's probability. The final bonus token always comes from the target. A mismatch involving a control token or a client stop ID always uses the target choice. The `relaxed` counter records accepted mismatches. Reducing the expert count can also change the target's own choices.
* This option can alter code, tool arguments and answers even with temperature zero. Use the default for fidelity checks. Review generated code and run its tests. The option requires grouped experts. Use MTP depth four to reproduce the measurements. Depths zero and one do not use the block verifier.
* `bench.py` reports the median, pooled rate and number of streams at or above 150 tokens/s. The pooled rate divides all visible tokens after the initial chunk by total time from first to last chunk. It excludes prompt processing and tool execution. See [measured results](RESULTS.md) for the separate VS Code test.

## Verification controls

The Metal expert kernel loads an eight-element input and its sum once for two shared-expert rows. Sparse attention walks contiguous positions of one selected KV block at a time, clipping the last partial block without changing attention order. Neither change removes routes or alters the context window.

The worker submits independent GPU work during mapped embedding reads. Set `BADGER_OVERLAP_ROWS=0` before launch to disable the early submission. On snapshot rounds, it also schedules the draft graph before copying committed checkpoint state. Cache trimming still waits for the proposed IDs.

For VS Code Agent, compact mode is on by default for both Q4 and Q8. It asks for reusable code, direct edits and focused checks without a source token target or file-count preference. It keeps the user prompt, requested file structure, tools and verification requirements intact. It applies only to tool-enabled chats. Plain chat is unchanged. Use `--no-compact-agent` to disable it or `--compact-agent` to enable it explicitly.

```sh
BADGER_PROFILE=1 BADGER_ADAPTIVE_MTP=0 ./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --mtp-depth 4 --compact-agent --vscode
```

If a trusted local jsdom package is already installed, set `BADGER_AGENT_JSDOM` to its absolute package directory before starting the compact server. The adapter checks for `package.json` and includes the location in tool-enabled Flash Next system guidance. The editor retains control over running tests. This avoids package discovery when the agent uses the hint. Simulated DOM tests cover behavior, not visual rendering. Keep test dependencies outside the generated application. Record this setting and any approval waits when comparing trials.

To advertise [local-dom.cjs](local-dom.cjs) instead of raw jsdom, create a launcher
from the repository root. Point it at a trusted, locally installed jsdom package.
The launcher contains absolute paths. Regenerate it if the checkout or jsdom moves.

```sh
mkdir -p "$HOME/.config/badger-inference"
helper=$(mktemp -d "$HOME/.config/badger-inference/dom.XXXXXX")/open.cjs
node native/flash-next/local-dom.cjs /absolute/path/to/jsdom > "$helper" &&
BADGER_AGENT_DOM_HELPER="$helper" BADGER_PROFILE=1 BADGER_ADAPTIVE_MTP=0 \
MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS=500 \
./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --mtp-depth 4 --compact-agent --vscode
```

Use only with reviewed local code. This runs
the project's classic scripts in jsdom and is not a security sandbox. From the
project root, the helper checks relative CSS and JS references and rejects
inline styles and scripts. It evaluates JS in document order, with no automatic
resource loading. It does not emulate module loading, layout or native dialogs.
The agent must still write interaction assertions. The server never executes
the helper. Run its tests from the repository root with
`BADGER_AGENT_JSDOM=/absolute/path/to/jsdom node --test tests/local-dom.test.cjs`.

On an invalid Flash tool call the adapter leaves the system prompt and previous
turns intact. It appends labeled validation feedback as a separate user-role
turn for the internal retry. This keeps earlier prefix checkpoints eligible.
Only validated calls go to the client. No retry is made after streaming content.

To measure the effect of feedback placement, stop the active model first.
With the Badger Python dependencies available, run from the repository root.

```sh
PYTHONPATH="$PWD:${PYTHONPATH:-}" BADGER_PROFILE=1 \
python3 native/flash-next/check_prefix.py \
  "$HOME/.omlx/models/Jundot/Qwen3.8-Flash-Next-oQ4e-mtp" --retry-only
```

This Q4 test primes an in-memory prefix with a synthetic long tool result.
It compares identical feedback text in the system header and in a separate
turn, then compares the warm suffix output IDs to a cold reference.
Keep compact mode environment settings identical when comparing runs.
Different prefill chunk boundaries can change greedy output, so report
any mismatch along with time to first token.

Q4 draft depth is fixed by default. To experiment with a variable depth, launch from the repository root.

```sh
BADGER_ADAPTIVE_MTP=1 BADGER_PROFILE=1 BADGER_DRAFT_HEAD=shortlist ./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --mtp-depth 4 --vscode
```

Depth starts at the requested maximum. Two consecutive rounds with less than half the proposals accepted reduce the depth by one, down to two. Two successive fully accepted rounds increase it by one, up to the requested limit. A short tail is excluded from learning. The history resets for each request. `Flash depth counts` shows the number of rounds by actual proposed length, including short tails. Depth zero and one bypass this controller. A different width can change floating point reductions and greedy output even with strict verification. This flag is independent of the approximate five-expert mode.

Use the following checks with a saved copy of the preceding patched kernel source and a newly patched checkout. The kernel tests require the local MLX Python environment with Metal. The controller test needs Swift.

```sh
python3 native/flash-next/check_depth.py
python3 native/flash-next/verify_routes.py --kernels "$NEW_KERNELS" --baseline "$OLD_KERNELS"
python3 native/flash-next/verify_attention.py "$OLD_KERNELS" "$NEW_KERNELS"
```

## VS Code context and replies

The Jundot Q4 checkpoint declares 262,144 tokens. The Swift worker supports 131,072 tokens total. The 128K profile reserves 16,384 for each reply and 114,688 for formatted input. VS Code receives 106,496 input plus 16,384 output. The remaining 8,192 tokens cover differences in tool schemas and chat formatting. Badger honors smaller client caps. The maximum configurable reply is 32,768 tokens with a corresponding reduction in input space.

The native Swift worker still accepts 8,192 output tokens per command. For longer replies Badger sends the original prompt plus every generated token ID back to the same worker when a chunk fills. The parser and usage meter stay open across chunks. EOS, cancellation and a complete tool call end generation. An unfinished tool call at the overall output limit still fails validation. No partial file write is sent to the editor.

Existing profiles keep their saved budgets. To upgrade, stop the idle server, set `"input": 114688` and `"output": 16384` in the appropriate entry of `~/.config/badger-inference/models.json`, then restart with `./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --mtp-depth 4 --vscode` for Q4. For this Q4 profile use `"ram_gb": 95` and `"ple_ram_shards": 0` to keep the 32 GB n-gram table SSD-backed. The full KV estimate is 3.22 GB. The 95 GB target is a planning limit. Run `./badger plan Jundot-Qwen3.8-Flash-Next-oQ4e-mtp` to inspect the estimated working set. A 64K worker requires a rebuild with `./native/flash-next/build` before using a 128K profile. Check the installed Q4 binary with `native/.build-flash-next/BadgerSwift --limits`. Checkpoints without a declared context window retain the 32,768-token cap.

For an Agent regression test use [the pricing-page prompt](../../docs/benchmark-pricing-page.txt) in a fresh workspace. Check the logged output limit, actual tool completions and all three files. A 200 response alone only proves the stream opened.

If VS Code still shows 33K, refresh with `./badger vscode Jundot-Qwen3.8-Flash-Next-oQ4e-mtp` and reselect the model. Previously failed requests do not restart automatically. Retry the failed turn after checking which edits already completed. For a request beyond the new limits, compact the conversation or open a new chat. The server's rejection message reports actual formatted input and requested output counts.

### Agent tools

Compact Flash Next asks the agent to keep shared values consistent across repeated components. With OpenCode's `write` tool, Badger also checks linked HTML and JavaScript in confirmed writes from the same turn. For example, a loop that reads `Number(row.dataset.unitCost)` on every matching row can produce `NaN` if only some rows declare `data-unit-cost`. The [source check](../../badger_inference/adapters/source_checks.py) can add a warning alongside the write result in model context. It recognizes a limited set of literal selectors and direct reads. It does not open files, run code, change generated files or replace the requested verification.

Compact Qwen [checks the order of tool calls](../../badger_inference/adapters/agent_checks.py) for explicit verification instructions. When a new file creation task gives a one-time check and a separate repair command, Badger can withhold an immediate check and ask the model to create the files first. This also covers an initial shell denial listing the check as an allowed command.

If the user supplied a verification command on its own line and an explicit stop condition, Badger can stop further tool calls when the last result unambiguously confirms that condition. A failed retry needs a matching retry number. The agent can still report the outcome in text. Required tool calls, ambiguous results and new user requests remain under the usual dispatch rules.

For an existing installation, restart the server with `--vscode` or run `./badger vscode Jundot-Qwen3.8-Flash-Next-oQ4e-mtp` after restarting. Open a **new Agent chat** with **Jundot-Qwen3.8-Flash-Next-oQ4e-mtp (Badger)** and keep manual permissions. To receive code in chat, select Ask or request a code block without workspace changes.

VS Code sends available tools with the request. Badger passes their schemas to the checkpoint template, validates the generated function name and arguments, then returns one structured call. VS Code manages approval, execution and results. Badger never runs the proposed command. Check the tool result or file diff before relying on the model's summary.

With automatic tool selection, Flash Next can retry an invalid call once before sending it to the editor, even after streaming a progress message with thinking off. For invalid arguments, Badger tells the model which required fields are missing and lists the declared field types without repeating the rejected values. If the feedback would exceed the input limit or the second call fails validation, Badger stops. It never retries a call already sent to VS Code.

If literal `<tool_call>` markup appears, check that the server log reports a positive tool count for the Agent request. An older registration can send zero tools. Refresh the registration and start a new chat so that old XML is absent from the history. A request with `tool_choice: "none"` disables calls even when the client lists functions.

## Reuse between Agent requests

With MTP depths 2 through 6 the worker keeps one branch of token IDs and model state in memory. It searches for an exact common prefix, rewinds the attention and indexer caches, restores convolution, recurrent and n-gram state together, then processes the suffix. The MTP head needs the following token as input, so it rewinds one position further and pairs the saved feature row with the actual next token. A repeated prompt can use its saved next prediction directly.

The worker keeps up to 32 intermediate checkpoints plus the end of a shared header, one longer boundary for a nested retry, a point near the end of the prompt, the prompt itself and a rolling checkpoint during generation. It records only accepted target inputs. A changed token excludes every checkpoint beyond that position. If the cache offsets disagree, the worker starts over. Restarting clears the live branch. A disk checkpoint can restore long matching prefixes. Requests are serialized and unrelated chats can evict each other.

Compact tool requests sort functions by name so discovery order alone does not invalidate the header. The Swift worker takes a checkpoint about every 64 committed tokens for the first 384 generated tokens, then returns to the ordinary 192-token interval. It retains one earlier generated checkpoint in case the editor reformats the last arguments. Strict target verification and exact prefix matching still apply.

In a Q4 run of `check_prefix.py --long` with depth 4 and disk reuse disabled, two synthetic follow-ups needed 16 and 29 fresh prompt tokens in agent mode versus 150 and 95 with ordinary checkpoints. Both matched the cold continuation for 12 tokens. This measures prompt reuse on synthetic branches. Measure wall time and first-pass success separately on real agent tasks.

* `BADGER_PREFIX_CACHE=0` disables cross-request reuse. Use this when comparing cold prompts or when prompt state should be released between requests.
* `BADGER_PREFILL_STEP=2048` sets the maximum target prefill chunk. Accepted values range from 512 to 2048. The draft still uses up to 512 tokens. Different chunk boundaries can change floating-point rounding and occasionally the greedy continuation.
* `BADGER_PARALLEL_ROWS=0` restores serial gathers for the mapped embedding table. Large prefill chunks use up to 64 independent token ranges. For verification blocks of two to eight positions, each token uses four disjoint ranges of hash heads so several mapped pages can be read concurrently. This scheduling change preserves the original row addresses and packed values.
* `BADGER_PROFILE=1` adds target prefill time and MLX allocation statistics. In each `Flash prefix` line, `common` counts matching IDs, `reused` is the restored target position, `fresh` is the suffix length and `draft` is the restored MTP position. The Python expert-cache counter measures a different operation.

### Cold prefill on Q4

For a long request with zero restored tokens, the Swift worker packs the next chunk's mapped n-gram rows on a CPU queue while Metal processes the current chunk. Only one chunk is queued. The worker checks every token ID, including the preceding two tokens, and the hash parameters before consuming the bytes. A mismatch triggers a synchronous gather. The MLX operations, precision, target verification and 32 GB mapped table stay unchanged. Short prompts, partial cache hits, decode and paged Q8 use the existing gather path.

* Set `BADGER_PREFETCH_ROWS=0` to disable lookahead. With `BADGER_PROFILE=1`, the `Flash rows` line reports hits and seconds spent waiting for packed data, including synchronous gathers. It excludes reading IDs from MLX and GPU dequantization.
* Badger requests Metal residency every 500 ms on both Flash Next variants to reduce the risk of memory compression during idle time. This can keep more memory resident between requests. Set `MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS=0` to disable the refresh.
* To test an identical input with no prompt reuse, stop other engines, set `MODEL` to the local Q4 checkpoint directory and use a Python environment with Transformers. The direct worker bypasses the launcher, so pass the refresh setting explicitly.

```sh
export BADGER_DRAFT_HEAD=shortlist BADGER_FLASH_Q4_TARGET_BYTES=95000000000
export MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS=500
for ahead in 0 1 1 0; do
  BADGER_PREFETCH_ROWS=$ahead python3 native/flash-next/check_prefix.py "$MODEL" \
    --cold-input architecture.md --idle 55
done
```

Compare the continuation IDs and first-token times. Repeat with refresh set to zero to isolate the idle policy. Loading and the idle interval are excluded. Zero prompt reuse does not flush macOS file caches.

### Restartable Flash Next prefix cache

The Swift server uses one private disk checkpoint by default for strict MTP (depth 2–6). A prompt of at least 8,192 tokens can populate it. To run the configuration used for the VS Code trials, use the following command from the repository root.

```sh
BADGER_DRAFT_HEAD=shortlist BADGER_PROFILE=1 ./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --mtp-depth 4 --vscode
```

The shortlist affects draft selection. Target verification remains strict. Set `BADGER_FLASH_DISK_PREFIX=0` for RAM-only reuse or `BADGER_PREFIX_CACHE=0` to disable both. Neither flag deletes prior files. Standalone worker clients without the server handshake opt in with `BADGER_FLASH_DISK_PREFIX=1`. Approximate verification disables disk reuse.

The worker saves a single attention and indexer history plus shorter recurrent snapshots, including n-gram history and the last feature row. For a new long prompt it adds a boundary at the last multiple of 2,048 at least 1,024 tokens before the end, capped at 32,768. It saves after emitting the first eligible response. A queued request may wait for that write. Matching prefixes do not rewrite the file. An unrelated long chat can replace it.

At launch the worker checks model file identities, sizes and timestamps, worker binary identity, draft and expert settings, prefill step, checkpoint age and SHA-256 checksum. It stages valid data before reporting ready, so include startup time when measuring launch-to-answer latency. The first matching request restores only a prefix whose token digest matches. A live checkpoint wins unless disk saves over 2,048 additional tokens. The restored draft cache trails the target by one position. The remaining suffix always runs through the model. In the first log after disk restore, `common` is the verified checkpoint length, a lower bound on the true shared prefix.

**Privacy and storage.** Treat `~/Library/Caches/BadgerInference/flash-next-v1/` as sensitive. It stores model state derived from prompts and token hashes, without a plaintext transcript. It is local, user-only and unencrypted by Badger. It's independent of the SSD n-gram table. Tensor payloads are capped below 3 GB, with room needed for a temporary file during replacement. A checkpoint older than 24 hours is discarded on the next disk-enabled startup. To clear it manually, stop the server and remove that specific cache directory. Disabling the feature is appropriate on a shared account.

Run the offline regression with the server stopped, using a Python environment with Transformers installed. It starts two workers sequentially, tests restart, edited and shortened prompts, and truncates only its own temporary checkpoint.

```sh
python3 native/flash-next/check_disk_prefix.py ~/.omlx/models/Jundot/Qwen3.8-Flash-Next-oQ4e-mtp
```

To test on the full checkpoint, stop the server and unload any other large model. Run this from the repository root using Badger's Python environment.

```sh
BADGER_DRAFT_HEAD=shortlist BADGER_PROFILE=1 python3 native/flash-next/check_prefix.py \
  "$HOME/.omlx/models/Jundot/Qwen3.8-Flash-Next-oQ4e-mtp" --long
```

## Architecture

* Badger validates the 48-layer qwen4_exp text model, 512 experts, ten routes per token, embedded MTP head, and 128 PLE shards. The Python service handles local HTTP, tokenization and lifecycle. A persistent Swift worker runs the forward passes using MLX Swift and Metal.
* The checkpoint occupies about 107.7 GB. The worker maps the original 32.0 GB per-layer embedding (PLE) table. It computes two- and three-token indices and reads 16 selected compressed rows per token. macOS can retain touched pages. The 100 GB setting governs startup admission, with runtime headroom. It is not a hard RSS limit. Only auto mode is supported.
* The packed routed weights stay Q4 and shared projections stay Q8. Floating BF16 parameters are converted to FP16 in memory. The fused Metal kernels cover ten routed experts plus the shared expert and reuse Q8 projection rows across the verification block. Numerical differences can change greedy output versus oMLX. Check quality separately from speed.
* The draft head consumes accepted tokens and shifted hidden streams. By default, verification compares proposed tokens with target argmax in order, emits the matching prefix and first correction, and trims speculative attention entries. Recurrence and PLE history are restored from the checkpoint at the accepted position. At depths two through six, compatible requests share a bounded prefix cache. The worker logs proposal acceptance and wall time for draft and verification in seconds.
* `./badger verify` compares expert loading with the Python MLX reference. It does not check the custom Metal math. Use the integration checks and review generated text as well.

## Verification scheduling

During multi-token verification, Badger submits the current hidden state to MLX every four decoder layers. Metal can start the earlier layers while Swift builds later ones. The draft depth controls the number of proposed tokens independently.

Set `BADGER_VERIFY_STRIDE` when starting the server to change the group size. Values from 1 through 48 specify a layer count. Use 0 to defer evaluation to the final logits read. The field applies to this worker only. For a baseline run, stop the active server and use the command below.

```sh
BADGER_VERIFY_STRIDE=0 ./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --mtp-depth 4
```

Restart without the variable to restore the default. The server log shows the selected stride. Compare the same prompts with matching depth, buffer settings and power conditions.

## Grouped expert execution

The default is `BADGER_EXPERTS=grouped`. With fast verification off, the router selects ten of 512 experts per position. During short verification blocks the worker places gate and up projection tiles for the same expert near one another. This helps reuse cached weights. Activations go back to their original positions, and the weighted sum still uses score order. The setting leaves the weights, vocabulary and acceptance rule unchanged. Other shapes keep the previous selection path.

Use the commands below for separate launches from the repository root. Stop the previous server before each launch. The first command reproduces the original execution order. The second enables both grouped routing and the experimental draft shortlist. Use `BADGER_DRAFT_HEAD=original` to select the original Q8 draft head with grouped routing.

```sh
BADGER_EXPERTS=original BADGER_PROFILE=1 ./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --mtp-depth 4
BADGER_EXPERTS=grouped BADGER_DRAFT_HEAD=shortlist BADGER_PROFILE=1 ./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --mtp-depth 4
```

### Profiling and tuning paired Q4 experts

The [Metal profiler](tools/profile_experts.swift) runs the production gate/up and down kernel bodies with synthetic inputs. Set `KERNELS` to the patched `Qwen4ExpKernels.swift` in the Swift LM checkout. Run this from the repository root on a Mac with Metal.

```sh
swiftc -O native/flash-next/tools/profile_experts.swift -o /tmp/badger-profile-experts
for rows in 4 6 8 16
do
    for mode in base balanced balanced base
    do
        /tmp/badger-profile-experts "$KERNELS" "$rows" "$mode"
    done
done
```

Each token routes to five common experts and five unique experts. A Metal command buffer runs eight different weight banks. The reported time per bank is the median over eleven command buffers after two warmups. The bandwidth figure counts the distinct weight, scale and bias bytes once per bank. This measures useful weight throughput. Hardware counters would be needed to measure physical memory traffic. The profiler excludes routing, attention and host scheduling.

The `balanced` profile models both switches below. To measure each independently on the real Q4 worker, use the [single-path control](#experimental-m5-verification) with just one switch. Both default to off.

* `BADGER_BALANCE_PAIRS=1` with `--paired-experts` divides paired Q4 gate and up rows between the leader and its otherwise idle follower. Each SIMD group computes a single output row for both destinations. Unpaired groups still compute two rows. Explicit contiguous routing or four-token reuse takes precedence.
* `BADGER_NARROW_DOWN=1` assigns four output features per down-projection threadgroup at widths 2–8, doubling the group count. Other widths retain eight features per group. This affects the fused down path. The separate M5 expert kernels use their own layouts.

### Check the Metal router

Use Python with MLX and Metal available. The first command extracts the selected Metal code from `flash.patch` and compares its scores, winners and tile order with a CPU reference. The second adds a bitwise comparison of the grouped and original gate and up projections. It needs a patched Swift LM checkout from a source build. Replace the path with that checkout. Both checks use synthetic values without loading the model.

```sh
python3 native/flash-next/verify_routes.py
python3 native/flash-next/verify_routes.py --kernels /path/to/mlx-swift-lm/Libraries/MLXLMCommon/Models/Qwen4ExpKernels.swift
```

## Profiling the worker

Use one server at a time. The grouped, strict Flash Next server uses the shortlist by default. Set `BADGER_DRAFT_HEAD=original` for full Q8 draft selection. The standalone Swift worker still defaults to original. Add `BADGER_PROFILE=1` to get a per-request breakdown on stderr for MTP depths two through six.

```sh
BADGER_PROFILE=1 ./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --mtp-depth 4 2>flash-profile.log
```

Run the benchmark below from another terminal. Then aggregate the nine measured requests, excluding the short warmup.

```sh
python3 native/flash-next/summarize.py flash-profile.log --min-tokens 380
```

Omit the filter to include shorter requests, including VS Code chats. Keep separate logs for each engine setting. The server log can contain request metadata. The summary reads only the profile lines. The worker measures wall time after the first token. Draft includes prediction, materializing guesses and trimming provisional draft entries. Verify includes the target forward pass and waiting for the predicted IDs. Other time includes acceptance, cache updates, streaming IDs and loop bookkeeping. A GPU kernel trace is a separate measurement. A histogram bin at index 0 means no guesses were accepted. The last block can propose and validate tokens past the response limit. The throughput numerator includes only tokens actually emitted after the first. The HTTP benchmark measures visible text and can differ slightly.

### Experimental draft shortlist

Start the server with the following setting to try it. Stop the current worker first.

```sh
BADGER_DRAFT_HEAD=shortlist BADGER_PROFILE=1 ./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --mtp-depth 4 2>flash-shortlist.log
```

On first use the draft worker builds a Q4 copy of the common 65,536 output rows in memory, about 105 MB at group size 32. It selects one candidate per interleaved group of 256 IDs, rescores the 256 candidates with the original Q8 rows and also considers the special tokens. The target still verifies every position over the full vocabulary. The shortlisting pass can miss the usual draft winner. Check accepted lengths as well as draft time. The checkpoint files are unchanged. Restart with `BADGER_DRAFT_HEAD=original` or omit that setting to disable the experiment.

## Prompt-copy speculation

The Q4 Swift worker enables prompt copying by default for strict MTP depths 2–6.
Set `BADGER_FLASH_COPY=0` before starting the server for an MTP-only comparison.
The paged Q8 worker and approximate verifier skip copying. This feature operates
on the current request, independently of compact mode and prefix caching.

After eight emitted IDs match a span in the prompt, the worker proposes up to
seven following IDs. It considers the eight most recent occurrences and uses
up to 64 matching IDs to resolve repeated boilerplate. A full hit can continue
at the same source location if the target bonus also matches. Proposals stop
before the added-token range. Short spans fall back to MTP. After a match
with less than half its guesses accepted, the next three rounds use MTP.

The current token and proposals fit in the existing eight-row Metal kernels.
The target checks each prediction in order. The first difference supplies
the correction. The target cache commits the matched prefix and rolls back
the rest. The MTP cache advances only on verified shifted inputs, so the
draft head can resume across edits. The model can still choose a different
greedy continuation when a different batch width changes rounding.

With `BADGER_PROFILE=1`, the worker prints `Flash copy attempts=… accepted=…/…`
per request chunk. These are proposal counts, including any final verified
tokens beyond the output boundary. Use streamed token counts for throughput.
The depth histogram includes copy widths. Copy rounds do not change adaptive
MTP depth. The short coding benchmark below exercises mostly ordinary MTP.
To measure matching and correction separately, run this against the local
Flash Next server using the Python environment with tokenizers installed.

```bash
BADGER_BENCH_COPY=1 python3 native/flash-next/bench.py copy-results 4
```

The benchmark checks each 384-token output against a Python source prefix,
with and without one requested arithmetic change. Use the same command with
a different output name after restarting with copying disabled. Run
`python3 native/flash-next/check_depth.py` for CPU controller checks. With
other engines stopped, `BADGER_FLASH_COPY=1 python3 native/flash-next/check_prefix.py MODEL_DIRECTORY`
also covers cancellation during a copied edit and replay from a generated checkpoint.

## Reproduce the streaming benchmark

See [measured results](RESULTS.md). The installed worker uses 16 operations and 128 MB as the MLX command-buffer thresholds for Flash Next. The Coder worker keeps its existing settings. The verification kernel shares affine Q8 weights across three to seven rows of a short sequence for supported shapes. Other shapes use MLX.


Use the Badger Python environment with tokenizers available. With the server running, execute the following in a second terminal.

```sh
python3 native/flash-next/bench.py flash-results 3
python3 native/flash-next/smoke.py
```

On a bundled oMLX install, use the Python environment selected in the root badger script. The benchmark writes flash-results.json including generated text. It uses the local profile port and key, an arithmetic warmup and three rounds of HTML todo, Swift LRU and Python CSV. Each request has a 384-token cap. Visible throughput counts retokenized output after the first chunk over the first-to-last visible interval. End-to-end time includes prompt handling and the final stream marker. These are local API tests without editor context or tools. The cap can truncate code.

## Preload part of the n-gram table

Run `./badger set-ram Jundot-Qwen3.8-Flash-Next-oQ4e-mtp 112 --ple-shards 83` before restarting the server.
The 112 decimal GB admission budget includes runtime headroom. The 83 shards
add 20.75 GB (19.33 GiB) of packed weights to an approximately 70.8 GiB startup
footprint. macOS manages physical residency. This is not a hard memory lock.
The worker spreads the selected shards across the table, copies all three planes
before reporting ready, and reads the remaining 45 shards from the original mapping.
Check placement with `./badger plan Jundot-Qwen3.8-Flash-Next-oQ4e-mtp` while stopped. Restore the fully
mapped setting with `./badger set-ram Jundot-Qwen3.8-Flash-Next-oQ4e-mtp 90 --ple-shards 0` and restart.

### Verification and short edits

For the full Flash Next checkpoint the expert down projection uses eight consecutive output features per threadgroup. Each of the eight active lanes combines its own feature in the same expert order. This reduces repeated activation loads and threadgroup count. It leaves target expert selection and MTP acceptance unchanged. To compare two kernel sources extracted from the patched MLX Swift LM checkout, run the following command in the MLX Python environment.

```sh
python3 native/flash-next/verify_down.py /path/to/old/Qwen4ExpKernels.swift /path/to/new/Qwen4ExpKernels.swift
```

The script compares FP16 outputs bit for bit across token counts, routing overlap and expert counts. Its isolated dispatch timings use repeated weights. Measure full model requests separately before drawing speed conclusions.

For short user edits the RAM cache retains one previously matched tail checkpoint alongside the most recent tail. It is eligible only after a match of at least 512 tokens with at most 256 fresh positions. This protects the recurring prompt boundary from being overwritten when a new short suffix changes the next boundary. The usual exact token comparison, invalidation on earlier edits, and one-position draft shift still apply. Run `check_prefix.py` to exercise alternating edits.
