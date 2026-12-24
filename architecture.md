# Badger inference architecture and model porting guide

Badger runs one local mixture-of-experts (MoE) checkpoint per server on Apple Silicon. Start a port by answering two questions. **Can the active text model and its runtime fit in unified memory? Where does a real request spend its time?** Muse Spark needed a way to avoid loading every expert. Qwen3-Coder-Next already fit, so it benefited from reducing GPU work per generated token.

This guide covers the design choices and the evidence behind them. For the exact tensor read path, see [loader internals](docs/architecture.md). For runnable settings, see [configuration](docs/configuration.md) and [VS Code setup](docs/vscode.md).

## 1. Choose a path before optimizing

| Checkpoint or symptom | Start here | What must be true |
|---|---|---|
| Supported MoE fits in memory | Python MLX resident mode | Full banks, runtime and context fit with headroom |
| Full MoE exceeds RAM | Python MLX hybrid mode | Base network, staging and a useful working set fit. Routed rows can be read independently |
| Unknown model family or packing | Inspect headers and find the reference implementation | Model math, tensor layout and tokenizer must be understood before adding a registry entry |
| Dense model or inseparable expert weights | Use a compatible reference runtime | Badger's routed expert paging requires sparse selection. A dense port needs a different loading strategy |
| Long pause before first text | Profile tokenization, prompt length, prefill and prefix reuse | Measure a fresh prompt and a changed suffix separately |
| Slow generation after first text | Measure GPU execution, synchronization, expert reads and verification | Establish a correct baseline at the intended context length |

### What has actually been exercised

| Family | Working path on the test Mac | Constraints to preserve |
|---|---|---|
| Muse Spark Open 816B A42B | Custom text tower, grouped hybrid prefill, Ask and tools | Mixed precision, 62 layers, 8 of 256 experts selected per layer, Muse recipient format |
| Qwen3-Coder-Next 8-bit | Python resident and hybrid, optional resident Swift + Metal, Ask and tools | Interleaved attention and recurrent layers, shared expert, native XML tool protocol |
| DeepSeek V4 Flash | MLX-VLM text bridge, hybrid Ask and streaming | Family prompt encoder, limited SwiGLU and MXFP8 base projections |
| GLM 5.3 Flash | MLX-VLM text bridge, hybrid Ask and streaming | Mixed 2/3-bit expert layouts and family-specific thinking delimiters |

The tested DeepSeek and GLM paths reset request state and omit vision, MTP and tools. A filename containing `mtp` does not enable speculative decoding. Qwen3 MoE, Mixtral and GLM4 MoE have experimental registry entries. Validate each checkpoint separately. See [DeepSeek and GLM checks](docs/deepseek-glm.md) for the exact downloads and observed errors.

## 2. Follow one request

```text
VS Code or HTTP client
  -> loopback server, authentication, alias and context checks
  -> model-specific prompt, tool history, tokenizer and stop IDs
  -> one execution path selected at startup
       Python MLX resident   -> complete banks, original expert IDs
       Python MLX hybrid     -> router, row cache, SSD misses, compact banks
       Swift resident        -> persistent worker, MLX graphs and Metal kernels
  -> token IDs, incremental decoding and tool validation
  -> streamed text or structured tool call
  -> client executes an approved tool and returns its result on a new turn
```

The [server](badger_inference/server.py) owns the client protocol. The [Python engine](badger_inference/engine.py) and [Swift bridge](badger_inference/swift.py) provide separate execution paths. Swift receives token IDs and owns the model, GPU scheduling, generation and cache state. Python still renders the prompt and streams responses. Both paths use MLX. A speed comparison between two configurations cannot isolate the programming language.

**Keep three caches distinct.**

| Cache | Key and contents | Correctness rule |
|---|---|---|
| Hybrid expert rows | Layer, bank and expert ID, including scales and biases | Eviction changes I/O only. Remap every selected ID consistently |
| Prompt checkpoints | Exact token prefix and the state needed to continue | Restore attention and recurrent state at the same boundary. Recompute on a mismatch |
| Speculative state | Target trial state and draft context for the current continuation | Commit only accepted positions. Discard or repair the rejected suffix |

The Python path reuses a prefix when all relevant caches can be trimmed. The Swift worker can snapshot recurrent state too. It retains up to six checkpoints subject to a combined 114,688-position bound. A new chat can reuse stable system and tool tokens. Restarting the worker clears those snapshots. No generated answer is cached. If adding mutable adapters or templates, scope state to the exact model and tokenizer configuration.

## 3. Size the model from the files

Read `config.json`, tokenizer assets, the chat template, the safetensors index when present, and each referenced header. Separate indexed bytes, active text weights, non-routed weights and routed banks. Distinguish GB (10⁹ bytes) from GiB (2³⁰ bytes). Parameter count and a marketing bit width alone are poor RAM estimates.

The [planner](badger_inference/planning.py) uses these startup estimates. All quantities below are bytes. The KV estimate assumes two 16-bit vectors per KV head per position.

```text
usable   = min(target, currently available, physical RAM - 8 GiB)
KV       = 4 × KV heads × head dimension × attention layers × (input + output limit)
resident = active weights + KV + 6 GiB
hybrid   = base weights + max(12 GiB, floor(active weights / 25), KV + 4 GiB)
```

For Qwen3-Next the planner counts full-attention layers using the configured interval. Revisit this estimate for latent attention, sliding windows, additional recurrent state, different cache precision, or extra draft models. Measure peak memory, swap and pressure during the longest expected request. A target is a budget, not a promise of physical residency.

`auto` selects resident when it fits, otherwise hybrid when feasible. It refuses startup when the selected minimum exceeds usable memory. Selection happens once. Changing the hybrid target adjusts cache capacity. Switching execution modes requires a restart. `--swift` requires resident Qwen3-Next and cannot fall back to SSD paging.

On the test Mac the example limits produced resident estimates of 92.00 GB for Qwen and 279.18 GB for Muse. At a 100 GB target with enough free memory, the same planner chose resident for Qwen and hybrid for Muse. Inspect both without loading weights.

```sh
./badger plan qwen-coder --ram-gb 100
./badger plan muse-spark --ram-gb 100
```

For a running hybrid Muse instance, `./badger set-ram muse-spark 80` changes the saved target to 80 decimal GB. Use `./badger status muse-spark` to inspect the running process. A resident worker uses its startup budget until restarted.

### Worked example — Muse Spark at a 100 GB target

The [long prompt and paging tests](native/muse/PAGING.md) show which improvements transferred to VS Code. For a causal model, the next layer can process the first output tile before the current layer finishes later tiles. Stage only rows selected by the actual next router in a private buffer. Join the reads before reuse and avoid applying that tile to the attention cache twice. Test both execution orders with identical inputs. Compare final logits, every KV tensor and all offsets, then repeat the workload in the editor with a fixed warm-up sequence.

The [earlier Muse guide](native/muse/README.md) covers the native reader and draft verification. With the same 100 GB target, seven local requests improved from 4.60 to 5.87 pooled visible tokens/s. First-run decode fell from 4.19 to 3.65. Separate shared-prefix edits from new code, and report total request time beside decode speed.

Use a private staging buffer for predicted experts. Confirm the layer and selected ID before installing a row. Bound the size of routing history. On a miss, run the same expert that the unmodified model selected. Verify drafts with a causal target pass and roll back every rejected KV entry. For each port, remeasure the per-layer working set and check exact tensor shapes and quantization before enabling a specialized kernel.

The checkpoint contained 260.260 GB of indexed tensors, including 10.615 GB of base weights and 249.645 GB of routed experts. The experts used 2-bit groups of 64 with scales and biases. Other projections used different precisions. The whole checkpoint stayed on SSD. RAM held the base, runtime, attention state, temporary buffers and a changing subset of rows. The early short-context estimate was about 90 cached experts per layer under favorable conditions. It was never a fixed 100 GB weight allocation.

A cold token can request `62 × 8 × 15 MiB = 7.27 GiB` of expert data. Measure actual miss bytes per generated token and effective read bandwidth before tuning GPU arithmetic. The quotient estimates time spent servicing misses before overlap. OS file caching can change physical disk traffic substantially.

For hybrid prefill, collect a union of expert IDs per layer across several attention tiles, load each missing row once, then split the computation into bounded tiles. Muse used 2,048-token tiles inside passes of up to 20,480 tokens. Increase the grouping only while saved reads outweigh staging memory and latency. Keep popular experts during prefill and favor recent selections during decode. See [Muse measurements](docs/experiments.md).

[Muse Spark experiments and commands](docs/muse-spark.md) cover the Metal slot cache and the NumPy fallback. A row hit can still be expensive if the implementation copies every cached tensor before every layer. Measure a warm repeat, a changed suffix and an unrelated task before attributing a stall to the storage device. The new loader can use a stable single-token bank, but batching against a padded bank changed numerical results on this machine. Validate the layout on both prefill and decode.

The [stream benchmark](examples/benchmark_stream.py) sends requests to the configured local alias. Use the same limits, stop conditions, model weights and prompt set for each run. Keep immediate repeats separate from rotations. For the editor check, start an empty workspace, confirm the selected provider and mode in the UI, run the same task, record tool count and context reuse from the server, then validate the resulting text or files independently.

## 4. Port a checkpoint in stages

### Discover and validate

Run from the repository root. Replace the path with a local checkpoint. The dry run proposes a profile for a recognized layout.

```sh
./badger list --by-size
./badger auto-add /path/to/checkpoint --dry-run
./badger auto-add /path/to/checkpoint
./badger list --configured
```

Use the **ALIAS** column for subsequent commands. Skip registration for an existing profile. For `incomplete`, resolve missing or inconsistent files first. For `inspect only`, implement the missing adapter. Automatic configuration can infer dimensions, byte offsets, an alias and a free port. It cannot infer routing semantics, recurrent rollback or the tool protocol from shapes.

### Implement only the missing pieces

1. **Reference model.** Identify the precise text tower, model type and installed implementation. Record versions, checkpoint revision, tensor names, active submodules and license. Use the [reviewed registry](badger_inference/adapters/__init__.py). Keep unverified features disabled. Avoid running code from checkpoint directories.
2. **Storage.** Extend the [checkpoint reader](badger_inference/checkpoint.py) only for validated layouts. Check offsets, bounds, dtype, expert axis, group size, bit width, scales, biases and per-layer overrides. For a contiguous bank the start of a row is the tensor payload start plus expert ID times row bytes. Validate all gate, up and down projections. Handle fused projections explicitly.
3. **Routing.** Preserve the router's scores, top-k, ties, normalization, shared experts, activation and output order. Deduplicate IDs for fetching, then restore every route's original contribution. A compact bank index has meaning only for the current mapping.
4. **Sequence state.** Verify positional encoding, masks, sliding limits, convolution history, recurrence and cache advancement. Begin with a fresh state for every request. Enable prefix sharing only after cold and restored continuations agree.
5. **Chat.** Use the checkpoint's tokenizer, template and stop IDs. Test whitespace, Unicode and split tokens. A keyword such as `precedencegroup` can span several tokens. Vocabulary edits do not teach the model a new language. Keep tools off until the formatter, parser, schema validation and tool-result history work together.
6. **Native acceleration.** Add shape and dtype guards before specialized dispatch. Keep a reference path when a guard fails. A new family needs its own validation, even if its name contains Qwen, GLM or DeepSeek.

### Validate and serve

Stop competing large engines before a real-weight verification or load. Planning while a server holds memory estimates an additional allocation. In the following commands replace `ALIAS` with the configured name.

```sh
./test
./badger plan ALIAS --ram-gb 100
./badger verify ALIAS
./badger serve ALIAS --mode auto --ram-gb 100 --vscode
```

From a second terminal, run `./badger status ALIAS` and `python3 examples/client.py ALIAS --stream`. For a tool-capable adapter also run `python3 examples/tool_roundtrip.py ALIAS`. The supplied lookup is simulated. In VS Code start a fresh Ask chat using **ALIAS (Badger)**. Try Agent only after the tool round trip passes.

`verify` checks the first expert bank against a full-bank computation. Extend coverage to every packing variant, repeated IDs, cold misses, eviction, boundary IDs, changed suffixes and a multi-tile prompt. Compare logits, cache state and generated IDs against the reference. Include malformed requests, cancellation and a fresh request after cancellation. Test actual task quality separately.

## 5. Optimize by measured cost

| Observation | Experiment | Keep it only if |
|---|---|---|
| Hybrid prefill rereads the same rows | Group tiles and deduplicate per layer | Read bytes and elapsed time fall within the memory budget |
| Request spends most time before first text | Stabilize the tool prefix and restore exact snapshots | Changed-suffix output agrees with a fresh evaluation |
| Many small CPU submissions | Compile fixed-shape subgraphs, defer host reads and overlap independent work | Timings include the final GPU drain and improve on long generations |
| Throughput drops abruptly at a particular width | Sweep query widths, context lengths and dispatch choices | The new branch passes causal, mask and shape-boundary checks |
| Repeated activation loads dominate expert projections | Test multiple adjacent rows per SIMD group | Reuse outweighs register pressure across the actual width distribution |
| Drafts are rejected often | Measure accepted prefix length, verification and repair together | Committed tokens per second rise on representative tasks |

The strongest controlled Muse prefill comparison used 17,597 identical synthetic tokens through two layers. Grouping reduced expert reads from 3,827 to 497 and time from 21.37 to 5.72 seconds. Tested logits and KV arrays agreed. The full-model trials used different prompts and output lengths, so use the two-layer test for the controlled comparison.

### Flash Next and the cost of verification

The [Flash Next results](native/flash-next/RESULTS.md) distinguish ten-expert greedy verification from the experimental five-expert mode with relaxed draft acceptance. Keep strict verification as the correctness baseline. The experimental mode changes both the selected experts and which tokens can be emitted. It requires its own quality tests. Never infer a kernel speedup by comparing these modes.

A useful target is the time available for a complete speculative round. Divide emitted tokens after the first by completed rounds, then divide by the desired tokens per second. Include discarded work, cache repair, host reads and final synchronization in elapsed time. At 4.14 tokens per round and a target of 150 tokens/s the whole round has 27.6 ms. In one real editor task verification alone took 27.68 ms and drafting took 5.27 ms. A faster sampler by itself cannot close that gap.

| Experiment | What to carry to another model |
|---|---|
| Packed QKV and gates | Pass the fused buffer through to its consumer when dimensions, dtype and layout agree. Keep the fallback for other shapes. Compare emitted IDs as well as timing. |
| Expert tile ordering | Separate selection, execution order and reduction order. Stable ties and the original reduction order matter. Test shared, disjoint, partially overlapping and random routes at every supported block width. |
| Parallel mapped reads | Partition by independent rows or hash heads, keep each write range disjoint and join before GPU use. Test unseen prompts. Warm repeated reads can hide page faults. |
| Prefix checkpoints | Rewind attention, indexer, recurrence and token history together. Keep the MTP head one token behind. Test a changed suffix, a nested retry, a return to the shorter header and cancellation. |
| Speculation | Record accepted lengths and elapsed time per depth. A longer accepted sequence can still be slower. Changing block width can change rounding and subsequent tokens. |
| Agent evaluation | Use fresh workspaces, the same prompt, tool set, permissions and completion criteria. Retain retries and failed edits. Verify files independently and include long prompts. |

Across 27 short coding streams the experimental worker pooled 150.53 tokens/s, with a 149.63 median and 12 streams at or above 150. Two full Agent tasks pooled 126.58 worker tokens/s. A separate open-ended task made 21 requests and generated over 22,000 tokens including an invalid-call retry. A constrained task made four requests and generated 2,681. A wall-clock difference between these tasks cannot isolate inference speed.

### Repeatable evaluation for a new checkpoint

1. Save a manifest of architecture, active routes, packing, tokenizer and chat template. Check adapter support, then run the planner and the smallest numerical reference check. Keep the checkpoint read-only.
2. Calculate the minimum bytes touched per generated token. For SSD paging measure the actual cold fraction and effective bandwidth. For resident inference split time into drafting, target verification, attention and host synchronization where possible.
3. Capture a fixed greedy baseline. Change one variable at a time. Alternate baseline and candidate on the same prompts and repeat across restarts. Test a short completion, a long completion and a tool-heavy context. Account for the first request separately.
4. Preserve numerical invariants and validate cache rollback. Reject corrupt outputs, unstable memory growth and regressions on the workload being optimized. Treat changes in model math or decoding policy as separate opt-in experiments.
5. Measure visible tokens after the first chunk divided by the corresponding time, then pool by summing counts and durations. Report per-request median, individual failures, first-token delay and task elapsed time too. In the editor, record the actual provider, tool rounds and whether the task worked.
6. Publish the exact launch command, supported shapes, raw timing rows without private inputs, and how to restore the reference. Reuse the procedure on the next model. Recheck all numerical thresholds on its actual tensors.

### Qwen3-Coder-Next resident case study

The following choices came from the NexVeridian Qwen3-Coder-Next-8bit checkpoint on an M5 Max with 128 GiB unified memory. The original 84.66 GB Q8 weights stayed intact. FP16 refers to compute precision, with FP32 recurrent state. These dimensions and thresholds are specific to this implementation.

**Choose a proposal source for the task.** [Prompt lookup](native/README.md) copies candidate spans from the input for edits. [Pattern proposals](native/Q8-pattern.md) exploit repeated numerical structures. They exceeded 300 visible tokens/s on some structured tasks but stayed near 100 on open-ended controls. [DFlash](native/dflash/README.md) adds a compatible learned drafter with about 948 MB of weights. It ignores lookup and pattern flags. A port needs a compatible tokenizer, feature layers, mask ID, positions and draft checkpoint. Establish plain greedy decoding first.

**Verify the whole prefix.** The worker takes one target token, then proposes up to 15 more. The drafter sees up to 512 prompt feature positions and accepted output. The target retains full context. Apply causal masking, compare each candidate against the preceding target prediction, and stop accepting at the first mismatch. Respect stop IDs and remaining output capacity. After a rejection, trim attention KV and rebuild recurrent state from the pre-trial checkpoint using only accepted inputs. Trimming a recurrent tensor like KV would leave rejected information in the next step. Keep a full replay path for validation. This greedy algorithm does not establish sampling equivalence at nonzero temperature.

**Profile the actual distribution.** The 0.60 draft cutoff beat 0.42 and 0.70 in exploratory Agent trials. Retune for other tasks. Use total generated tokens divided by total decode seconds, including rejected work. Do not average per-block rates. For a speed target, calculate the time available per block.

```text
allowed ms/block = 1000 × mean committed tokens/block ÷ target tokens/s
required saving  = measured ms/block − allowed ms/block
```

At 5.53 committed tokens per block, 150 tokens/s allows about 36.87 ms. The split-K worker used 37.76 ms. This left about 0.9 ms to recover, which motivated two smaller optimizations together.

1. **Attention dispatch.** Verification took about 80% of decode time. At nine query positions the prior path could materialize a large attention matrix. The [C++ dispatch patch](native/dflash/mlx-attention.patch) selects an existing Metal split-K kernel for eligible NAX devices, batch one, FP16, 16 query heads, two KV heads, dimension 256, widths 2–16 and at least 4,096 keys. Preserve mask, sink, sliding-window and log-sum-exp restrictions. At width 12 and 20,480 keys a chain of 12 calls fell from 14.26 to 1.85 ms. Across 75 comparisons with separate causal prefixes, maximum absolute error was 0.0001221. Those are isolated kernel results.
2. **Expert projection.** The [Metal kernel](native/dflash/Experts.swift) shares activation loads across four adjacent down-projection rows. Gate and up retain one row. Seven variants matched at five widths in a 48-layer expert test. Width two improved from 7.825 to 7.545 ms. Before copying this design, check the 2,048 hidden size, 512 expert width, ten routed experts plus one shared expert, 64-weight groups and affine packing. Validate alignment and tail handling for any new shape.
3. **Recurrent verification.** The [Swift LM patch](native/dflash/mlx-trace.patch) compiles the gated delta calculation per width and reuses evaluated queries, keys, values and gates for recovery. On warm runs verification fell from 29.60 to 28.08 ms/block and repair scheduling from 1.42 to 1.05 ms/block after the combined changes. Asynchronous repair can overlap other work. The first recurrent layer matched output and both states in 76 checked blocks. One 512-token control matched every generated ID. That leaves room for numerical differences on other prompts.

Prefer the smallest change that addresses the profile. These wins came from C++ dispatch, Metal memory access and Swift graph reuse. CPU assembly would require evidence of a CPU hotspot. Keep dependency revisions pinned and recheck patches against a clean checkout after upgrades. The [isolated build](native/dflash/build) keeps the standard worker separate and verifies the downloaded drafter's digest.

#### Qwen3-Coder-Next Q8 tuning and rollback

Start with one of these server commands at a time from the repository root. Stop the previous process and release any other loaded copy of the checkpoint first. The DFlash command assumes the separate [DFlash build](native/dflash/README.md) has completed.

```sh
./badger serve qwen-coder --swift
./badger serve qwen-coder --swift --compact-agent
./badger serve qwen-coder --swift --lookup 96
./badger serve qwen-coder --swift --pattern 64
BADGER_PROFILE=1 BADGER_DFLASH=1 ./badger serve qwen-coder --swift --compact-agent
```

| Workload | Technique to isolate | How to check it |
|---|---|---|
| Long source edits | Exact prefix snapshots plus prompt lookup | Change the last instruction and compare against a fresh process. A 64-token control matched after a suffix change. The first text arrived in 229 ms versus 1.518 s after eviction in one trial. |
| Small apps in Agent | Stable tool definitions, compact guidance, incremental XML end detection | Compare file behavior, requested scope and tool rounds. The 29 s versus 46 s median included prompt guidance and different output lengths. |
| Repeated patterns | Deterministic proposals verified by Q8 | Pair each patterned task with an unrelated open-ended question. Pattern throughput overstates typical coding performance. |
| Open-ended code | DFlash with split-K attention, fused experts and recurrent repair | Measure accepted length, full verifier time and rollback cost together. Verify first-token latency separately. The 151.48 warm median became 149.51 pooled across cold and warm requests. |

For the standard worker, profile the [native benchmark](native/README.md) with the selected server stopped to avoid a second allocation. For a running server use [streaming comparison](native/Badger-vs-oMLX.md) or the [DFlash client](native/dflash/README.md). Revert to the first command to isolate a regression. Keep the 0.60 cutoff and four-row expert tile specific to this drafter and shape. The Flash Next MTP head has different weights, cache semantics and optimal widths.

## 6. Reproduce and judge a result

With the experimental worker and draft already installed, stop other loaded engines and run this from the repository root. This command is specific to the Q8 profile.

```sh
BADGER_PROFILE=1 BADGER_DFLASH=1 ./badger serve qwen-coder --swift --compact-agent --vscode
```

Use a fresh VS Code Agent chat for each trial, the same workspace and enabled tools, and this exact prompt.

> create todo app html js. Return the complete standalone HTML in chat only. No tools or file edits.

The December 2026 runs used about 20,300 input tokens, 27 available tools and a 4,096-token output cap. Decode rates came from the worker. Server elapsed time includes prefill. These chat-only runs excluded tool execution.

| Configuration | Decode tokens/s in run order | Interpretation |
|---|---|---|
| Initial DFlash | 130.86, 131.87, 130.11 | Before the attention dispatch change |
| Split-K | 147.89, 146.68, 144.71 | First run plus two repeats |
| Four-row projection and compiled recurrence | 143.36, 152.26, 151.48, 151.23 | First run took 26.4 s, each warm repeat 14.4 s |

All three final warm requests reused 18,432 prompt tokens. Warm median decode was **151.48 tokens/s**. Including the first request, 7,537 tokens in 50.41 decode seconds gave **149.51 tokens/s**. The first request also spent 13.38 seconds on prefill. The closing HTML was visible on all warm runs. The generated apps were not executed in this series.

For a separate file-writing task, [Agent measurements](native/Agent-Q8.md) recorded 29 s versus 46 s median elapsed, with different generated lengths and compact guidance. The [HTTP comparison](native/Badger-vs-oMLX.md) measured visible streaming throughput and first text. Keep those comparisons separate. A faster completion can result from fewer output tokens or a warmer prefix.

### Record for every new port

- Pin hardware, OS, MLX and Swift dependency revisions, checkpoint revision, quantization per projection, compute dtype, runtime flags, context limits and memory target.
- Use one loaded engine at a time. Record a fresh worker, at least three warm repeats, a changed suffix and an unrelated control. Preserve failures. Include both repetitive and open-ended tasks.
- Log rendered and reused input tokens, prefill time, first visible text, generated tokens, decode time, HTTP completion and client elapsed time. Count tool rounds, finish reasons, peak memory, swap, cache hits, read bytes and errors.
- For speculation, record block width, accepted positions, draft, verify, repair and residual time. Synchronize GPU work at measurement boundaries. Compare a microbenchmark with full generation before shipping.
- Check output quality with task-specific tests. Keep a baseline command for rollback. For Qwen, stop the experimental process and run `./badger serve qwen-coder --swift --compact-agent` with `BADGER_DFLASH` unset for ordinary Swift, or omit both Swift flags for Python.
- Save reproducible synthetic prompts and aggregate timings. Keep local keys, provider backups, private workspace contents and model weights outside the repository.

## 7. Diagnose the client before changing the model

| Symptom | First check |
|---|---|
| Model missing or connection refused | Use `./badger status ALIAS`. A picker entry persists when its server is offline. Check alias, port and readiness |
| 401 wrapped in 502 | Refresh the profile with `./badger vscode ALIAS`. Badger uses its own local key |
| Static messages and tools exceed budget | Count the rendered template, tool schemas, attachments and output reserve. Reduce tools or use Ask, then align server and provider limits and re-register |
| Empty choices or literal tool text | Inspect the actual stream, stop reason, supplied tools and family parser. Require valid content or a structured call before declaring success |
| Slow first request | Inspect prompt length, prefix reuse, compilation and SSD misses separately from decode speed |
| Memory refusal | Re-plan with competing engines unloaded. Reduce context or select hybrid when supported. A lower target cannot make an oversized base fit |

The [client guide](docs/vscode.md) covers provider backups and removal. Badger binds to loopback. VS Code controls tool permissions and execution. Never execute a Markdown code block as a tool call.
