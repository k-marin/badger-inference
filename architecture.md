# Badger inference architecture and model porting guide

Badger runs one local mixture-of-experts (MoE) checkpoint per server on Apple Silicon. Start a port by answering two questions. **Can the active text model and its runtime fit in unified memory? Where does a real request spend its time?** Muse Spark needed a way to avoid loading every expert. Qwen3-Coder-Next already fit, so it benefited from reducing GPU work per generated token.

This guide covers the design choices and the evidence behind them. For the exact tensor read path, see [loader internals](docs/architecture.md). For runnable settings, see [configuration](docs/configuration.md) and [VS Code setup](docs/vscode.md).

For a new port, follow the [optimization playbook](docs/optimization-playbook.md) and save the [test record](docs/benchmark-template.md). The [evidence review](docs/optimization-validation.md) checks the reported rates against local measurements and published work.

## 1. Choose a path before optimizing

[Automatic path selection and Q4 measurements](docs/automatic-optimization.md) describe the implemented decision tree. Placement uses current headroom and the RAM target. Optimization uses validated expert dimensions, per-projection packing, routing width, available kernels and a bounded read sample. Separate these decisions when testing another model. A wide Q4 bank showed that cache hits can still be slow. Time the GPU operation on the full bank and on a compact gather of just the routed rows. Compare both with the reference bank and a fixed sequence of complete responses.

For mixed recurrent and full-attention towers, trimming KV alone cannot rewind the recurrent state. The optimized Qwen3-Next pager saves one recurrent snapshot on a completed prompt-batch boundary. Resume only when the token prefix through that boundary matches exactly and every attention layer can return to the same offset. Test a changed suffix against a fresh pass and confirm an earlier mismatch invalidates the snapshot. See [the 48-layer integration check](examples/verify_recurrent.py).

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
| DeepSeek V4.1 Flash 1214 | Standalone MLX-VLM text loader, hybrid Ask and Agent | SSD Engram, MXFP4 slots, native DSML and DSpark verification |
| DeepSeek V4 Flash | MLX-VLM text bridge, hybrid Ask and streaming | Family prompt encoder, limited SwiGLU and MXFP8 base projections |
| GLM 5.3 Flash | MLX-VLM text bridge, hybrid Ask and streaming | Mixed 2/3-bit expert layouts and family-specific thinking delimiters |

The earlier DeepSeek V4 Flash and GLM 5.3 profiles reset request state and omit vision, MTP and tools. V4.1 Flash supports tool calls with text inputs. Vision remains disabled. DSpark MTP is opt-in. A filename containing `mtp` does not enable speculative decoding. Qwen3 MoE, Mixtral and GLM4 MoE have experimental registry entries. Validate each checkpoint separately. See [DeepSeek and GLM checks](docs/deepseek-glm.md) for the exact downloads and observed errors.

### DeepSeek V4.1 standalone

The [standalone path](docs/standalone-dspark.md) uses the indexed checkpoint directly. Badger validates byte ranges, installs [shared expert banks](badger_inference/adapters/deepseek_bank.py) and binds three [draft stages](badger_inference/adapters/deepseek_native.py) to the target embeddings and vocabulary head. The only application interoperability needed for inference is optional model discovery. A forecast can request bytes but cannot choose a route. Only verified tokens reach the client.

Each request owns a new target state and rotating draft caches. The [draft scheduler](badger_inference/adapters/deepseek_dspark.py) limits speculative work. The [verifier](badger_inference/adapters/deepseek_lookup.py) processes the anchor and candidates together. Full acceptance publishes a private trial state. Otherwise the original cache receives just the accepted rows including the anchor. This preserves compressor, Engram and sliding-window state across rejection.

### Historical V4.1 integration

The following V4.1 notes through section 2 describe an earlier implementation. Its private runtime integration was removed. Use the standalone instructions above for current controls, launch commands and performance.

### DeepSeek V4.1 tool turns

The [V4.1 adapter](badger_inference/adapters/dsml.py) passes the available function schemas, previous calls and matching results to the installed oMLX processor. It buffers DeepSeek's DSML block, parses it with the vendor parser and validates every call against the current request before returning any calls to the editor. VS Code controls permissions, execution and tool results. A literal shell tag is never translated into a command.

In `--optimize auto`, Badger [balances V4.1 prompt batches](badger_inference/adapters/deepseek_prefill.py) to reduce repeated expert reads. The oMLX processor prefetches the next batch's Engram rows while the current batch runs. When the loader confirms a compatible CED layout, it builds the global keys and values from the encoder and defers decoder work until the bounded tail needed for the next token. The scheduler passes the actual next batch length, materializes intermediate cache state and projects only the final hidden row to the vocabulary. A heartbeat keeps streamed requests alive during large batches.

For follow-ups, automatic mode can continue a live cache if every processed token matches. Otherwise it can restore one complete prompt-end snapshot, including after short tool responses. The reference path saves a full batch boundary. It checks the token prefix before restoring the snapshot. The snapshot includes the compressed attention state, compressor tails and Engram history. Badger skips padded or pending states and snapshots above 256 MiB. If these checks miss, the optional system snapshot can supply an earlier complete prefix. Set `BADGER_DEEPSEEK_REUSE=0` before starting the server to compare with fresh processing.

#### Offloaded Metal decode

A fused kernel built for resident weights cannot use a global expert number as a cache index. The [V4.1 Metal adapter](badger_inference/adapters/deepseek_metal.py) checks the installed oMLX runtime, layer geometry and quantization before specializing the loaded text tower. For one decode token it fuses attention and residual mixing, computes the gate and routing weights, then calls the existing expert bank. The bank fills missing rows and maps the six selected global IDs to local slots. Both projection kernels use those same slots. The gate scores still cover the full 384 experts. Prefill, the initial token and unsupported layouts retain the upstream block. The installed application and checkpoint files stay unchanged.

This historical adapter used private oMLX kernel interfaces. Omit `--lookup` and use `BADGER_DEEPSEEK_METAL=0` for the reference decoder with the same prefill scheduler. An exact slot test used global experts 379, 3, 77, 0, 291 and 205 in slots 106 through 101. With identical inputs and weights on layers 1, 20 and 40, the resulting BF16 outputs matched the resident kernel exactly. End-to-end floating-point operation order can still affect greedy decoding.

**Profile the waiting time separately.** For the [measured run](docs/deepseek-glm.md), a wrapper timed each bank's synchronous `ensure_ids` call. This includes cache management, synchronization and reads. The remaining wall time includes the router wait, attention, projections, Python and other runtime operations. Subtracting the bank time cannot tell us the GPU utilization. A native C reader changed little, while fused Metal reduced time outside the bank. Replacing Python bookkeeping with assembly would still leave the dependent GPU operations and the storage traffic. Record the token stream, exclude warm-up consistently, and measure final editor latency separately from decode throughput.

**Reuse exact system tokens across chats.** The compact Agent path finishes a separate prefill at the earlier of the first user marker or 12,288 tokens when the prefix spans at least 4,096 tokens. A fresh chat may restore a copy only when every prefix ID matches and at least one token remains. A tool result preferentially reuses the live state or the longer prompt-end snapshot. Each complete snapshot has a 256 MiB limit. Never trim partial compressor state. The additional snapshot lives only in this server process. No model response or editor action is replayed. Splitting the prompt can add a full expert sweep on the first turn. Measure that cost when evaluating one-off requests.

#### Prompt lookup for code edits

The [cache policy](badger_inference/adapters/deepseek_cache.py) visits hits first and schedules the busiest missing experts last in ascending file order. A whole bank of newly protected experts forces every hit out. With an admitted average of 96–128 rows per layer (90–128 with a resident DSpark head), the policy reduces group width by the number of hits among the most requested experts, capped at half the bank. This gives the runtime's decayed-frequency scorer a chance to retain popular hits without flooding the SSD queue with tiny groups. No route is dropped. The separate opt-in layer allocation redistributes equal-cost slots before any are populated. Allocate shrinking banks first, keep the sum fixed and test on a held-out workload. The [measurements and rollback flags](docs/deepseek-glm.md#expert-loading-and-vs-code) apply to the 40-layer V4.1 Flash conversion.

Measure three parts separately. Materializing router IDs can wait for previous GPU work. The bank then scores and installs rows, including its explicit synchronization call. Projection uses the resulting local IDs. Moving a read into projection can reduce measured bank time while increasing wall time. In the V4.1 experiment, splitting off the down-projection read did exactly that. Always compare full-step time and predictions as well as bank time. To test prompt eviction, retain the banks, rebuild the KV cache and replay the same prefix and suffix. Record prefill time and early decode misses together.

With `serve --optimize auto --lookup 15`, [prompt lookup](badger_inference/adapters/deepseek_lookup.py) indexes five-token sequences after the last user marker. At most eight recent matches compete on up to 32 tokens of context. After a match Badger proposes up to 15 following tokens, excluding the stop token. A poor match pauses speculation. Without a match, Badger takes the normal one-token path unless DSpark is enabled. The prompt index is discarded when the request ends. No second model runs.

The [Metal verifier](badger_inference/adapters/deepseek_metal.py) processes one known token and its proposals together. It computes the real router choices for every row and uses the bank's mapped indices. If the union of routes exceeds a bank's capacity, finish a smaller projection before recycling any slots. Each output token must match DeepSeek's greedy choice. The installed runtime's rollback restores causal attention, compressed state and Engram history at the accepted boundary. If rollback fails, invalidate the session cache and fail the request. DSML validation remains downstream of verification.

When porting to another model, establish scalar predictions first. Test supplied blocks, then an edit with rejections, then a fresh task with no source. Compare actual outputs, count only accepted tokens and time prompt processing separately. A verifier can exceed 20 tokens/s while an unrelated Agent task runs near 10. See the [edit comparison and launch command](docs/deepseek-glm.md#verified-prompt-lookup-for-edits).

#### DSpark for newly generated code

The [V4.1 loader](badger_inference/adapters/deepseek_v41.py) reserves the checkpoint's 8.05 GB draft head before the offload planner assigns expert slots. It enables MTP only during loading, restores the runtime flag even on failure and leaves scheduling to Badger. The trigger is an explicit `--mtp-depth 1` through `5` with `--optimize auto`. Prompt lookup can run independently.

The last bounded prefill chunk captures up to 128 positions from the checkpoint's target layers. A new [draft state](badger_inference/adapters/deepseek_dspark.py) starts at the absolute position of the captured suffix, even when the server restores a longer cached prefix. Each step prefers an available lookup proposal. Otherwise it queues the DSpark forward and Markov predictions together, reads the IDs and probabilities once and trims the proposal to its confidence and output budgets. The target checks the block, rolls back rejected rows and appends only committed features to the draft state. The server discards that state after each request.

Measure the time until route IDs become available separately from the top-six selection kernel. Blocking to read IDs also waits for earlier attention and projection work. On the M5 Max the isolated routing kernel took about 3 microseconds for small batches. The experimental [SIMD implementation](badger_inference/adapters/deepseek_router.py) matched the original IDs and weights on random, tied and zero scores, with no measurable end-to-end gain in a 160-token test. It defaults off. Extra synchronization changes the timings, so use separate runs for attribution and throughput.

Count misses, bank time and verified tokens per block. In one diagnostic forward with a known token and five proposals, the bank took 228 ms of 405 ms, expert projections took 78 ms and preceding GPU work took 65 ms. Rejections increase the cost per emitted token. Compare matched output IDs before drawing conclusions from throughput, then measure time to a successful editor write and full turn separately. See the [DSpark command and results](docs/deepseek-glm.md#dspark-verified-drafting).

#### Doing useful GPU work during SSD reads

On V4.1, routing must resolve before we know which expert rows can be reused. Once the six IDs for each row are known, [split the verification projection](badger_inference/adapters/deepseek_overlap.py) into resident and missing branches.

1. Deduplicate expert IDs for loading and protect the entire working set before choosing victims. Preserve duplicates and the original order for computation. Drain prior GPU consumers before reassigning a slot.
2. Use a signed map. Nonnegative values name resident slots. A negative value is the bitwise complement of a pending destination, including slot zero. The first Metal dispatch skips pending slots and queues resident gate/up/down and shared work. Positional reads fill only the disjoint destinations on the native dispatch queue. The loader rechecks buffer ownership, storage layout, source bounds and destination strides.
3. Publish new slot mappings only when every read succeeds. On failure drain the GPU, unmap unfinished destinations and return them to the free list. On success compute the missing projections. Reduce routed terms in the original order and add the shared term last to preserve rounding. The complete target still chooses every committed token.
4. Use the regular path for all hits, prefetched data, changed buffer layouts or more than 24 misses. Keep the scalar path intact. Treat the time inside the bank as elapsed time that may already include GPU work.

The [cache policy](badger_inference/adapters/deepseek_cache.py) can keep decode frequencies through a subsequent prefill. The sorted prefill reads hits first and limits missing groups to 12. The scorer resumes even after a failed prompt. For warm prompts of 32–4,096 tokens, [prompt staging](badger_inference/adapters/deepseek_prompt.py) can hold all misses outside the resident cache. One temporary bank is shared across layers. While the GPU consumes one half, the native reader fills the other. Finish each consumer before overwriting its half and reconstruct the original row order, including duplicates. Wider prompts bypass the allocation. No generated text or token sequence is stored in this policy. It benefits similar workloads and can delay adaptation to a different task.

The optional capacity adjustment uses the measured MLX allocation after loading, with the runtime reserve subtracted from the available target. Balance only empty banks at startup. Testing the editor with 20,000 prefix tokens exposed a 13.49 GB temporary increase. The growth policy therefore reserves 15 GB for prefill widths above 16,384. Check peak memory on other hardware.

The optional decode expansion waits for the prompt logits and DSpark context to finish. It checks active memory again and leaves at least 6 GB for runtime and temporary allocations when requesting extra rows. Drain the GPU and refuse to resize with outstanding reads. Grow the largest banks first, shrink the smallest first, and rebuild the host views. An already warm 32–2,304 token suffix may reuse the larger banks if all layers have at least 32 verified blocks, the base slots are populated, there are no pending reads and at least 6.5 GB remains. Otherwise shrink before deciding which layers to protect. The saved system prefix still requires exact input equality. For a batch of one, queue independent device gathers for all seven state arrays per layer and evaluate them together. Keep missing, scalar and empty states intact. Never restore a partial state or share a mutable growth registry. When a cancelled decode leaves a contiguous occupied prefix exactly the size of the smaller bank, a slice may retain the entire old allocation. Explicitly gather those rows into new buffers. Validate with actual active memory as well as slot counts. Compare prompt scores using identical slot mappings, then compare complete generated token IDs. Track time to first token and end-to-end time separately because resizing is outside decode timing.

See the [launch command, fallback and measurements](docs/deepseek-glm.md#overlapping-ssd-reads-with-metal).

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
./badger plan NexVeridian-Qwen3-Coder-Next-8bit --ram-gb 100
./badger plan staccs-Muse-Spark-Open-816B-A42B-lecore-mlx --ram-gb 100
```

For a running hybrid Muse instance, `./badger set-ram staccs-Muse-Spark-Open-816B-A42B-lecore-mlx 80` changes the saved target to 80 decimal GB. Use `./badger status staccs-Muse-Spark-Open-816B-A42B-lecore-mlx` to inspect the running process. A resident worker uses its startup budget until restarted.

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

Follow the [model naming convention](docs/configuration.md#model-naming-and-provenance) for every new profile and benchmark. Use `Publisher-Checkpoint` for an oMLX download. Use `OBadger-Model-4bit` for a new 4-bit conversion and record the upstream publisher and exact source checkpoint. Include the source in comparisons even when two downloads have the same size.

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
./badger serve NexVeridian-Qwen3-Coder-Next-8bit --swift
./badger serve NexVeridian-Qwen3-Coder-Next-8bit --swift --compact-agent
./badger serve NexVeridian-Qwen3-Coder-Next-8bit --swift --lookup 96
./badger serve NexVeridian-Qwen3-Coder-Next-8bit --swift --pattern 64
BADGER_PROFILE=1 BADGER_DFLASH=1 ./badger serve NexVeridian-Qwen3-Coder-Next-8bit --swift --compact-agent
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
BADGER_PROFILE=1 BADGER_DFLASH=1 ./badger serve NexVeridian-Qwen3-Coder-Next-8bit --swift --compact-agent --vscode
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
- Check output quality with task-specific tests. Keep a baseline command for rollback. For Qwen, stop the experimental process and run `./badger serve NexVeridian-Qwen3-Coder-Next-8bit --swift --compact-agent` with `BADGER_DFLASH` unset for ordinary Swift, or omit both Swift flags for Python.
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

## 8. Convert the throughput target to a time budget

A single-client target of 20 t/s allows **50 ms per committed output token** after the first. At 150 t/s the budget is **6.67 ms**. If a speculative round emits 4.4 tokens on average, the entire round must fit in about 29.3 ms at 150 t/s. Count the draft, verification, rejection repair, residual scheduling and final synchronization. The longest overlapping path determines wall time. Summing nested timers can overstate the cost.

For a fixed response of `N` tokens with after-first rate `r`, estimate call time as `time to first token + (N − 1) / r + finish overhead`. For a 350-token file, raising the rate from 18.94 to 20.34 saves roughly **1.27 s**. An added 15 s of snapshot restore overwhelms that saving. With the same assumptions, the longer restore breaks even only at about 4,130 tokens. This calculation holds prompt, quality and output size constant. Repeated tools, early stops and changed outputs require a real task measurement.

| Trace | First optimization to test |
|---|---|
| First token dominates a cold turn | Batch prefill, reduce redundant prompt work and measure the cost of any system snapshot |
| Most of the prefix matches but zero tokens restore | Inspect the earliest mismatch and the nearest complete checkpoint before it |
| Many tokens restore but first output is late | Separate resize, first submission after idle, state materialization, pressure and suffix processing |
| Bank waits dominate decode | Measure logical bytes and actual storage traffic, then compare slot retention, staged reads and overlapping resident work |
| Verification dominates after cache hits | Profile the real proposal widths, target projections and committed tokens per block |
| Good generation, slow client | Include every failed attempt, tool round, permission wait, file result and final reply |

The [DeepSeek retry trace](docs/deepseek-glm.md#why-a-23-ts-file-call-took-nearly-three-minutes) shows why a 23.34 t/s file call appeared in a 174.7-second turn. Use the [benchmark report](docs/benchmark-template.md) to record both outcomes before changing the model.

## DeepSeek V4.1 Flash offload lessons · 26 December 2026

On the 128 GiB M5 Max, the OpenCode profile used a 110 GB target, 4,000 expert slots during wide prefill and 4,400 during decode. The expanded banks hold 82.72 GB of routed weights. A warm suffix of up to 3,328 tokens can keep them when the temporary bank and scratch fit. The [7,168-token checkpoint](docs/deepseek-tuning.md) was chosen from real shared prefixes. Re-measure it when tools, skills or the client change. Exact token equality is required. A second checkpoint displaced useful entries and added a prefill pass.

The [expert residency trials](docs/deepseek-expert-trials.md) found that recent routing mattered. Four popularity ticks per verification group gave a 16-group half-life on the installed scorer. The [prefetch experiment](docs/deepseek-prefetch.md) found that looking three layers ahead was less useful than expected. Across the four matched warm OpenCode tasks one layer took 281.35 s and three layers took 287.62 s. The repeat decoded at 20.76 versus 20.31 tokens/s. These are individual trials with varying output lengths. Keep one layer as the starting point.

The limiting quantity was how many needed rows the predictor could identify. On the one-layer repeat 5,768 of 6,983 scheduled rows were useful (82.6% precision), covering only 17.8% of 32,397 misses. Waiting for those predictions cost 0.141 s across the request. Remaining demand reads cost 25.39 ms per token. Improving residency can avoid a read altogether. Deeper queues only help predictions that would otherwise arrive late.
