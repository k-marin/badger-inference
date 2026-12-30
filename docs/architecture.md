# How Badger runs a model larger than RAM

See the [model porting guide](../architecture.md) for adapter choices and the [optimization playbook](optimization-playbook.md) for sizing, profiling and correctness tests.

Badger uses MLX for numerical operations and Metal for acceleration. The operating system and other programs share the same physical memory with the GPU. The original checkpoint stays on the SSD. [The planner](../badger_inference/planning.py) selects one mode before loading. Resident mode restores complete quantized SwitchGLU banks and uses original expert IDs on the GPU. Hybrid mode reads selected expert rows into a bounded cache as shown below. Nothing is requantized or pruned.

```text
VS Code or local HTTP client
           │
           ▼
 localhost chat server  ───  prompt formatter and tokenizer
           │
           ▼
 prefix cache  →  text tower  →  router per layer
                                     │
                              selected expert IDs
                                     │
                      ┌──────────────┴──────────────┐
                 cached rows                   missing rows
                      │                       pread from SSD
                      └──────────────┬──────────────┘
                                     ▼
                         compact quantized SwitchGLU
                                     │
                          weighted result → next layer
```

## Code map

| Component | Responsibility |
|---|---|
| [CLI](../badger_inference/__main__.py) and [profiles](../badger_inference/config.py) | Discovery, configuration, context and port checks |
| [Registry](../badger_inference/adapters/__init__.py) | Allowlisted implementations, module paths, maximum batches and tool support |
| [Checkpoint](../badger_inference/checkpoint.py) | Safetensors headers, packed dimensions, quantization, byte ranges and row reads |
| [Metal slots](../badger_inference/slots.py) | Muse expert buffers, parallel positional reads, eviction and compact prefill |
| [Engine](../badger_inference/engine.py) | Base-network construction, expert selection, cache, verification and GPU execution |
| [Memory policy](../badger_inference/budget.py) | Live target, memory pressure, swap, trimming and local progress reporting |
| [Muse tower](../badger_inference/adapters/tower.py) | Muse text architecture, attention tiles and grouped long-prompt evaluation |
| [Qwen3-Coder protocol](../badger_inference/adapters/qwen.py) | Native function templates, streamed XML parsing, argument validation and tool history |
| [Muse protocol](../badger_inference/adapters/protocol.py) | Recipient formatting, function definitions, tool results and schema checks |
| [Server](../badger_inference/server.py) | Native chat templates, prefix reuse, greedy decoding, HTTP and streaming |
| [VS Code](../badger_inference/vscode.py) | Local key generation, backups, registration and removal |

## Read path

1. Read config.json and the weight map. For an unindexed model, recognize standard model.safetensors and numbered shards. Parse each header and validate tensor bounds and sizes. Ignore unindexed sidecar weights when a map is present.
2. Identify expert banks under `model.layers.N.mlp.switch_mlp`, `ffn.switch_mlp` or `block_sparse_moe.switch_mlp`. Each bank has gate, up and down projections. Each projection contains a uint32 packed weight, scales and affine biases with expert ID on axis zero. Derive dimensions and byte counts from the files. Validate the packed width against group size and bits.
3. Build the text tower with lazy MLX parameters. Detach the native expert blocks before evaluation. Quantize the base layer structure according to checkpoint metadata, then load all non-expert tensors strictly. A missing tensor fails the load.
4. In hybrid mode let the architecture's router select the experts. Deduplicate their IDs, serve cache hits, and read only the missing rows using up to six workers. The offset is the data start plus expert ID times the projection's row size. Remap IDs and call MLX SwitchGLU with the original bit width for each projection. The general path packs compact arrays. [Muse on Metal](muse-spark.md) uses persistent row slots for single-token decode and restores compact ordering for batches.
5. In hybrid mode during prefill, retain commonly selected experts using decayed counts. During decoding, favor recent selections. Grouped Muse prefill shares one expert read across multiple attention tiles. The native adapters use the original MLX-LM forward path with smaller batches.
6. Reuse the last identical token prefix when every cache supports trimming. Recompute at least the last prompt token for the logits. Recurrent state such as Qwen3-Next's array cache is reset between requests when it cannot be trimmed. The disk expert cache and the attention cache have different jobs. Neither persists prompt content to disk.

[The MLX-VLM bridge](../badger_inference/adapters/vlm.py) normalizes the DeepSeek and GLM text tensors. The budget sums actual row bytes across all banks so mixed precision layers contribute their own cost. See [setup and checks](deepseek-glm.md).

## Adding another architecture

First identify the native text tower and tensor format. Inspect the installed MLX-LM implementation. Confirm the dimensions, router, activation, expert ordering, shared experts, normalization, rotary embedding, causal mask, quantization and stopping rules.

For a compatible standard SwitchGLU tower, add a reviewed module entry to ADAPTERS with the model_type key, correct component name, and a conservative batch size. Leave tested and tools false until verified. Confirm the module exposes ModelArgs.from_dict and Model, the layers are reachable at model.layers inside the tower, and a switch_mlp replacement can be called with hidden states and indices. Use the bundled Qwen3-Next entry as a reference.

If a checkpoint needs fused gate/up splitting, another packing scheme, additional embedding tables or custom routing, implement the reader or tower explicitly. Validate all shapes before GPU allocation. Do not alias the family name to another implementation. A new chat protocol may need changes in server.prepare, token stopping, cache handling and tool-call parsing. Tool support is opt-in.

### Acceptance checklist

- Test discovery, missing files, invalid dimensions, packed width and out-of-range IDs.
- Compare the compact module with the full first bank on cold and cached reads. Then compare several other layers and difficult routing cases.
- Compare logits and KV state on short, repeated and multi-tile prompts. Check against a trusted full reference whenever hardware permits.
- Verify a short answer, a longer request, cache reuse, changing the RAM target and disconnect behavior.
- Exercise streaming, non-streaming, bad authentication, correct model ID, tool validation if applicable, and VS Code registration in an isolated user directory.
- Publish the exact checkpoint, runtime, context limits and validation scope. A passing first-bank test cannot establish model quality.

For the full model porting workflow, resident Swift path, speculative decoding and benchmark methods, see the [Badger architecture and model porting guide](../architecture.md).

## Native Flash Next

The Q8 Flash Next worker uses the [Q8 paging plan](../native/flash-next/README.md) for the full mlx-community oQ8e MTP model. It maps 57.60 GB of PLE and keeps a bounded LRU cache of expert rows per layer. It runs all ten target routes using MLX Metal gathers. It excludes the Q4-only approximate and fused expert paths. MLX owns the slot buffers. The launcher refreshes residency requests every 500 ms to limit compression after GPU idle. Inspect the worker footprint and Swift cache counters after both idle and active periods.

The Q4 [Flash Next adapter](../native/flash-next/README.md) keeps its experts resident. Its disk-backed component is the 32 GB n-gram embedding table. The text worker maps the checkpoint shards and gathers only the packed rows selected by the recent token history. The model's own MTP head supplies draft tokens. Strict mode checks proposals against the full target. The [experimental fast path](../native/flash-next/RESULTS.md#earlier-flash-next-throughput-on-24-december-2026) reduces the routed count and relaxes acceptance, which can change the answer. A rejection restores the attention cache, recurrent states, convolution history and n-gram window at the same accepted prefix.

### Reusing a prefix between requests

The Flash Next worker keeps a single token sequence. It compares exact token IDs through the first difference, including all rendered instructions and tools. A checkpoint must lie inside that common span. Each target attention layer reuses its KV buffers and sparse indexer after both offsets have been verified and trimmed. Each recurrent layer restores all its slots, including the convolution and n-gram histories where present. The draft head pairs feature i with token i+1, so for n restored target tokens it rewinds to n−1, then resumes with the saved last feature and the new successor. Only an exact endpoint with a known prediction can skip target prefill entirely.

Save checkpoints during prefill, near the prompt end, at a learned shared header and periodically after verified generation. Keep the final feature row compact and bound the number of saved states. The active branch can include only committed target inputs. A cancelled stream may leave different target and draft lengths. Check the actual offsets and start cold on any mismatch. Never infer a cache hit from matching strings, message counts, or the Python expert-cache metric.

For other adapters, test the same prompt twice, change the next token after a saved boundary, branch after cancellation and compare with a fresh decode. Time first-token latency and entire editor turns separately. Include model calls, output length, cache warmth and user-visible task checks in the comparison. See the [offline replay checks](../native/flash-next/check_prefix.py).

### Porting and profiling

For another model, check the tensor shapes, group sizes and expert count before reusing Metal kernels. A new shared-expert precision or a partial final tile can require separate code. Test target-only decoding and rejected blocks, then vary draft depth and Metal command-buffer limits with the same prompts. Record first-token latency, verification time per round and actual visible throughput separately. See the [measurements](../native/flash-next/RESULTS.md).

MLX builds a lazy computation graph. During Flash Next multi-token verification, Swift calls `asyncEval(h)` every four layers to let Metal execute the prefix while Swift constructs the remaining graph. The final logits read still synchronizes before committing any recurrent state or emitting a correction. Keep the submission interval independent of MTP depth. Compare alternating pairs on the same loaded worker and check exact token IDs, since sustained system load can distort results across separate launches.

## DeepSeek expert reads and GPU overlap

A verification group requests a set of distinct experts at each layer. The host protects the current routes, reserves disjoint slots for missing rows and fences prior Metal users. Hot Metal projections skip negative slot IDs. While they run, the native reader fills demand destinations and the host installs verified speculative rows into separate destinations. Only after those operations complete does the bank publish its mappings. Cold projections then finish the same target computation. A failed speculative read falls back to demand. A failed demand read must leave no partially published row.

The [predictor](../badger_inference/adapters/deepseek_ahead.py) keeps its CPU buffers separate from live MLX slots. At depth one the maximum staging data is about 226 MB. Depth three doubles that. A wider queue changes lead time, not physical SSD throughput. The [measured results](deepseek-prefetch.md) explain why the OpenCode profile keeps one layer. Count useful, late and unused rows separately. Metal and storage timings overlap.
