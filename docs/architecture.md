# How Badger runs a model larger than RAM

Badger uses MLX for numerical operations and Metal for acceleration. The operating system and other programs share the same physical memory with the GPU. The original checkpoint stays on the SSD. The loader reads selected expert rows into a bounded cache. Nothing is requantized or pruned.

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
| [Engine](../badger_inference/engine.py) | Base-network construction, expert selection, cache, verification and GPU execution |
| [Memory policy](../badger_inference/budget.py) | Live target, memory pressure, swap, trimming and local progress reporting |
| [Muse tower](../badger_inference/adapters/tower.py) | Muse text architecture, attention tiles and grouped long-prompt evaluation |
| [Qwen3-Coder protocol](../badger_inference/adapters/qwen.py) | Native function templates, streamed XML parsing, argument validation and tool history |
| [Muse protocol](../badger_inference/adapters/protocol.py) | Recipient formatting, function definitions, tool results and schema checks |
| [Server](../badger_inference/server.py) | Native chat templates, prefix reuse, greedy decoding, HTTP and streaming |
| [VS Code](../badger_inference/vscode.py) | Local key generation, backups, registration and removal |

## Read path

1. Read config.json and the weight map. For an unindexed model, recognize standard model.safetensors and numbered shards. Parse each header and validate tensor bounds and sizes. Ignore unindexed sidecar weights when a map is present.
2. Identify expert banks under `model.layers.N.mlp.switch_mlp` or `block_sparse_moe.switch_mlp`. Each bank has gate, up and down projections. Each projection contains a uint32 packed weight, scales and affine biases with expert ID on axis zero. Derive dimensions and byte counts from the files. Validate the packed width against group size and bits.
3. Build the text tower with lazy MLX parameters. Detach the native expert blocks before evaluation. Quantize the base layer structure according to checkpoint metadata, then load all non-expert tensors strictly. A missing tensor fails the load.
4. Let the architecture's router select the experts. Deduplicate their IDs, serve cache hits, and read only the missing rows using up to six workers. The offset is the data start plus expert ID times the projection's row size. Pack the result, remap IDs into the compact range, then call MLX SwitchGLU with the original bit width for each projection.
5. During prefill, retain commonly selected experts using decayed counts. During decoding, favor recent selections. Grouped Muse prefill shares one expert read across multiple attention tiles. The native adapters use the original MLX-LM forward path with smaller batches.
6. Reuse the last identical token prefix when every cache supports trimming. Recompute at least the last prompt token for the logits. Recurrent state such as Qwen3-Next's array cache is reset between requests when it cannot be trimmed. The disk expert cache and the attention cache have different jobs. Neither persists prompt content to disk.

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
