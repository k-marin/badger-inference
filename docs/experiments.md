# Engineering record

## From vocabulary inspection to offloading

The first investigation used Qwen4-35B-A3B-oQ8e-mtp. Its tiktoken.model stores Base64-encoded byte strings and ranks. For example, Y2F0 decodes to cat, ID 4466. Without a leading space, the Swift keyword precedencegroup was represented by preced, ence and group (25317, 738, 3938). A keyword can be generated without a single matching vocabulary entry. Editing the vocabulary alone does not teach Swift.

The Qwen4 embedding and output matrices map 248,320 rows to 2,048 features. The checkpoint also has a separate n-gram table split into 128 parts. Its SSD setting is specific to that table. Badger's current expert paging addresses a different storage problem. Qwen4 is not the Qwen3-Coder-Next model tested below.

The earlier omlx-refresh utility compared the authenticated oMLX /v1/models endpoint with VS Code's saved provider list. Badger has its own registration command because its servers are separate from oMLX discovery. The existing omlx-refresh and muse-spark commands remain independent.

## Muse Spark on the 128 GiB M5 Max

See the [Metal slot results and reproduction steps](muse-spark.md) for the follow-up to the original experiments below.

The installed oMLX server recognized Muse Spark but refused a normal load with HTTP 507 at an approximately 102 GiB dynamic ceiling. Its experimental expert-offload allowlist did not cover muse_spark at the time of testing. The solution was a standalone text loader using the oMLX-bundled Python and MLX libraries. No modification to the application bundle was needed.

| Measurement | Value |
|---|---:|
| Advertised model | Muse Spark Open 816B, 42B active |
| Indexed safetensors files | 33 |
| Indexed tensor payload | 260.260 GB (242.39 GiB) |
| Directory including ancillary files at measurement | 263.33 GB |
| Non-expert payload | 10.615 GB |
| Expert payload | 249.645 GB (232.5 GiB) |
| Layers × experts | 62 × 256 |
| Selected experts per layer per token | 8 |
| One expert including scales and biases | 15 MiB |
| Expert bytes for a cold single token | 7.265625 GiB |
| Packing | 2-bit experts, group size 64 |
| Other tensors | 2–4 bit projections, 4-bit embeddings, 6-bit output head, FP32 routers and BF16 norms |

The original model card used a 4-bit label. Header widths and per-projection metadata showed mixed precision. Counting the stored logical tensor shapes gave about 820 billion entries and an effective 2.54 bits per entry including scale and bias overhead. That calculation and the rounded 816B model name use different accounting. The original weights were left intact. GB means decimal gigabytes, GiB means powers of two.

## Iterations and evidence

The first read-only trial fetched 7.27 GiB across 4,464 synthetic row reads in about 1.25 seconds. This measures a storage access pattern and may include OS caching. It is not generation throughput.

The first prototype kept non-expert weights in RAM, staged selected expert projections on demand and switched to a compact index space for GPU computation. It completed a capital-city prompt and a multiplication prompt. Early decode approached one token per second on short samples. Later work added streaming, authenticated custom headers, native Muse ATEM tool calls and reusable KV prefixes. The client executes approved tools.

VS Code initially rejected prompts at a 4,096-token input budget. The standalone server and provider moved to 45,056 input and 4,096 output tokens. A dedicated header resolved a separate 401 in the original client. A 7,319-token greeting with editor context took over four minutes. A repetitive 4,128-token stress test produced a wrong arithmetic answer despite completing successfully. Throughput tests are not accuracy benchmarks.

The early fixed 32-expert cache gained a configurable process target. A 100 GB target allows roughly 90 experts per layer with short context and ample headroom. Memory pressure often lowers that number. Frequent evictions under brief pressure led to throttled ordinary warnings and immediate critical-pressure responses.

### Prompt processing measurements

The original prompt loop reread banks every 2,048 tokens. The grouped implementation retained 2,048-token attention tiles but fetched the union of selected experts per layer for a pass of up to 20,480 tokens.

| Scope | Earlier | Grouped |
|---|---:|---:|
| Identical 17,597 synthetic tokens, first two Muse layers | 21.37 s | 5.72 s |
| Expert reads on that two-layer test | 3,827 | 497 |
| Full-model runs with similar prompt length | 530.8 s | 120.9 s |
| Full-model expert reads | 98,750 | 15,351 |

The two-layer comparison found zero difference in tested logits and KV arrays. The full runs used different content and output lengths (nine generated tokens versus one). The observed 4.4-fold elapsed-time ratio is illustrative, not a controlled speedup or a promise. These measurements came from the Muse prototype before the reusable Badger refactor.

### Badger checks

Both the 2-bit Muse bank and 8-bit Qwen bank matched the corresponding full first-bank operator exactly on the tested inputs, including a second pass with cache hits. Badger's Muse server selected lookup_status for ticket 37, accepted a mock result and answered violet. It reused 196 of 230 prefix tokens. Qwen3-Coder-Next generated 42 and Rome over streaming and regular HTTP. The latter model has 48 banks of 512 experts with 3.1875 MiB per row. Its non-expert payload is 2.514 GB.

A separate VS Code settings fixture verified registration, authentication (401 without the header, 200 with it), live RAM changes, removal and preservation of unrelated settings. The original Muse server was exercised through the VS Code UI. Badger's new entries were tested at the configuration and HTTP levels.

## Reproduce

From the checkout, use `./test` for offline tests, `./badger verify muse-spark` for the first bank, and `./badger verify qwen-coder` for the other layout. For the two-layer comparison, run the script with a Metal-capable interpreter. Stop large servers first to reduce contention.

```sh
R=/Applications/oMLX.app/Contents/Resources/Python
PYTHONPATH="$R/framework-mlx-base/lib/python3.11/site-packages" \
  "$R/cpython-3.11/bin/python3.11" -B examples/compare_prefill.py --tokens 17597
```

For the complete service, start one profile, run examples/client.py twice with identical prompts, then change one suffix. Log prompt length, reused prefix, reads, hits, elapsed time and peak memory. Compare cold and warm runs separately. The scripts use local data and do not submit measurements externally.

## Automatic loading on the 128 GiB Mac

With the other server stopped and 100 GB configured, auto selected resident for Qwen3-Coder-Next and loaded all 48 banks. A streamed arithmetic request returned 42 in 6.6 seconds. Subsequent requests produced a lookup_status call for ticket 37 in 0.5 seconds and the final reply violet in 0.2 seconds after a simulated tool result. All three logged zero expert reads during generation. The endpoint was already registered in VS Code. These tests used the local HTTP clients and excluded server startup.

At 24 GB, auto chose hybrid for Qwen and returned 42 in 5.4 seconds. At 30 GB, Muse chose hybrid and returned 42 in 11.8 seconds. These are single short prompts with different templates and cache states. They do not predict the latency of a long VS Code Agent conversation.
