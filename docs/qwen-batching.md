# Concurrent Qwen requests

For resident MLX Qwen3-Next checkpoints, start with two active requests.

```sh
./badger plan qwen-coder-fast --max-concurrent-requests 2
./badger serve qwen-coder-fast --max-concurrent-requests 2
```

The default is one. Values from two through four enable MLX-LM continuous batching. Both batching and the optional ANE setting select resident MLX, including with `--optimize auto`. They require resident experts. Swift, hybrid expert paging and DeepSeek are unsupported in this mode. Use the same flags with `plan` to include extra context and recurrent state in the memory estimate.

HTTP handlers send independent requests to one MLX scheduler. It admits new work between steps, processes one prompt chunk at a time (up to 512 tokens) and decodes active sequences together. The waiting queue holds twice the active limit. A full queue returns 503 or an error event on an open stream. A slow consumer can lose its slot after 256 unread tokens. A streaming disconnect releases the slot once a write fails. Status shows the active count. Each response has its own usage, including the optional final SSE usage event.

Batched requests start with fresh caches. The serial prefix cache and VS Code single-request speed meter are bypassed. Repeated long prompts may cost more. Use the default for a single conversation.

## Flash Next Q4

Use the full Jundot Qwen3.8 Flash Next oQ4e checkpoint with zero preloaded PLE shards. The same local model alias works in both modes.

```sh
./badger plan Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --max-concurrent-requests 2
./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --max-concurrent-requests 2
```

For the optional Core ML experiment, install the dependencies below and use the following command after stopping the previous server.

```sh
./badger serve Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --max-concurrent-requests 2 --ane-layers 1 --ram-gb 100
```

Either feature selects the MLX text model with per-request sparse attention, recurrent and n-gram caches. The loader maps the 32 GB PLE table from the checkpoint and loads 73.26 GB of target weights. At a 131,072-token window the estimated total is 93.12 GB for two requests or 95.30 GB with one Core ML layer. Check available RAM with the same flags on `plan`.

This path uses greedy target decoding. It disables MTP, Swift prompt copying and cross-request prefix reuse. A positive `--mtp-depth` is rejected. Omit both feature flags to use Swift again. Q8 uses the Swift pager by default. See [predictive SSD reads](flash-ssd.md) for the separate Q4 and Q8 MLX pager. Tested with the bundled oMLX environment containing mlx-vlm 0.8.1 and mlx-lm 0.32.3.dev8+g0d4d3d04f.

## Experimental Neural Engine prefill

Core ML is optional. With a standalone environment install `coremltools==9.0` alongside the regular dependencies. For the bundled oMLX Python 3.11 environment on Apple Silicon, install the optional wheels from the repository root using a separate pip.

```sh
python3 -m pip install --target .badger/ane --python-version 3.11 --only-binary=:all: --no-deps \
  coremltools==9.0 'protobuf<6' attrs cattrs pyaml pyyaml packaging tqdm sympy mpmath
./badger serve qwen-coder-fast --max-concurrent-requests 2 --ane-layers 1
```

The default is zero layers. Each requested layer starting at layer zero compiles its dense shared expert from local weights. Core ML must prefer the Neural Engine for the projections and pass a numerical probe within 2% relative L2 error of MLX. The server logs setup failures and continues with MLX. Look for `ANE prefill layer` to confirm a real prompt reached the Core ML path. Hardware scheduling remains under Core ML control.

The GPU processes routed experts while Core ML works on complete 512-token shared-expert tiles. Short tails, decode and failures use MLX. FP16 rounding can change generated tokens. More layers add compilation time and memory. The planning allowance is an estimate.

## Local checks on M5 Max

On the 44.84 GB Qwen Coder Next Q4 checkpoint with two slots, two identical 67-token prompts capped at 64 generated tokens each completed in 5.43 s sequentially and 3.16 s concurrently. Both used the same batch-enabled server with ANE disabled. This single pair measures aggregate throughput. It does not compare against the default Swift worker or cached conversations.

A separate 1,092-token prompt requesting one output token took 729 ms with MLX alone and 750 ms with one Core ML layer (median of three warm HTTP requests per configuration). The first layer's startup probe had 0.57% relative L2 error. Leave ANE disabled for this workload.

### Flash Next Q4 checks

With a temporary 65,536-token profile and two slots, two 48-token replies took 2.35 s sequentially and 2.31 s concurrently on the same MLX server. A third waiting request joined as a slot freed. A separate run paired an 8,623-token prompt with a 23-token prompt. Both produced the expected answers. Streaming a required tool call returned validated arguments and a usage event.

A 554-token prompt with one output token took 538–563 ms with MLX alone and 543–544 ms with one Core ML layer (two warm trials each). Layer zero processed 512 tokens through Core ML and had a 1.67% relative L2 probe error. These small samples establish no clear speed advantage. The full 131,072-token window and four-way concurrency remain untested.

## Flash Next Neural Engine trials

Run these experiments with the server stopped. They use the full local Q4 target and the optional Core ML dependencies above. The command neither starts an HTTP server nor changes a saved profile. It writes JSON lines to stdout and diagnostics to stderr.

```sh
./badger ane-trial Jundot-Qwen3.8-Flash-Next-oQ4e-mtp
./badger ane-trial Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --trial draft
./badger ane-trial Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --trial routes
./badger ane-trial Jundot-Qwen3.8-Flash-Next-oQ4e-mtp --trial shared
```

**Draft.** MLX trains a small feed-forward language model for five epochs on the Python files under `badger_inference` excluding files starting with `ane`. The weights stay local. Changes to the source corpus can change the results. The draft sees four tokens, uses 64-dimensional embeddings, a 512-unit hidden layer and the 2,048 most common tokens. The CPU looks up embeddings and selects tokens. Core ML runs the two learned projections. No target hidden states are inputs.

A background worker scores continuations for 256 possible next tokens as the GPU processes the current block. The `ahead` variant only uses a cached proposal when the actual last token matches one of those alternatives. The `always` variant also runs a synchronous prediction on cache misses. Flash Next verifies each proposed token, commits only accepted positions to the cache and supplies the correction or bonus token. The trial compares all output IDs with greedy MLX. Decode time starts after the first token. Training, compilation and prefill are excluded.

**Routes.** At layers 4, 20 and 36 (zero-based), the experiment feeds the current expert input through a future layer's gate. The GPU continues computing the real route. Each prediction is compared with the actual ten experts. The deadline is when the host reaches that future expert operation. This is a conservative timing proxy. The source activation transfer and background dispatch are included. For these small projections Core ML preferred the CPU at one row. The trial repeats the input across 256 rows to obtain a Neural Engine compute plan. This introduces extra work. The Q4 expert weights are resident and no speculative SSD reads are issued.

**Shared experts.** The experiment compiles eight layers and enables the first 0, 1, 4 or 8 in forward and reverse order. Each visit uses a warm-up and two timed prefills from fresh caches. The first greedy token is checked for each run. This check cannot establish equivalence over a whole completion.

All three experiments check Core ML's preferred compute devices for the projections. Actual execution is scheduled by macOS. These are isolated experiments with one coding prompt and one padded prompt. They do not enable draft or routing changes in the server.

### Flash Next Q4 trial results on M5 Max

[Recorded JSON lines](flash-ane-results.jsonl) combine the draft and shared trial with the expanded routing run. The checkpoint was Jundot Qwen3.8 Flash Next oQ4e. Each decode produced the same 64 IDs on a Python binary search prompt. Times below cover 63 tokens following the seed.

| Decode | Mean of two runs | Accepted proposals per run |
| --- | ---: | ---: |
| Greedy MLX | 1.369 s | — |
| Draft every eligible step | 2.162 s | 11/51 |
| Draft only from background results | 1.776 s | 7/30 |

| Layers ahead | Expert overlap | Forecasts ready | Median lead | Timely matches among newly selected experts |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 61.3% | 0/189 | −1.019 ms | 0/1,184 |
| 2 | 49.4% | 0/189 | −0.744 ms | 0/1,310 |
| 3 | 54.6% | 0/189 | −0.122 ms | 0/1,199 |
| 4 | 49.6% | 189/189 | 0.209 ms | 427/1,131 |
| 8 | 37.8% | 189/189 | 1.475 ms | 368/1,242 |

Newly selected experts are absent from the previous token's selections at the same destination layer. They can still be in memory. The sampled destination layers differ across distances. For four layers ahead, copying the previous token's routes would match 729 of 1,860 experts (39.2%). Each prediction cost about 2 ms including the input transfer. The four-layer lead may be too short for useful I/O.

Median prefill time for 1,054 tokens was 904 ms on MLX, 904 ms for one offloaded layer, 935 ms for four and 967 ms for eight. The MLX baseline varied from 841 to 966 ms across the run. All first tokens matched. Leave ANE disabled by default pending a consistent end-to-end gain.
