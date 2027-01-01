# Badger Swift experiment

This directory is an optional resident Qwen3-Next runtime for Apple Silicon. It uses the official MLX Swift and MLX Swift LM packages pinned in Package.resolved. The launcher uses Badger's profile, checks memory, and renders the chat template with the same local tokenizer as the server. Swift owns the weights, attention state, model calls, greedy sampling and GPU scheduling. The CLI sends IDs back to Python for text display. The optional VS Code server uses a persistent Swift worker. Hybrid mode continues to use Python.

## Run

Use the native directory in the Badger checkout. Build once on a fresh checkout with Xcode and the Metal Toolchain installed. The build fetches Swift package dependencies. Model weights are always local.

```sh
# From the repository root
cd native
./build
```

For VS Code, start the server from the repository root after building. Stop any existing server for this alias first.

```sh
# From the repository root
./badger serve NexVeridian-Qwen3-Coder-Next-8bit --swift --vscode
```

Keep it running. Choose **NexVeridian-Qwen3-Coder-Next-8bit (Badger)** in a new VS Code chat. From another terminal, run `./badger status NexVeridian-Qwen3-Coder-Next-8bit` to check for `Engine Swift fused`. The worker keeps up to six bounded prompt checkpoints in RAM. It copies the attention and recurrent state only for exactly matching token prefixes. Restarting clears this cache. Long Agent prompts can take several seconds before streaming begins. Badger validates tool calls and the client controls execution. To switch back, stop this server with Ctrl-C and omit `--swift` when starting it again.

See [the local oMLX comparison](Badger-vs-oMLX.md) for streaming timings and reproduction steps.

See [the Q8 Agent benchmark](Agent-Q8.md) for the optional `--compact-agent` setting, timings and trade-offs.

## Local SwiftMetal expert projections

When the sibling checkout contains `../swift-metal/Sources/SwiftMetal/AffineExpertGEMV.swift`
(relative to the Badger repository root), `native/build` links that package locally.
Rebuild after adding or updating the sibling checkout. Without it the built-in kernels
remain available. The optional kernel computes the routed and shared expert down
projections in single-token Qwen decode. MLX owns the buffers and dispatches the
shader with packed Q4 or Q8 weights. Prefill and block verification are unchanged.

Run from the Badger repository root with the selected server stopped.

```sh
native/build
native/bench qwen-coder-fast --compare-metal --tokens 128 --repeats 8
native/bench NexVeridian-Qwen3-Coder-Next-8bit --compare-metal --tokens 128 --repeats 8
```

The benchmark compares all 22,528 first-layer projection values on a deterministic
input with the original kernel before timing. Each variant uses the same loaded
weights and a fresh cache for every run. The first round warms up all variants.
Timed rounds rotate the starting variant. The benchmark reports 127 divided by
median decode seconds for a 128-token run and fails on any token ID difference.
Use `--output` with a fresh JSON filename to keep timings and IDs.

For an individual run set `BADGER_SWIFT_METAL_ROWS` to 2, 4 or 8. Zero or unset
uses the built-in kernel. For example, from the repository root run

```sh
BADGER_SWIFT_METAL_ROWS=2 ./badger serve NexVeridian-Qwen3-Coder-Next-8bit --swift --vscode
```

### M5 Max results, 31 December 2026

The commands above used the default 76-token prompt on a 128 GiB Mac.
Numbers are decode tokens per second. Both checkpoints passed the projection
check. All 36 sequences per checkpoint, including warm-ups, matched that
checkpoint's baseline token IDs.

| Checkpoint | Built-in | 2 rows | 4 rows | 8 rows |
| --- | ---: | ---: | ---: | ---: |
| qwen-coder-fast Q4 | 149.85 | 149.74 | 149.84 | 149.33 |
| NexVeridian-Qwen3-Coder-Next-8bit Q8 | 102.67 | 103.12 | 102.57 | 101.36 |

Q8 with two rows won four of eight rounds against the built-in kernel.
Its median within-round change was −0.05%. The difference between the two
overall median rates (+0.43%) did not translate to a consistent gain. Keep
the original kernels as defaults. This comparison covers a single prompt
and measures full decode throughput, excluding prefill.

## Q8 prompt lookup for code edits

Use this when the prompt contains source code and the answer will include substantial unchanged sections. The current worker uses the original 8-bit checkpoint with the same in-memory FP16 conversion as fused decode. No external draft model is needed.

```sh
# From the repository root
./badger serve NexVeridian-Qwen3-Coder-Next-8bit --swift --lookup 96 --vscode
```

Select **NexVeridian-Qwen3-Coder-Next-8bit (Badger)** in VS Code. Start only one resident Qwen profile at a time. Omit `--lookup` for standard decoding. The flag accepts 0 through 256. The request field `badger_lookup` overrides the server setting, including 0 to disable verification. A larger block amortizes more weight reads when text stays the same and costs more to replay after a mismatch.

After a ten-token suffix matches the current prompt, the next greedy token must also agree. Swift verifies a block with a causal Q8 forward pass on copied attention and recurrent state. Only matching proposals are emitted. A mismatch discards the trial state and replays the accepted inputs. The server never retrieves an earlier answer. Ordinary single-token decoding handles unmatched text. As with other batch shapes, floating-point rounding can affect near-tied logits, so exact output equivalence is workload dependent.

### Reproduce the comparison

Run these in a second terminal with the Q8 Swift server running. The files include prompts, generated text and timings. The edit tasks read three Badger Python source files and leave them unchanged.

```sh
# From the repository root
export PYTHONPATH="$PWD"
PY="$PWD/.badger/venv/bin/python"
"$PY" native/compare_chat.py swift /tmp/edits-q8.json --edits --complete --lookup 96
"$PY" native/compare_chat.py swift /tmp/edits-control.json --edits --complete --lookup 0
"$PY" native/compare_chat.py swift /tmp/fresh-q8.json --lookup 96
```

### Results on M5 Max

Each complete edit was run once per mode after warmup. Output matched ordinary Q8 byte for byte for each pair. The returned Python matched the requested replacements after stripping the Markdown fence and surrounding whitespace.

| Source file | Output tokens | Ordinary total | Lookup total | Lookup decode tokens/s |
|---|---:|---:|---:|---:|
| config.py | 707 | 7.31 s | 2.40 s | 343.1 |
| planning.py | 517 | 5.37 s | 3.58 s | 158.3 |
| swift.py | 662 | 6.87 s | 1.65 s | 510.6 |

The three edits took 19.55 seconds combined with ordinary Q8 and 7.63 seconds with lookup. This suite favors reuse. The independent fresh-code suite measured 104.46 tokens/s median across three coding prompts rotated three times with 256 output tokens. Rates measure visible tokens after the first streaming chunk through the last text. Total time includes prompt processing. Full-file edits and fresh generation are distinct workloads.

## Fast 4-bit profile

The local profile `qwen-coder-fast` uses the same 48-layer Qwen3-Coder-Next architecture, ten routed experts and one shared expert per layer. Badger repacks the original affine 8-bit weights at 4 bits per weight with groups of 64. Explicit 8-bit overrides for the router and shared expert gate remain in place. A SIMD group computes the gate and up projections together. The down kernel computes two adjacent rows per SIMD group, sharing input reads. The original checkpoint remains unchanged. Lower precision can affect code and tool choices.

Start this profile from the repository root after building. Keep just one Qwen server loaded on this Mac.

```sh
./badger serve qwen-coder-fast --swift --vscode
```

Select **qwen-coder-fast (Badger)**. Use Ctrl-C in the serving terminal to release the model before starting `./badger serve NexVeridian-Qwen3-Coder-Next-8bit --swift --vscode` for the original 8-bit version. The 4-bit profile uses a 64 GB planning target. The 44.84 GB checkpoint needs an estimated 52.19 GB at startup.

For new conversions, use the [Badger naming convention](../docs/configuration.md#model-naming-and-provenance). Our original source was `NexVeridian/Qwen3-Coder-Next-8bit`. The new folder and alias are both `OBadger-Qwen3-Coder-Next-4bit`. The existing local alias remains `qwen-coder-fast`.

To reproduce the conversion on a fresh install, use the commands below once. The converter expects the NexVeridian 8-bit shard layout with each quantized tensor and its parameters in the same shard. It requires a new output directory and about 45 GB of free space. The source and the destination can coexist on disk.

```sh
# From the repository root
export PYTHONPATH="$PWD"
PY="$PWD/.badger/venv/bin/python"
ALIAS="OBadger-Qwen3-Coder-Next-4bit"
DEST="$HOME/.config/badger-inference/models/$ALIAS"
"$PY" native/pack4.py "$HOME/.omlx/models/NexVeridian/Qwen3-Coder-Next-8bit" "$DEST"
./badger add "$ALIAS" "$DEST" --port 18106 --ram-gb 64 --batch 2048
./badger serve "$ALIAS" --optimize auto --vscode
```

To measure the live server from another terminal, use the bundled Python and PYTHONPATH above. Set `ALIAS=OBadger-Qwen3-Coder-Next-4bit` for a fresh conversion or `ALIAS=qwen-coder-fast` for the existing local profile. The script writes synthetic prompts, model text and timings to the specified file.

```sh
"$PY" native/compare_chat.py swift /tmp/qwen-fast.json --alias "$ALIAS"
"$PY" native/compare_chat.py swift /tmp/qwen-long.json --alias "$ALIAS" --long
```

### Local measurements

Three coding prompts rotated three times per run on the M5 Max. After one warmup, all 18 responses across two runs streamed 256 visible tokens each. The paired-row build reached 151.80 tokens/s median and the installed endpoint reached 151.52 tokens/s median. Individual requests spanned 150.58 to 152.95 tokens/s. The first text chunk contained one token. Decode throughput measures the remaining 255 tokens from first to last text, excluding prefill. The installed median total was 1.786 seconds, or about 143 tokens/s including prefill. Its median time to first text was 104 ms.

The previous Badger 8-bit run on this suite reached 105.12 tokens/s. The precision change means the comparison does not isolate kernel gains or establish equivalent code quality. With roughly 20K input tokens, the 4-bit median decode rate was 107.62 tokens/s across three 128-token responses. The first took 8.58 seconds including prefill, and exact repeats took 1.21 and 1.22 seconds. A simulated tool round trip passed.

## Standalone benchmark

Stop the Qwen server before running the CLI. The launcher checks the selected server's status and requires a resident plan. Close other large models for comparable measurements. The benchmark never stops or starts a server.

```sh
./bench NexVeridian-Qwen3-Coder-Next-8bit --generate --prompt 'Write a Swift function to reverse a string.' --tokens 128
./bench NexVeridian-Qwen3-Coder-Next-8bit --tokens 64 --repeats 5
```

Use an absolute path with `--output` to save raw timings and input and output token IDs in a new JSON file. Token IDs can reveal prompt contents. The streaming command loads the model once per invocation and stops at EOS or its token limit. It supports text prompts of up to 2,048 tokens and 2–512 output steps. No tools, vision or SSD paging are enabled here.

## Measurement

The launcher runs two Python paths in one child process and then loads Swift in a separate process. It uses one warm-up per path, a fresh cache per sample, the same IDs and fixed-length greedy decoding, including steps beyond EOS if reached. The Python samples alternate order. Timing excludes startup, model loading, chat formatting, final text decoding, and HTTP. Median first-token time covers prompt evaluation through sampling the first ID. Decode throughput is the remaining steps divided by their median duration. The comparison reports the first position at which any run differs from the first timed Badger result.

- **badger** calls the resident server's synchronous Prefix.feed path.
- **python-async** queues the next MLX calculation before reading the previous token.
- **swift** uses the same one-step pipeline with the Swift Qwen3-Next implementation.

This compares complete runtime implementations. The Python and Swift packages may bundle different MLX revisions and kernels. A result here cannot isolate language overhead or establish a speedup over the oMLX application. Run repeated tests on representative prompts before changing the server.

## Fused Qwen Coder decode

Use the installed CLI from this directory. A new checkout needs `./build` once. Stop the Qwen server before starting the benchmark so it can allocate one resident model.

```sh
# From the repository root
cd native
./bench --fused --tokens 40 --repeats 7
./bench --fused --generate --prompt 'Write a Swift function to merge two sorted arrays.' --tokens 256
```

The optional `--fused` flag enables Swift FP16 and the same Metal command-buffer settings for both workers. The Python worker keeps its original parameter precision. Omit the flag to return to the regular path. This is for single-sequence resident Qwen3-Coder-Next 4-bit or 8-bit with 48 layers, 512 routed experts, ten active routes, 2,048 hidden channels, 512 intermediate expert channels, and 64-element affine quantization groups. The CLI and Swift decoder check the layout. The on-disk weights and VS Code server are unchanged.

The standard model handles prefill. Each generated token uses twelve compiled segments, each covering three recurrent layers up to a full-attention boundary. MLX handles full attention, the recurrent state update, and the output vocabulary projection. The custom kernels in `Experts.swift` select ten experts, fuse the gate and up projections, include the shared expert, and mix the results into the residual. `Delta.swift` combines the four-tap convolution, activation, normalization and gate preparation, then fuses output normalization and gating. The path assumes fixed weights and unpadded batch size one. It uses no draft model or cached answers.

### Local results on the 8-bit checkpoint

Seven timed runs per path, one warm-up per path, 76 prompt tokens, 40 greedy output tokens. The prompt asks for a Swift function to merge sorted arrays. All 40 token IDs matched across engines and repeats.

| Engine | Median decode tokens/s | Range | Median first token |
|---|---:|---:|---:|
| Badger synchronous Python | 71.38 | 70.56–71.68 | 110.87 ms |
| Tuned asynchronous Python | 94.62 | 89.96–95.06 | 110.29 ms |
| Fused Swift FP16 | 104.43 | 102.55–104.93 | 112.18 ms |

Swift gained 10.4% in median decode throughput over tuned asynchronous Python. The time to the first token remained similar. The comparison includes different kernels and precision, so it cannot isolate language overhead. FP16 and parallel reduction order can change the selected token, especially on longer prompts or near ties. The benchmark excludes model loading, HTTP, text rendering and tool calls. These are local measurements on one checkpoint and prompt.

A separate 128-token run with five repeats measured 103.18 tokens/s for fused Swift and 93.62 for tuned asynchronous Python. The first difference was at token 44. The longer test therefore covers different continuations.

## Profiling and tuning

```sh
# From the repository root
cd native
./bench --fp16 --tokens 40 --repeats 7
./bench --fp16 --tokens 40 --repeats 7 --tune-metal
./bench --profile --fp16 --tokens 40 --repeats 3 --tune-metal
./bench --generate --fp16 --tune-metal --prompt 'Explain Swift value semantics.' --tokens 128
```

The release build sets NDEBUG for C++ compilation. A CPU stack sample of the previous release found MLX Metal's debug-only verify_graph call in 539 of 1,270 samples inside mlx_async_eval. That check looks up allocations under a shared lock. The check was absent from the rebuilt sample. NDEBUG also turns off other debug assertions. Use a debug build when investigating memory correctness.

The optional `--tune-metal` flag sets `MLX_MAX_MB_PER_BUFFER=4096` and `MLX_MAX_OPS_PER_BUFFER=128` in worker processes only. These thresholds let MLX submit more work per Metal command buffer. They do not reserve 4 GB. They affect both Python and Swift when comparing engines. They leave the VS Code server and shell settings unchanged. Test again with other architectures or longer contexts before adopting these values elsewhere.

The optional `--profile` flag runs Swift alone. Depth 0 reads each ID immediately after submission. Depth 1 submits the next step before reading the previous token. Higher depths defer more reads. A single depth-1 warm-up precedes interleaved samples at depths 1, 2, 4 and 0. Each timed sample includes the final drain. Columns show CPU wall time spent constructing MLX graphs, in asyncEval (including scheduler waits), and reading IDs. CPU is aggregate process CPU time across threads. None of these directly measures GPU kernel time.

On this Mac at depth 1, the BF16 loop spent 19.38 ms per token inside asyncEval before the build change and 12.24 ms afterward. FP16 brought that to 10.92 ms. The larger command buffers reduced it to 9.26 ms. The final profile measured another 1.55 ms building graphs and 0.17 ms reading results. Depths 1, 2 and 4 all yielded about 91 tokens/s. More read-ahead gave no clear improvement. These diagnostics used three repeats of 40 steps per depth. The two BF16 tests also sampled CPU stacks during part of the run, so use the separate seven-repeat comparison for throughput.

## Rebuilt Qwen3-Coder-Next-8bit results

Median decode rates in tokens per second over seven warm repeats with 76 prompt IDs and 40 greedy output IDs. The same 40 tokens appeared in every run, including warm-ups. This shorter test stops before the divergence seen at step 44 in the earlier run. Swift used FP16, and Python retained the original precision. Timings exclude model loading and HTTP. This is one prompt on one machine.

| Engine | Default buffers | Tuned buffers |
|---|---:|---:|
| badger | 70.99 | 71.18 |
| python-async | 79.47 | 94.17 |
| swift | 80.24 | 91.26 |

## Earlier build before profiling

The default Swift coding prompt produced 76 input IDs. Each test used 64 greedy output steps, one warm-up and five measured runs. All runs used the same resident checkpoint. DeepSeek was idle. Swift FP16 ran separately against the original input IDs.

| Runtime | Median first token | Median decode rate |
|---|---:|---:|
| Badger resident | 110.3 ms | 71.49 tokens/s |
| Python MLX with one-step pipelining | 110.4 ms | 79.86 tokens/s |
| Swift MLX with original weights | 112.1 ms | 46.54 tokens/s |
| Swift MLX with FP16 conversion | 111.6 ms | 61.06 tokens/s |

Pass `--fp16` to try the conversion. It converts BF16 parameters in memory only, keeping packed quantized weights intact. Allow extra memory while replacing tensors. The Swift Qwen3-Next implementation checks for FP16 embeddings before using compiled decode segments. Changing precision can change outputs.

Both Python paths agreed for all 64 tokens. The two Swift paths agreed with each other and first differed from Python at token 44, choosing `left` where Python chose `arr1`. Each path reproduced its own sequence across all six samples. Timings beyond token 43 therefore include different generated content. The Python asynchronous path is a benchmark prototype only. No production model routing has changed.
