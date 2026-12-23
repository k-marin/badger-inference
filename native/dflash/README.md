# Qwen3-Coder-Next Q8 with parallel speculative decoding

This is an opt-in Swift Metal experiment for the NexVeridian Qwen3-Coder-Next-8bit profile. The normal worker remains separate. The 84.66 GB target still uses Q8 weights and FP16 compute. A second local model, [z-lab/Qwen3-Coder-Next-DFlash](https://huggingface.co/z-lab/Qwen3-Coder-Next-DFlash), adds about 948 MB of weights on disk plus buffers and cache in memory. The weights are pinned to revision 6d741db11b89d7ea80a423b109f0424817ce8f1b and checked against SHA-256 before launch. No downloaded Python code runs.

## Start and stop

Run one server at a time. From the Badger root, after stopping any prior instance with Ctrl-C and unloading this checkpoint in oMLX, start the experimental server.

~~~bash
BADGER_DFLASH=1 ./badger serve qwen-coder --swift --compact-agent
~~~

Select **qwen-coder (Badger)** in VS Code. The alias and port are unchanged. The server prints draft, verification and repair timings to stderr. A draft trace confirms that this worker is active. Stop it with Ctrl-C. To return to the previous pattern-only worker, run the following command.

~~~bash
./badger serve qwen-coder --swift --compact-agent --pattern 64
~~~

The DFlash worker ignores prompt lookup and numerical pattern settings. It proposes up to 15 tokens after the first Q8 prediction, with a 0.60 confidence cutoff and fused expert kernels. Q8 verifies the proposed sequence causally. Rejections trim attention KV and recompute the recurrent state of the accepted prefix from cached intermediate tensors. The draft sees up to 512 prompt feature positions and then accepted output. The target keeps full context. Different reductions and block sizes can change greedy text. Test generated code before use. Very long prompts, cancellation and all tool combinations have not been exhaustively tested.

## Benchmark the running server

~~~bash
R=/Applications/oMLX.app/Contents/Resources/Python
export PYTHONPATH="$R/framework-mlx-base/lib/python3.11/site-packages"
out=$(mktemp -d)
"$R/cpython-3.11/bin/python3.11" native/dflash/bench.py "$out/test.json" --controls --repeats 3
~~~

The four printed measurements after the task name are visible token count, streamed decode tokens/s, end-to-end tokens/s and stop reason. Todo uses the exact short prompt and a 4096-token cap. The LRU, CSV and queue controls measure the first 512 tokens. These requests have no Agent tool context. Prefix checkpoints can be reused on repeats. No completion is cached.

## Rebuild

The local binary and tensor file under native/.build-dflash are already installed on this machine and ignored by Git. For a fresh build on macOS with Xcode and network access run ./native/dflash/build. It creates a separate checkout, patches the pinned mlx-swift-lm source to expose hidden states and recurrent repair, and builds the worker. The normal Swift checkout is untouched. Rebuilding leaves the isolated project directory in native/.build-dflash for inspection.

## Profiling long Agent prompts

Set `BADGER_PROFILE=1` alongside `BADGER_DFLASH=1` to log verification time by proposed block width. Each line gives block count, accepted prefix positions including the initial token, and cumulative microseconds. Use the final token count and total decode milliseconds for throughput. Stop tokens can end a block early. Replay measures host time including scheduling asynchronous repair, so GPU time can overlap other phases.

The isolated build now applies `mlx-attention.patch` to MLX's C++ Metal dispatch. It selects the existing split-K kernel for eligible FP16 queries on NAX-capable GPUs with batch 1, 16 query heads, two KV heads, head dimension 256, 2–16 query positions and at least 4096 keys. The fallback override requires causal attention. Explicit array masks, sinks, positive sliding windows and log-sum-exp outputs remain excluded. The Q8 weights and draft cutoff (0.60) are unchanged.

### M5 Max validation, 2026-12-23

In three fresh VS Code Agent chats per build, select qwen-coder (Badger) and submit this exact prompt with the same workspace and 27 tools available.

> create todo app html js. Return the complete standalone HTML in chat only. No tools or file edits.

| DFlash build | Decode tokens/s in order | VS Code elapsed seconds | Mean verification ms/block |
| --- | --- | --- | --- |
| Previous | 130.86, 131.87, 130.11 | 33, 20, 16 | 33.49 |
| Split-K | 147.89, 146.68, 144.71 | 22, 15, 15 | 29.53 |

The worker timed generation separately from prompt processing. The new runs generated 1889, 1887 and 1874 tokens. The first processed all 20,325 input tokens. The repeats reused 18,432 prefix tokens each. Output length and Agent context vary, so wall time is descriptive. All three ended with closing HTML in chat. The apps were not executed.

Across 1022 blocks the new worker averaged 37.76 ms and 5.53 tokens per block. Q8 verification took 78.2%, drafting 14.7%, repair scheduling 3.8% and other work 3.4%. Widths 2–4 accounted for 406 blocks and 8.70 seconds of verification. Saving 0.90 ms per block overall would reach about 150 tokens/s at the same acceptance rate. Profile short-block projection and expert kernels before considering a CPU rewrite.

The isolated test measured a chain of 12 attention calls at width 12 with 20,480 keys. Median time over five trials fell from 14.26 to 1.85 ms. Across 75 FP16 cases at five context lengths, the maximum absolute error against separate causal prefix calls was 0.0001221. This checks attention numerics only. Greedy output can still change near a tie.

## Q8 expert and recurrent verification update

The Q8 Metal down projection now processes four neighboring rows per SIMD group. Each group reuses the same activation loads. The gate and up projections retain one row per group. In a synthetic activation chain through 48 real expert layers, the four-row variant reduced width-two time from 7.825 to 7.545 ms and width-four time from 13.132 to 12.755 ms. Seven alternatives matched the baseline outputs at widths 2, 4, 6, 10 and 16.

The Qwen3Next patch compiles the gated delta calculation per block width. When a proposed suffix fails verification, the worker reuses the evaluated query, key, value and gate tensors to rebuild recurrent state for the accepted prefix. It retains FP32 recurrence, FP16 compute and the existing Q8 checkpoint. The original path handles prefill and unsupported shapes.

On one 512-token control the first recurrent layer matched the previous output, convolution window and recurrent state for all 76 checked blocks. The instrumented worker and prior release produced identical token IDs for that control. All 23 project tests passed.

### VS Code Agent results on the M5 Max, 2026-12-23

Same todo prompt as above, 27 tools, 4096 output limit, Q8, DFlash cutoff 0.60. Each request used a fresh chat. Rates use the worker's generated tokens divided by decode time.

| Request | Input tokens | Reused prefix | Generated | Decode tokens/s | Server seconds with prefill |
| --- | ---: | ---: | ---: | ---: | ---: |
| First after restart | 20327 | 0 | 1866 | 143.36 | 26.4 |
| Warm 1 | 20330 | 18432 | 1895 | 152.26 | 14.4 |
| Warm 2 | 20325 | 18432 | 1888 | 151.48 | 14.4 |
| Warm 3 | 20321 | 18432 | 1888 | 151.23 | 14.4 |

The warm median rose from 145.70 tokens/s across two prior warm runs to 151.48 across three new warm runs. Verification dropped from 29.60 to 28.08 ms/block and repair scheduling from 1.42 to 1.05 ms/block. The first request included 13.38 seconds of prefill. Across all four requests the aggregate decode rate was 149.51 tokens/s. VS Code reported 14 seconds and displayed closing HTML on each warm run. The first completion was measured at the server only. Generated apps were not executed. A separate simulated tool round trip passed.
