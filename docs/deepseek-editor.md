# DeepSeek V4.1 Flash in VS Code with expert offload and MTP

> Historical measurements from the retired runtime. For the current setup, see [standalone DSpark](standalone-dspark.md).

For new todo app benchmarks, use the [standard three-file prompt](benchmark-prompt.txt) verbatim. Shorter prompts below document earlier trials and their reproduction.

See [DeepSeek expert loading](deepseek-loading.md) for the follow-up 110 GB profile, the Metal idle experiment and VS Code results. The original baseline is preserved here.

With this checkpoint and short todo task, **Badger finished a warm Agent turn in 40.79 s median, compared with 87.25 s on stock oMLX**. That is 53.2% less elapsed time. The first Badger turn took 86.02 s. The one-minute goal held for the three warm trials only.

| Engine and trial | Created file | Full turn | Input / reused tokens | File call output | File call decode |
|---|---:|---:|---:|---:|---:|
| oMLX first | 82.84 s | 98.01 s | 22,188 / 0 | 385 | 13.91 t/s |
| oMLX warm 1 | 78.23 s | 92.35 s | 22,183 / 0 | 370 | 15.90 t/s |
| oMLX warm 2 | 71.03 s | 87.25 s | 22,184 / 7,659 | 508 | 15.98 t/s |
| oMLX warm 3 | 63.10 s | 77.70 s | 22,189 / 7,659 | 364 | 15.32 t/s |
| Badger first | 78.46 s | 86.02 s | 22,080 / 0 | 296 | 16.55 t/s |
| Badger warm 1 | 34.82 s | 42.35 s | 22,079 / 20,000 | 358 | 19.87 t/s |
| Badger warm 2 | 33.36 s | 39.59 s | 22,079 / 20,000 | 348 | 20.61 t/s |
| Badger warm 3 | 33.82 s | 40.79 s | 22,078 / 20,000 | 358 | 20.70 t/s |

[Editor measurements](deepseek-editor.csv) include the reply lengths and Badger phase timings. Each run created one HTML file via the real VS Code tool. A Node harness with a simulated DOM ran the generated JavaScript. All eight supported adding, reloading and deleting. The first Badger app omitted completion. All other apps handled completion and persisted its state. The prompt did not specify this feature. The harness does not assess visual polish or browser compatibility.

Warm file creation medians were 33.82 s for Badger and 71.03 s for stock. The largest measured difference was prompt reuse. Badger took 16.34 s median to first generated token versus 39.10 s for stock. Measured output lengths also differ. The results do not isolate any single optimization. Stock's MTP was active and the Badger comparison includes both DSpark and verified prompt lookup.

Badger pooled 1,061 after-first IDs over 52.0537 seconds, **20.38 t/s for file generation**, or **19.31 t/s** when including decode of the short final replies. The stock file calls pooled 15.76 t/s using server-reported generation tokens and duration. The two servers use slightly different counting conventions. Use turn time as the primary metric. A repeated task in one workspace is a favorable workload. This is a local comparison against stock and does not establish a regression-free improvement over every earlier Badger build.

### Held-out snippet edits

[Five synthetic edits](deepseek-snippets.csv) used each server's local streaming API after the editor trials, in Swift, Python, JavaScript, Rust and Go order. Use the [exact prompts and expected code](deepseek-snippet-inputs.json). Send one fresh, 160-token-limited request per language to rename a variable or field in a short function. Require the entire snippet, trim outer whitespace and compare every remaining character with the deterministic replacement. Check for a normal stop and the SSE completion marker. Both passed 5/5. Median elapsed time was 8.12 s on Badger and 9.38 s on stock. Stock won the first edit, Swift, 9.38 versus 11.97 s. Badger won the other four. These measure local API responses for new snippets, with no editor tools or repository navigation. They are too small to rank engines by language.

In the CSV files, `first` and `dt` are seconds to the first ID and seconds after that ID for the file call or capped probe. `count` is the number of IDs after the first. `reserve`, `fence`, `submit` and `read` are ms per after-first ID. `miss` includes every logical expert miss and `demand_rows` counts native split reads excluding useful predictions. Blank fields indicate unavailable metrics.

## How to repeat the editor test

Use a single worker on the Mac. Keep another copy of this checkpoint out of memory. Build the existing native reader with `./native/muse/build` if it is missing. This is the measured Badger configuration.

```sh
# From the repository root
model=mlx-community-DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp
BADGER_PROFILE=1 BADGER_DEEPSEEK_SYSTEM_TOKENS=20000 \
BADGER_DEEPSEEK_BRANCHES=1 BADGER_DEEPSEEK_PREFETCH=1 \
BADGER_DEEPSEEK_ELASTIC=0 BADGER_DEEPSEEK_NOCACHE=0 \
BADGER_DEEPSEEK_STAGE=1 BADGER_DEEPSEEK_FIT=1 \
BADGER_DEEPSEEK_KEEP_DECODE=1 BADGER_DEEPSEEK_BALANCE=1 \
BADGER_DEEPSEEK_OVERLAP=1 BADGER_DEEPSEEK_RETAIN=1 \
./badger serve "$model" --ram-gb 110 --optimize auto --compact-agent \
  --lookup 15 --mtp-depth 5 --vscode
```

The existing registration suffices for subsequent launches. DeepSeek uses the oMLX V4.1 loader, MLX Python orchestration, MLX Metal kernels and the parallel native C reader. The separate Swift worker is for other adapters. The 110 GB argument is a decimal target. Badger admitted 4,000 routed expert slots, 59–159 per layer, with 94.28 GB of active MLX allocations at startup. The 8.05 GB DSpark draft head stays resident. Engram uses SSD mapping.

On 24 December 2026 the test host was an M5 Max with 128 GiB unified memory. Each engine ran alone. Use a new VS Code Agent chat each time in the same empty test folder, archive the generated file between turns and send exactly `create me an html js todo app`. Measure one first chat and three subsequent chats per worker. First means the first request on an already loaded worker. OS cache contents were uncontrolled. Use the Copilot event timestamps from the user message to successful `create` and the final assistant turn end. A client may buffer a complete function call before displaying it. It can also show a separate reply after file creation.

The stock test used oMLX 0.8.7, offloaded Engram, 25% expert residency (96 per layer), a 110 GB guard, CED and DSpark MTP with maximum depth five. A temporary authenticated loopback relay kept the VS Code provider, compact instructions and 27 tools the same, then sent the prepared messages to the stock chat endpoint. The relay was removed before loading Badger. Stock used its own prompt formatting, cache, scheduler and tool parsing. The 110 GB guard and Badger's admission budget have different semantics. The answers and token counts vary. Treat this as a comparison of two local configurations, with no claim about all oMLX settings.

## Changes in the V4.1 adapter

- **Exact snapshots.** `BADGER_DEEPSEEK_BRANCHES=1` keeps up to two system boundaries and three prompt ends with 512 MiB total saved tensor bytes and the existing 256 MiB per-state limit. Match the longest exact sequence across branches, leave a token for logits and copy the complete seven-field state before reuse. An ordinary miss clears live state. A hard reset clears snapshots as well. Partial, padded and pending states are ineligible. For workspaces that diverge early, try `BADGER_DEEPSEEK_EARLY_TOKENS=12288` alongside the 20,000 cap. This optional extra boundary costs another prefill pass on a cold request. The editor trial used a single 20,000 cap.
- **Tiny suffixes.** With elastic mode and staging enabled, keep the expanded cache for 1–31 tokens as well as 32–2,304 when the warm-bank and 6.5 GB headroom checks pass. A tiny suffix uses the regular loader. The temporary staging bank still starts at 32.
- **Predictive reads.** `BADGER_DEEPSEEK_PREFETCH=1` with overlap enabled learns up to 8,192 transitions from the current layer, verification width and anchor routes. It can read one likely absent expert for the next layer into private RAM. True router IDs remain authoritative. Wait for a complete read, validate the layer and missing ID, fence the victim slot, then install all six fields. An incorrect guess or read failure goes through ordinary demand I/O. Drain outstanding work on exit. The model cannot know all future routes before evaluating earlier layers.
- **macOS cache bypass.** `BADGER_DEEPSEEK_NOCACHE=1` reopens and verifies each native expert shard on a separate file description before applying `F_NOCACHE`. This covers split native reads and temporary prompt staging. It leaves mapped Engram and vendor reads alone. Keep it off for this setup.
- **Timing.** `BADGER_PROFILE=1` reports slot reservation, the explicit fence, Metal submission, and the native read or staged copy phase in ms per emitted token. The read phase includes host preparation, scheduling and waiting. Concurrent work can overlap. The route outside the bank includes materializing GPU-produced IDs. The first root is yielded before draft verification. The rate is IDs after that root divided by elapsed time to the last ID. It excludes prefill, the first token, tool execution and the final chat reply.

## Controlled tests and caveats

See the [15 API probes](deepseek-cache-trials.csv). Mode uses the elastic bit followed by the cache-bypass bit. Each worker ran a synthetic 5,255-token request three times with a 5,233-token anchor, a 22-token suffix and a 160-token cap. These are truncated performance probes. Each worker returned the same text on its own repeats. The 00 worker's text differed from the other workers. Free memory changed between launches, which changed admission. Do not attribute all between-worker differences to one flag.

| Mode | Slots at decode | First request, s | Warm total, s | Warm decode, t/s |
|---|---:|---:|---|---|
| 00 fixed, cached | 3,920 | 33.77 | 9.56 / 8.92 | 20.39 / 21.92 |
| 01 fixed, bypass | 4,000 | 34.60 | 10.15 / 10.54 | 18.83 / 18.46 |
| 11 elastic, bypass | 4,320 | 36.24 | 14.28 / 14.11 | 19.33 / 20.13 |
| 10 elastic, cached | 4,480 | 34.55 | 13.82 / 13.55 | 20.64 / 21.76 |
| 10b elastic, cached, tiny suffix fix | 4,480 | 34.18 | 9.03 / 8.59 | 21.30 / 23.18 |

Mode 10 resized from 4,480 to 4,000 and back on each warm request. The suffix pass took 6.11 and 6.23 s including resizing. The revised mode skipped both resizes and took 1.55 and 1.72 s. The output matched. A rollback test had warmed part of the expert bank before the 10b series. Its first request is cold only with respect to the prompt. Compare the recorded resize events to isolate the change. The 22-token result does not predict behavior on a 2,000-token editor suffix.

### Same-worker read policy crossover

After two conditioning passes, run normal, bypass, prefetch, prefetch, bypass, normal. Each call uses the same 24-token HTML task and 160 generated tokens. The output digests matched across all six trials. Use 159 after-first IDs per call and pool elapsed times. Disk figures are macOS process read counters across the whole request, including prefill.

| Mode | Decode, t/s | Pooled t/s | Total times, s | Read GB |
|---|---|---:|---|---|
| Normal | 20.28 / 23.31 | 21.69 | 9.833 / 8.975 | 71.38 / 58.93 |
| Bypass | 19.67 / 20.68 | 20.16 | 10.156 / 9.763 | 67.10 / 64.94 |
| Predictive | 22.38 / 22.38 | 22.38 | 9.193 / 9.167 | 59.35 / 60.07 |

Both predictive passes used every scheduled row (540 and 538). Repeated text makes route guesses unusually easy. Ordinary demand misses fell from 2,832 to 2,365 between the outer controls. The measured difference is too small to separate from warming. The experiment provides no evidence for a universal speedup from either setting.

## Rejection and state reuse audit

Run the [offline verifier](../examples/verify_deepseek_rollback.py) with the servers stopped. From the repository, use the same environment as the server command with the following Python setup.

```sh
PYTHONPATH="$PWD" \
BADGER_DEEPSEEK_OVERLAP=1 BADGER_DEEPSEEK_BALANCE=1 \
BADGER_DEEPSEEK_FIT=1 BADGER_DEEPSEEK_BRANCHES=1 \
"$PWD/.badger/venv/bin/python" examples/verify_deepseek_rollback.py "$model" --ram-gb 110
```

The installed oMLX implementation of `mtp_partial_rollback` rebuilds the Engram hash history from the accepted input, truncates compressed growth to full groups and restores the unfinished projection tail. DSpark commits the anchor and accepted features only. Badger keeps its reset-on-error guard.

- After a 125-token prompt, compare independent six-row verification batches with the same accepted tokens and different rejected tokens. At every acceptance depth 0 through 5, all 280 cache fields matched, as did the next two predictions. A two-row control with no accepted draft also matched.
- Against a separate one-row forward after full rejection, 47 of 280 tensors differed, though both greedy predictions agreed. This is consistent with a single-row versus multi-row numerical difference. These tests do not establish universal bitwise equivalence.
- Saving the same 125-token prefix, switching to an unrelated prompt and re-evaluating a 12-token extension produced identical logits to the direct extension. Larger prefixes and different documents can have different numerical behavior.

## What still costs time

For the three warm VS Code file calls, the split path averaged **27.72 ms/token in the read phase**, 0.53 ms reserving slots, 0.20 ms in the explicit synchronization and 0.56 ms submitting the hot projections. Materializing routes and related work outside the bank averaged a further 13.35 ms/token. The latter can wait on the GPU. The native reader overlaps the expert projections where possible. Keep the slot-safety fence. Removing it would risk overwriting an expert while Metal still reads it. Moving the measured reservation loop into Swift or C++ would leave most of the cost intact.

The warm file calls had 21,158 logical misses for 1,061 after-first IDs, or 19.94 per ID. At roughly 18.8 MB per row this is about 375 MB/ID of logical demand before cache hits in macOS. The count is per emitted ID across verified batches. Do not multiply that number by a nominal SSD speed to infer measured physical I/O. Prefetch predicted 383 rows, used 312 and wasted 71. Even with 81% precision it covered only 1.5% of logical misses. The next experiment should measure demand misses avoided by better admission on mixed prompts and reduce the prompt suffix before attempting a runtime port.

Instruments recorded GPU-active intervals for this worker covering 4.10 of 12.65 s during one prefill and 2.01 of 4.48 s during a separate decode. These are unions of active intervals between the first and last sampled GPU commands. They do not measure arithmetic utilization or assign gaps to storage. The Metal-only template omitted custom read markers. Timed benchmark results exclude all trace captures.

### Simultaneous GPU and native read activity

A third sample attached Metal System Trace plus Disk Usage and Disk I/O Latency to Badger during a separate 300-token decode. Export `metal-gpu-intervals` and `RawVirtualfilesystemCalls` with `xctrace export`. Resolve XML references, filter both to the worker PID, take GPU intervals marked Active and select `pread` stacks containing the native `rows.dylib` reader. Clip to the first and last GPU interval, merge each set independently to avoid double counting dispatch threads, then intersect the two unions.

| Activity | Time in the 4,656.77 ms sample |
|---|---:|
| GPU active and at least one native read outstanding | 674.65 ms |
| Native reads only | 2,312.62 ms |
| GPU active only | 1,038.17 ms |
| Neither observed | 631.32 ms |

11,078 clipped native calls accounted for 2,987.27 ms of wall time with at least one call outstanding. **22.6% of that time overlapped the worker’s GPU activity.** This confirms concurrent GPU execution and native read calls. It cannot establish which kernel ran for each call, physical SSD service times, or how much time the overlap saved. The template exported no physical disk-routine rows. Keep this instrumented run separate from throughput results.
