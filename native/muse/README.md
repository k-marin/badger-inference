# Muse Spark expert paging and verified edits

The target is **20 generated tokens per second** with the original 260.26 GB checkpoint and a 100 decimal GB Badger target. All measurements here are single-client, one engine at a time on a 128 GiB M5 Max. [Earlier runs](../../docs/muse-spark.md) describe the loader, format, editor registration and control results.

See [the latest timing results](PAGING.md) for long prompts, mixed coding, repeated edits, VS Code and the full attention cache comparison. The numbers below describe the preceding build.

**The preceding build exceeded 20 t/s on all six warm repeats of one short Python edit series.** The pooled rate for those six was 21.80 t/s during generation and 7.21 t/s across complete requests. Across 36 verified edits including the initial pass and longer functions, the corresponding figures were 14.06 and 5.42. The seven mixed coding requests measured 5.87 and 3.22. The 20 t/s goal remains open for general coding and the editor.

## Run from the Badger checkout

Unload other engines before starting a verifier or the server. Building the optional reader requires the macOS command line tools. The build creates a local dylib under `native/.build-muse`. It never writes to the checkpoint.

```sh
./native/muse/build
./test
./badger verify muse-spark
PY=/Applications/oMLX.app/Contents/Resources/Python
export PYTHONPATH="$PY/framework-mlx-base/lib/python3.11/site-packages"
"$PY/cpython-3.11/bin/python3.11" -B native/muse/verify_pair.py
BADGER_PROFILE=1 ./badger serve muse-spark --ram-gb 100 --muse-draft 6 --vscode
```

Choose **muse-spark (Badger)** in VS Code Ask. Keep the same chat for follow-ups. To reproduce the measurements, start with an idle fresh server for each suite. Run the [seven requests](../../docs/muse-spark.md#reproduce-on-any-configured-text-alias) in a second terminal. Then run the checked edit series below. Use the same input order, memory setting, server lifetime and background workload when comparing versions.

```sh
PY=/Applications/oMLX.app/Contents/Resources/Python
export PYTHONPATH="$PY/framework-mlx-base/lib/python3.11/site-packages"
for variant in filtered loop compact aggregate
do
  "$PY/cpython-3.11/bin/python3.11" -B examples/benchmark_muse_edits.py --case "$variant"
done
```

The edit client changes the target multiplier on every request. It requires an exact match after stripping outer whitespace and a clean stop. It reports pooled throughput after the first visible chunk and separately includes the entire HTTP request. A displayed time in VS Code also includes client work.

## Controls

| Control | Default when applicable | Effect |
|---|---|---|
| `BADGER_NATIVE_READS` | 1 if built | Dispatch positional reads into disjoint MLX-backed ranges through [C](rows.c). The call joins all tasks before use. Missing library falls back to Python workers. |
| `BADGER_LOOKAHEAD` | 1 with native reads | One layer ahead, evaluate the next router on the current residual. Stage at most one missing high-margin expert in a separate CPU buffer. |
| `BADGER_MUSE_ADAPT` | 1 | Apportion equal-sized slots using each layer’s distinct expert count over prompt slices. The global pressure controller still caps total slots. |
| `BADGER_MUSE_PAIR` | 1 | Share activation loads between the two affine Q2 projections in [Metal](../../badger_inference/adapters/muse_metal.py). Requires group size 64, two 4096 dimensions, eight experts and a single token. |
| `BADGER_MUSE_PIPELINE` | 1 | Submit routing and small expert operations early. Each layer owns its bank. Synchronize before reuse across passes. |
| `BADGER_MUSE_OVERLAP` | 1 with native reads | Stage the next layer’s selected rows for prompt batches of 6,144 tokens or more when memory allows. |
| `BADGER_MUSE_FREQUENCY` | 1 | Favor frequently used experts. With drafting and history, choose among four recent routing traces. |
| `BADGER_MUSE_HISTORY` | 1 with drafting | Use previous routing patterns to prioritize row retention. |
| `--muse-draft N` | 0 | Propose up to six tokens from earlier matching token sequences. The full Muse target verifies them causally in one block. Drafts also cover validated editor calls unless `BADGER_MUSE_TOOL_DRAFT=0`. See the [VS Code profile](../../docs/muse-spark.md#vs-code-speed-profile). |
| `BADGER_METAL_ROWS=0` | opt out | Return to the NumPy pager. Leave drafting off for the original control. |

Use a zero value to disable an individual environment switch at startup. Do not replace an in-use library in place. The build script moves the new file into place atomically. Restart Badger to pick it up.

## Correctness and transfer to another model

* Verify the exact tensor packing and the expert activation before specializing a projection. The paired projection check compares the up and gate results separately on eight random vectors per layer, across eight routed experts on layers 0, 13 and 50. All 1,572,864 BF16 output values matched. The bank check exercises misses, hits, replacements, resizing and the zero-capacity path.
* The router retains authority over every expert ID and weight. A prediction must match both layer and expert. A miss or a failed speculative read falls back to checked demand I/O. The extra staging area is one row, 15 MiB on this checkpoint. The prediction margin of 0.12 is specific to this router.
* Keep the usual compact layout for grouped prompt work. Padded batches can change reduction order. Compare repeated answers, individual IDs and KV offsets. Even in greedy mode, changing batch shapes can change a close argmax. One experimental prefill layout changed Swift Markdown fencing with zero draft proposals. Do not assume universal bitwise equivalence.
* The request-local [n-gram model](../../badger_inference/muse_draft.py) needs no second checkpoint. It matches at least three recent token IDs and backs off after a full rejection. On the first mismatch the target supplies the replacement. Every KV layer must trim the rejected suffix and land at the expected offset. The server never streams an unverified draft. A separate neural draft model would consume RAM currently used to avoid expert reads.
* The Muse driver is Python MLX. Native C handles parallel I/O and Metal handles the paired projection. A Swift driver would have to preserve the same cache ownership and ordering. Porting the driver alone would leave the volume of required weight reads unchanged.

## What the traces showed

A diagnostic compared four tasks after four seven-token repetitions of a Swift sum. It measured 171 decode steps after the first token across Swift sum, Swift palindrome, Python evens and an HTML prefix. These were separate passes through the model with per-layer tracing enabled. The token IDs agreed on the four tasks. The table records logical cache misses during decode. It excludes prompt reads, EOS and unused predictions.

| Diagnostic pass | Misses | Pooled decode t/s |
|---|---:|---:|
| Initial reusable slots | 11,188 | 5.16 |
| Native reader and kernel experiment | 10,904 | 5.47 |
| With layer sizing and predictive reads | 10,127 | 5.80 |

Of 2,040 scheduled predictions, 1,528 were used across that last run including warm-up. About half of selected expert IDs were duplicates within an eight-token group. Those duplicates were already cache hits in the sample. Batching has to save actual work and pass causal verification to help. A separate warm, verbatim 24-token copy experiment recorded 22.03 and 35.69 t/s with 18 of 18 draft tokens accepted. A greedy warm pass reached 14.50 t/s. This is a best-case repeat.

The original history policy retains only routed expert IDs for up to 20 decode steps per layer in the previous answer. Earlier predicted uses get priority. Each layer abandons the prediction when less than half the current selection overlaps the recorded step. It only runs with drafting enabled. Set `BADGER_MUSE_HISTORY=0` to disable it. For prompts with at least 32 reused tokens and 2–16 fresh tokens, Badger can use a temporary bank up to 1 GiB per layer, released after use. This protects the previous working set. The normal pressure guard still applies.

| Warm edit series | Without history | Earlier uses first | Also protect against short prompt eviction |
|---|---:|---:|---:|
| Filtered loop, 32 output tokens | 6.41 | 11.32 | 13.63 |
| Plain loop, 25 output tokens | 7.99 | 12.26 | 14.36 |

Each entry pools five different target multipliers after the first change. These are exploratory runs with varying initial cache contents. The first series without history followed the general coding suite. The last two began on fresh servers. Do not attribute the whole difference to one switch.

## Editor check

On the first installed build with drafting enabled, before adding the history policy, VS Code Ask sent seven tools per request. A new chat asked for the Swift sum. Two follow-ups supplied the filtered Python loop and changed the multiplier from 2 to 3, then from 3 to 4. The UI displayed the expected Swift sum and both requested multipliers. VS Code displayed zero token counts. The input and timing details came from Badger.

| Request | Input | Prefix reused | First token, s | Decode t/s | Draft accepted | Editor elapsed, s |
|---|---:|---:|---:|---:|---:|---:|
| Swift sum | 9,753 | 0 | 62.34 | 4.00 | 0/0 | 69 |
| Filtered loop ×3 | 9,874 | 9,781 | 14.33 | 5.75 | 22/25 | 19 |
| Same loop ×4 | 9,963 | 9,908 | 13.22 | 7.66 | 24/25 | 17 |

The earlier fresh Swift sum took 72 seconds at 2.92 t/s with 63.03 seconds to the first token. The headers differed slightly and this single pair cannot establish a reliable editor speedup. On a new conversation, first measure the cost of the long system prompt. Even a 20 t/s decoder would only save about five seconds on the 25 post-first tokens of the 69-second answer.

### Final VS Code check with history enabled

After the API series, a fresh Ask chat on the same server received the user text from the short sum case below. VS Code included seven tools. The follow-up asked for the multiplier to change again in the same conversation.

| Request | Input | Prefix reused | First token, s | Decode t/s | Draft accepted | Editor elapsed, s |
|---|---:|---:|---:|---:|---:|---:|
| Python sum ×3 | 9,784 | 2 | 60.56 | 5.74 | 15/18 | 67 |
| Same sum ×4 | 9,867 | 9,812 | 14.89 | 7.84 | 19/22 | 18 |

Both answers preserved the positive-number filter and showed the requested multiplier. The first response used a Markdown code block despite the plain-text request. The second preserved that format as requested. The raw API case used only 58 tokens including the recipient suffix and passed the strict text comparison. The editor’s 55-token follow-up suffix also exceeded the temporary bank threshold.

## Results before prompt overlap

The [request measurements](measurements.csv) include the earlier control, a development run before using previous routing history, and the installed build. The first seven requests used identical prompts, limits and ordering. The two repeated pairs alternate between a Swift palindrome and a Python filter. Each series started on a fresh server process. Other applications, OS caches and pressure varied. The results describe this machine and these workloads.

| Visible output | Earlier t/s | Installed t/s |
|---|---:|---:|
| Swift sum from a cold server | 4.19 | 3.65 |
| Immediate repeat | 7.75 | 12.58 |
| Swift reversal | 4.70 | 7.29 |
| Four alternating requests pooled | 4.34 | 5.76 |
| All seven pooled | 4.60 | 5.87 |

Total client time fell from 80.64 to 66.11 seconds. The sum of all visible tokens divided by total client time rose from 2.64 to 3.22 t/s. All seven answers matched the previous run after trimming outer whitespace. The Swift functions passed signed arithmetic, Unicode reversal and palindrome checks. The Python filter passed empty and signed integer cases. The cold decode regression and the 10.6-second startup to first output remain material.

The following edit series ran on the same process immediately after the seven prompts. Each row includes six different multipliers. Warm means the final five. No complete answer was replayed. The client verifies the entire returned source for each edit. A Swift compiler check overlapped part of the first filtered-loop run.

| Edit case | Output tokens | All six t/s | Warm t/s | Warm full request t/s | Warm runs ≥20 t/s | Peak t/s |
|---|---:|---:|---:|---:|---:|---:|
| filtered | 32 | 10.75 | 13.62 | 7.61 | 0/5 | 14.63 |
| loop | 25 | 12.43 | 15.27 | 7.48 | 0/5 | 16.18 |
| compact | 21 | 15.01 | 17.10 | 7.11 | 0/5 | 18.92 |
| aggregate | 27 | 15.72 | 17.61 | 7.72 | 0/5 | 19.13 |

In the CSV, times are seconds. Stream t/s uses visible tokens after the first chunk divided by elapsed time from first to last visible content. Pooled figures divide sums. The full request rate uses every visible token and includes time to first output and final stop. The installed server also logged demanded misses and hits for the post-first decode interval, with whole-request prediction and draft counters. Unused speculative reads add I/O. An empty field means the metric was unavailable or inapplicable.

### Additional short edit trial

After the first 24 edits, the fastest answer was 19.13 t/s. We selected another case to combine a short function with a single change at the end. Each request asks for a filtered sum with a different final multiplier. This is a deliberately favorable workload. Reproduce it on the same server by running the following command twice.

```sh
"$PY/cpython-3.11/bin/python3.11" -B examples/benchmark_muse_edits.py --case sum
```

| Pass | All six t/s | Last five t/s | Last five full request t/s | Per-request t/s in order |
|---|---:|---:|---:|---|
| 1 | 15.23 | 19.08 | 6.87 | 7.59, 16.82, 19.99, 18.43, 20.01, 20.68 |
| 2 | 21.80 | 22.05 | 7.30 | 20.63, 22.10, 22.51, 21.50, 21.85, 22.32 |

All 12 short sum outputs matched the expected function. Eight exceeded 20 t/s. The second pass repeated the same six requests with a warm expert cache. It averaged 21.80 t/s during generation and 7.21 including first-token latency and final stop. The two passes together averaged 17.94 t/s during generation. Each answer contained 21 visible tokens. This test does not establish the same rate on a long response.

## What still limits throughput

The four alternating answers required 8,396 logical misses for 134 post-first tokens, averaging 62.7 rows or 0.99 GB per token. At that miss rate, 20 t/s would demand about 19.7 GB/s in row payload alone. The isolated positional-read experiment delivered roughly 11–14 GB/s without competing GPU work. These estimates count logical payload. Physical disk traffic can differ. At 12 GB/s even perfect overlap permits about 38 rows per token within 50 ms, before unused reads.

For a new model, measure the miss distribution and the zero-read compute time first. Count bytes per committed token and measure rejected proposals. For this checkpoint, reduce misses on new material and improve coverage of the draft beyond matching source fragments. An exact warm repeat is a separate test. For VS Code, target prefill latency independently, preserving system instructions and tool definitions.
