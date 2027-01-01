# DeepSeek V4 and GLM 5.3 Flash

For new todo app benchmarks, use the [standard three-file prompt](benchmark-prompt.txt) verbatim. Shorter prompts below document earlier trials and their reproduction.

The three profiles in this table use the MLX-VLM language models bundled with oMLX on this Mac. They support Ask chat and streaming. They omit vision, speculative multi-token prediction (MTP) and tool calling. The checkpoints stay intact.

| Local alias | Jundot download | Indexed GB | Text GB | Base GB | Routed experts |
|---|---|---:|---:|---:|---|
| deepseek-v4 | DeepSeek-V4-Flash-0731-oQ2e-mtp | 105.23 | 94.30 | 7.73 | 43 banks of 256 |
| glm-5-3 | GLM-5.3-Flash-oQ2e-mtp | 110.30 | 104.86 | 9.74 | 42 banks of 288 |
| glm-5-3-25 | GLM-5.3-Flash-oQ2.5e-mtp | 127.21 | 121.78 | 9.74 | 42 banks of 288 |

## DeepSeek V4.1 Flash 1214

The V4.1 adapter uses the installed oMLX application's V4.1 loader, tokenizer protocol and expert cache. It supports the converted MXFP4 layout with indexed FP8 Engram tables. Use **Ask** for answers in chat and **Agent** for workspace changes. The V4.1 adapter supports native DSML tool calls. Vision inputs remain disabled. For optional speculative decoding, see [DSpark verified drafting](#dspark-verified-drafting). The checkpoint name describes the stored weights.

```sh
cd ~/dev/badger-inference
model=mlx-community-DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp
./badger plan "$model" --ram-gb 100 --optimize auto
./badger verify "$model"
./badger serve "$model" --ram-gb 100 --optimize auto --vscode
```

Run the server only once. Use `./badger status "$model"` from another terminal. For first-time setup elsewhere, register the exact checkpoint directory with `./badger auto-add DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp`. Stop other large models first. The basic profile fixes expert capacity at startup. The [optional elastic profile](#overlapping-ssd-reads-with-metal) can resize it between phases. Restart after a RAM target change.

### Checkpoint specifications and memory

The measured checkpoint is `mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp`. Its **551.881 billion** language weights are part of a **763.205 billion** weight package. The whole package takes **511.908 GB** (476.751 GiB of tensor storage). Only a subset participates in one text token. The breakdown comes from this conversion's [model card](https://huggingface.co/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp#storage-breakdown), `quantization_report.json`, `config.json` and shard index. DeepSeek reports roughly 8B active parameters per token during prefill and 16B during decode for this model family. [DeepSeek technical report](https://arxiv.org/pdf/2609.19969). Sizes are decimal GB unless marked GiB.

| Component | Billion weights | GB | Where it goes in Badger |
|---|---:|---:|---|
| Language backbone | 551.881 | 300.132 | Base text network and a bounded cache for the 288.778 GB of routed experts |
| Engram | 196.614 | 202.758 | SSD-backed FP8 n-gram tables. Gather the requested rows |
| Vision encoder | 0.485 | 0.971 | Included in the checkpoint. This adapter serves text only |
| DSpark MTP | 14.225 | 8.047 | Optional resident draft head. Reserve it before sizing the cache |
| **Total** | **763.205** | **511.908** | Original shards stay on disk |

The planner groups vision with the base weights. Its 12.324 GB base plus 288.778 GB of routed experts explains the **301.10 GB** figure before Engram and DSpark. Components are independently rounded. Avoid counting either the cache or the experts twice.

| Property | Value for this conversion |
|---|---|
| Architecture | Causal encoder-decoder, compressed sparse attention (CSA2), 40 text layers, hidden width 5,120, expert intermediate width 2,304 |
| Routing | 384 routed experts per layer, six selected per token plus one shared expert. Across 40 layers that is 240 routed selections out of 15,360 possible layer/expert pairs |
| Attention | 64 query heads, one KV head, head dimension 512, sliding window 128 with compressed history |
| Vocabulary and Engram | 129,280 token IDs. Engram layer IDs 1 and 14, up to four-token n-grams |
| Quantization | oQ4e mixed precision. MXFP4 routed weights, MXFP8 including Engram, plus BF16 and FP32 tensors. Groups of 32 for MX formats. The conversion repacked the source precision. Average 4.365 bits/weight excluding Engram, 5.366 overall |
| Context | Checkpoint declares 1,048,576 positions. This Mac's VS Code profile budgets **45,056 input + 4,096 output**. The full declared range has not been validated here |
| Speculation | Three DSpark prediction layers, five draft positions maximum. Badger can verify prompt matches separately |
| Local endpoint | Port 18108 on this installation. Check `./badger profiles` on another Mac |

At the measured **110 GB target** on a 128 GiB M5 Max, the overlap profile starts with 4,000 slots (75.20 GB) and can grow to 4,480 (84.23 GB) for decode. That expanded cache can hold 29.2% of the routed rows, leaving about 204.55 GB of expert weights outside the cache when full. The base, DSpark, attention state, scratch buffers and runtime also need memory. The target is a budget, and a full slot counter measures assigned weights. Neither is a measurement of current physical RAM. File-backed pages and Metal allocations further complicate comparisons with process RSS.

Use `./badger status "$model"` while the server is running to see the target, capacity, filled slots, reads and hits. A different download with the same family name can have different packing and auxiliary weights. Repeat the [sizing procedure](optimization-playbook.md#size-the-working-set) before copying this profile.

### Verify Agent mode

1. Start the server with `--vscode` to refresh the model's tool capability. Start a fresh Agent chat in an empty test workspace. Keep manual permissions enabled and choose **mlx-community-DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp (Badger)**.
2. Send `create me a todo app html js`. Verify the Badger log shows input tokens and a nonzero tool count. A cold start can spend several minutes processing editor instructions and tool schemas. Check `./badger status "$model"` for progress.
3. Look for a validated tool call in the server log and a matching tool result in VS Code. Confirm that the requested file exists on disk and contains the application. An HTTP 200 or text such as `<bash> ls -la </bash>` cannot confirm that a file was created.

For small standalone sites in an empty folder the adapter suggests a single self-contained `index.html` unless the request specifies a different layout. If the client omits its output limit, the V4.1 server uses the profile output limit. Long code or tool requests can still exceed that limit. Only complete, validated calls are returned to the editor. Start a fresh chat after changing providers to avoid replaying a failed turn.

### Original VS Code Agent run

On 24 December 2026, the prompt above ran with the 100 GB target, 95 of 384 expert slots per layer, 512-token batches and manual editor permissions. VS Code sent 27 tools. The initial 21,958 tokens include the editor context and function schemas.

| Turn | Input tokens | Prefix reused | Generated tokens | Time including prompt |
|---|---:|---:|---:|---:|
| Read workspace with `view` | 21,958 | 0 | 66 | 390.9 s |
| Write `index.html` with `create` | 22,037 | 21,504 | 2,055 | 226.3 s |
| Report the editor result | 24,144 | 22,016 | 100 | 53.5 s |

VS Code reported 11 min 11 s end to end. Both calls returned success. The 6,867 bytes on disk matched the `create` arguments exactly. The inline script passed a syntax check, and a local browser test confirmed adding, completing, filtering, saving across reloads and deleting a task. This is one run of the exact checkpoint above. It verifies `view` and `create` only. The initial prompt processing took most of the time.

### Faster V4.1 prompt processing

Use `--optimize auto` with the installed oMLX V4.1 loader. The profile's normal 512-token batch selects the following maximum sizes based on usable memory at startup. The loader can use less than the saved target when other applications are busy.

| Usable memory | Maximum batch |
|---|---:|
| Below 64 GB | 512 tokens |
| 64 to under 100 GB | 4,096 tokens |
| 100 to under 105 GB | 8,192 tokens |
| At least 105 GB | 22,528 tokens |

A smaller explicit profile batch stays small. With automatic optimization, `BADGER_DEEPSEEK_BATCH=4096` sets a specific cap for a run. `BADGER_DEEPSEEK_CED=0` disables the bounded decoder path. `BADGER_DEEPSEEK_REUSE=0` disables prefix reuse. For the previous implementation, start the same server with `--optimize off`. Stop the current instance before starting a different one.

```sh
cd ~/dev/badger-inference
model=mlx-community-DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp
./badger set-ram "$model" 110
./badger serve "$model" --optimize auto --vscode
```

The log reports the actual batch cap, whether bounded decoding is enabled, the number of expert slots, prompt tokens per second, expert reads and MLX peak allocation. Prompt tokens per second measure input processing. Measure generated tokens separately. The scheduler preserves the input, tool definitions, weight precision and output limit. Fused decode can change floating-point rounding and generated text.

#### Local timing checks

Each configuration used the same two prompts in order with the saved 110 GB target. Each measurement below started with zero reused prompt tokens and returned `42 Paris`. The first prompt contains generated JavaScript. The second uses a fixed snapshot of Badger source. The original run had 104 slots per layer and the optimized runs had 107, as available memory varied. These are single measurements, including normal SSD and system cache variation.

| Mode | 4,079 tokens to first response | 8,171 tokens to first response | Expert reads on 8,171-token request |
|---|---:|---:|---:|
| Original 512 | 47.70 s | 160.22 s | 90,925 |
| Auto capped at 4,096 | 17.96 s | 27.36 s | 14,237 |
| Auto capped at 8,192 | 16.14 s | 19.17 s | 9,700 |

The two optimized modes both process the shorter prompt in one batch. Its timing difference illustrates run-to-run variation. A repeat with a warm expert cache and no reused prompt prefix returned the same answer in 16.69 s and 19.85 s to first token, respectively.

#### Repeat the prompt checks

From the repository, use a Python environment with `tokenizers` and the running local server. Keep the same source directory for both runs. To compare across code revisions, pass `--source-dir` with the same snapshot of the Python modules from `badger_inference/`. Compare the prompt hashes, slot counts and zero-prefix log entries. The second prompt will change if the supplied source files change.

```sh
python3 examples/benchmark_deepseek_prefill.py "$model"
```

#### VS Code Agent comparison with an empty expert cache

On the same Mac, a second Agent run used the same request, the same 27 tools and a new empty workspace. Both servers started with empty expert slots. The OS file cache was not cleared.

| Measurement | Original | Optimized |
|---|---:|---:|
| RAM target | 100 GB | 110 GB |
| Expert slots per layer | 95 | 107 |
| Initial prompt | 21,958 tokens | 21,957 tokens |
| Initial batches | 43 | 3 |
| Time until file creation | 10 min 17 s | 4 min 15 s |
| End-to-end time in VS Code | 11 min 11 s | 4 min 31 s |
| Total generated tokens, including tool syntax | 2,221 | 2,185 |
| Expert reads over all requests | 313,213 | 72,146 |

The optimized run went directly to `create`. The original run used `view` first. The 59.6% time reduction is a task-level comparison with differences in routing and memory. The two short-answer benchmarks above help distinguish prompt processing from total generation time.

Initial input processing took 48.94 s (448.6 input tokens/s) and peaked at 97.41 GB of MLX allocations. Producing the 2,095-token file call took about 206 s after input processing, approximately 10.2 generated tokens/s. The follow-up reused 24,051 of 24,105 tokens. With prompt processing faster, the main cost was generating the file. The generated 6,955-byte HTML file matched the tool arguments byte for byte and passed a JavaScript syntax check. Browser tests covered adding, completing, filtering, saving across reloads and deleting a task.

#### Measuring Metal decode with the same inputs

The December 24 run used the mlx-community checkpoint above and a 110 GB target with 107 slots per layer. We replayed the first 256 tokens of the previous 6,955-byte test file as fixed inputs, one token at a time. We reset the prompt and expert mappings between variants, excluded the first 64 tokens from timing and compared greedy predictions over all 256. OS file caching, kernel compilation and temperature were uncontrolled. Each row is one pass.

| Decoder | Tokens/s after warm-up | Wall ms/token | Time in expert bank, ms/token | Changed predictions vs reference |
|---|---:|---:|---:|---:|
| Original offloaded decoder | 10.04 | 99.57 | 37.59 | 0 |
| Original decoder with a parallel C reader | 10.31 | 97.00 | 36.99 | 0 |
| Fused attention with standard experts | 11.25 | 88.87 | 36.78 | 3 |
| Fused attention and slot-aware Metal experts | 11.93 | 83.84 | 37.41 | 2 |
| Fused path with C reader and uncached reads | 12.48 | 80.16 | 33.93 | 2 |

The default automatic path uses the fourth row. At 21.01 expert misses/token and about 18.8 MB per expert it requested roughly 395 MB of expert data per generated token. This is logical traffic and includes reads satisfied by the OS. The fifth row's advantage was concentrated in the last 32 tokens. It remains experimental. No assembly or custom I/O library is required for this path.

Using 103 slots on a fixed 21,960-token source prompt, two batches took 41.76 s, 19,187 expert reads and 94.45 GB peak MLX memory. One batch took 31.41 s, 10,030 reads and 103.30 GB peak MLX memory. Both returned the expected short answer. These numbers measure prefill alone.

To repeat the fixed-input comparison, stop other model servers first. Run from the checkout with an unchanged UTF-8 file containing at least 256 tokens. The benchmark exits after one pass. Compare the reported slot count, input fingerprint and decoder name. The prediction fingerprint detects output changes but cannot quantify them.

```sh
model=mlx-community-DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp
runtime=/Applications/oMLX.app/Contents/Resources/Python
file=badger_inference/server.py
for variant in reference metal; do
    if [ "$variant" = reference ]; then option=--reference; else option=; fi
    HF_HUB_OFFLINE=1 PYTHONPATH="$runtime/framework-mlx-base/lib/python3.11/site-packages" \
        "$runtime/cpython-3.11/bin/python3.11" examples/benchmark_deepseek_decode.py \
        "$model" "$file" $option
done
```

The example uses the checked-out server source. Substitute the original test HTML to reproduce that specific token stream. A fixed-input benchmark measures decoder throughput. For actual task speed, open an empty folder in VS Code Agent, submit the same prompt, record the elapsed time and check that the file and its behavior match the requested task.

#### Compact Agent mode

```sh
model=mlx-community-DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp
./badger serve "$model" --ram-gb 110 --optimize auto --compact-agent --vscode
```

Compact mode is on by default for DeepSeek V4.1. It asks for brief narration and fewer redundant tool calls without setting length, styling or file-count targets. Explicit requirements take precedence. It preserves the user's message, editor instructions, tool definitions, output limit and tool validation. Use `--no-compact-agent` for the ordinary generation style.

For multiple new files, compact mode asks DeepSeek to create one complete file per response and wait for the editor result before continuing. With automatic tool selection, when the first invocation is a recognized `create` or `create_file` call, Badger closes the outer DSML block as soon as the model finishes that invocation. This works with `BADGER_DEEPSEEK_WEB=0`. Each file gets a fresh response budget. The editor still receives only validated calls and controls whether to run them.

If a tool request reaches the output limit before the block closes, Badger reports the limit and withholds the whole unfinished block. Check the editor's previous results before retrying. For a file too large for one response, ask for a smaller initial file followed by focused edits.

With compact mode enabled the server also caches a complete prefix of up to 12,288 system tokens in RAM. The prefix matters because workspace paths and changing context can invalidate the later tokens. The log must show `restored system prefix` before counting a new chat as a system-cache hit. To control this independently, set `BADGER_DEEPSEEK_SYSTEM_CACHE=0` or `1`. This requires automatic prefill and prefix reuse. Disabling the extra snapshot can be faster for one cold request. Use `BADGER_DEEPSEEK_METAL=0` to keep the standard decoder with the automatic scheduler.

For repeated requests in one workspace, try `BADGER_DEEPSEEK_SYSTEM_TOKENS=20000`. Set this to a size below the exact common token count in your logs. It always stops before that user's text and never exceeds the configured cap (4,096–22,528). A single changed token invalidates the entire snapshot. Prefer the default 12,288 when switching projects. Add `BADGER_PROFILE=1` to report first-token latency and generated tokens/s separately for each call.

#### VS Code Agent measurements with fused Metal

We submitted `create me a todo app html js` in an empty workspace with manual tool permissions, all 27 functions available and the same 4,096 output limit per request. Timings below use the editor's user message, successful tool completion and final assistant turn events. We compared the files with the validated tool arguments and checked JavaScript syntax.

| Configuration | Exact system tokens reused | File call tokens | File ready | Turn complete |
|---|---:|---:|---:|---:|
| First compact hint, cold | 0 | 629 | 115.2 s | 125.1 s |
| First hint, different workspace, cache miss | 0 | 639 | 120.7 s | 131.3 s |
| Revised hint, cold, 12K checkpoint | 0 | 345 | 86.2 s | 96.1 s |
| Revised hint, different workspace | 12,288 | 510 | 80.8 s | 91.3 s |
| Longer system snapshot, same workspace, miss | 0 | 408 | 86.9 s | 95.9 s |
| Same workspace, 20,000-token checkpoint | 20,000 | 333 | 47.32 s | 57.48 s |
| Same workspace, fresh-chat repeat | 20,000 | 380 | 51.89 s | 61.91 s |

The first two compact runs called `view` first. Moving the compact hint after the schemas and before the conversation helped the next two runs go directly to `create`. The cold and cross-workspace builds passed browser checks for adding literal text, marking complete, persisting across reload and deleting. Their native controls and limited styling omit optional filters present in the 4 min 31 s version. Output length varied even on identical user requests. These editor timings reflect the complete policy and generated code. The fixed-input test isolates decoder speed.

The first four runs used 107 slots per layer. The fifth used 104 and a shorter confirmation hint. The last two used that hint with 103 slots per layer. The full system snapshot taken from an unrelated arithmetic chat was 20,915 tokens long. The next request matched only 20,341, even in the same workspace. Rejecting the stale state cost time but prevented incorrect reuse.

For the same-workspace profile we kept the 110 GB RAM target and restarted with 103 slots per layer, 77.46 GB of expert cache and 88.49 GB allocated by MLX at startup. We asked an unrelated arithmetic question in Agent mode, waited for the number 42 and started a fresh chat. The warm-up took 58 s as displayed in VS Code (56.37 s between session events) and is separate from the app timing. It created no files. In the app request Badger reused 20,000 tokens, processed another 2,074, and generated the file call at 10.55 tokens/s after the first token. The final confirmation took another 10.0 s including the tool result. The 842-byte app passed the browser checks with default HTML controls, a compact script and no separate CSS.

We moved the verified file out of the test folder and repeated the same prompt in a new Agent chat. The server restored the same 20,000 system tokens, processed 2,070 new inputs and generated 380 tokens for the tool call. Its first token arrived after 16.23 s and subsequent decode ran at 10.69 tokens/s. The 1,063-byte file passed the same browser checks. Neither run reused the generated code. Both files landed within a minute. One full turn met the target. The two turns averaged 59.70 s, with too few observations to establish a consistent bound.

Use the following command to reproduce the settings from this run. Stop the existing instance first if restarting. A new server has an empty prompt cache.

```sh
model=mlx-community-DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp
BADGER_DEEPSEEK_SYSTEM_TOKENS=20000 BADGER_PROFILE=1 \
    ./badger serve "$model" --ram-gb 110 --optimize auto --compact-agent --vscode
```

Measure both file creation and the last assistant message. A warm result shows the cost of a subsequent request with a previously processed editor prefix. Add the cost of the initial request when estimating total time from a cold server.

### Verified prompt lookup for edits

Use this when an answer will reuse code included in the request. With `--lookup 15`, Badger can check up to 15 proposed tokens alongside one known token per Metal forward. Every accepted token must be DeepSeek's own greedy choice. The draft comes from the current request after its last user marker. No extra weights or autocomplete server are loaded. The feature uses the installed V4.1 verification and rollback functions with the offloaded Metal adapter. These lookup-only measurements leave DSpark MTP disabled.

```sh
cd ~/dev/badger-inference
model=mlx-community-DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp
BADGER_PROFILE=1 BADGER_DEEPSEEK_SYSTEM_TOKENS=20000 \
  ./badger serve "$model" --ram-gb 110 --optimize auto --compact-agent --lookup 15 --vscode
```

The saved RAM target is a ceiling for admission. Check actual capacity with `./badger status "$model"`. If the installed runtime lacks compatible block kernels or rollback, omit `--lookup` to use conventional decoding. The server option defaults to zero and accepts 0 through 15 in V4.1 automatic mode. An API client can lower the depth per request with `badger_lookup`, including zero for a control run. Do not use `--pattern` with this adapter.

Automatic Metal mode keeps frequently requested experts resident after sorted prompt processing. `BADGER_DEEPSEEK_HOT=0` restores the original grouping. See [expert loading and VS Code](#expert-loading-and-vs-code) for the revised layer allocation, repeat-request measurements and rollback flags.

#### Repeat the edit comparison

Run in another terminal with the server above already running. Set `file` to a local HTML file with a single `<title>Todo</title>` and `<h1>Todo</h1>`. The benchmark sends its contents only to the configured loopback endpoint. It checks the title and heading change, the surrounding code, the finish reason, and exact equality between answers. It leaves the file untouched.

```sh
cd ~/dev/badger-inference
model=mlx-community-DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp
runtime=/Applications/oMLX.app/Contents/Resources/Python
file=/path/to/index.html
PYTHONPATH="$runtime/framework-mlx-base/lib/python3.11/site-packages" \
  "$runtime/cpython-3.11/bin/python3.11" examples/benchmark_deepseek_edits.py \
  "$model" "$file" --reverse
```

The `--reverse` option runs verified first. Omit it to measure ordinary decoding first. Rotate the order when repeating. Warm experts and the OS file cache can change time to first token even with zero prefix tokens reused. The client counts visible, retokenized output and measures the interval from first to last content. The server reports draft acceptance and time spent in prefill separately.

On an M5 Max with 128 GiB and a 110 GB target, the live server admitted 107 of 384 experts per layer (80.47 GB of expert slots). The 588-token request changed the two occurrences of Todo to Daily Tasks in an existing HTML file. Both answers contained 548 tokens and matched exactly. Both reprocessed the entire prompt.

| Streaming test | First visible output | Decode after first | Entire request |
|---|---:|---:|---:|
| Verified first, 497 of 500 draft tokens accepted | 16.39 s | 22.04 tokens/s | 41.30 s |
| Lookup disabled, same server | 9.47 s | 10.99 tokens/s | 59.38 s |

The same edit in an isolated harness with 105 slots per layer gave 11.88 tokens/s before these changes and 23.66 with sorted prompt grouping and lookup. The initial fixed-input check matched 256 greedy predictions. These figures apply to a nearly unchanged file. For an open-ended todo request without source or tools, the first 192 tokens measured about 9–10 tokens/s across configurations. That workload still pays for routing, missing expert reads and dependent GPU work on each token.

#### VS Code Agent with the new verifier

We used the same running server, its 20,000-token system snapshot and all 27 tools. The first two tests submitted `create me a todo app html js` in fresh chats with an empty workspace. We moved the first result out of the test directory before the repeat. The third test supplied the HTML used for the streaming comparison and asked Agent to create `daily.html` with only the two text substitutions.

| Agent task | System tokens reused | File call decode | File ready | Turn complete |
|---|---:|---:|---:|---:|
| New app, first chat | 0 | 10.78 tokens/s | 94.90 s | 101.61 s |
| New app, same workspace | 20,000 | 9.50 tokens/s | 46.96 s | 53.61 s |
| Supplied HTML, two substitutions | 20,000 | 16.31 tokens/s | 58.38 s | 65.38 s |

The app runs generated different code. The first took 61.56 s to reach the first token because the editor sent 22,075 tokens. It produced a 981-byte app with completion checkboxes. The repeat reached the first token in 16.63 s and produced a shorter 702-byte app that omitted completion. Each file call rejected all 15 draft tokens. Treat the 53.61 s turn as a latency measurement for a simpler result. It does not establish a consistent sub-minute result at equivalent functionality.

The edit used 22,745 prompt tokens. DeepSeek accepted 521 of 540 proposed tokens while generating a 633-token tool call. The saved file exactly matched all 1,992 expected bytes, including whitespace, and the existing index file stayed unchanged. All three files matched their validated calls and passed JavaScript syntax checks. In a browser the first and edited apps both added text literally, toggled completion, retained it on reload and persisted deletion.

### Expert loading and VS Code

For the mlx-community V4.1 Flash 1214 checkpoint, the following command enables the measured coding allocation. Only run it with the previous server stopped. Keep the registered provider and select the Badger entry for this publisher in a fresh VS Code Agent chat.

```sh
cd ~/dev/badger-inference
model=mlx-community-DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp
BADGER_DEEPSEEK_BALANCE=1 BADGER_DEEPSEEK_RETAIN=1 \
BADGER_PROFILE=1 BADGER_DEEPSEEK_SYSTEM_TOKENS=20000 \
  ./badger serve "$model" --ram-gb 110 --optimize auto --compact-agent --lookup 15 --vscode
```

At 110 GB on the test M5 Max, 4,280 slots consumed 80.47 GB both before and after. The new distribution spans 63–170 slots per layer. The weights came from the benefit of extra slots on two coding traces. The allocator rescales them to the actual admitted average within 96–128 slots without DSpark or 90–128 with DSpark, and shrinks banks before growing others. Allocation stays equal unless `BADGER_DEEPSEEK_BALANCE=1` is set.

Within that range automatic prompt processing now makes room for frequent hits. Set `BADGER_DEEPSEEK_RETAIN=0` to return to full-width miss groups. To restore the previous equal-slot comparison, set both balance and retention to 0. Leave `BADGER_DEEPSEEK_HOT` enabled for either comparison. The unchanged runtime checks all router choices and synchronizes before reusing a slot.

#### What the timing means

The offline benchmark times the synchronous expert bank. This includes the explicit GPU fence, bookkeeping and reading missing rows. It excludes the earlier wait for routing IDs. A fresh baseline measured 37.14 ms/token in the bank, including just 0.36 ms in explicit synchronization. The route outside the bank added 31.14 ms/token including pending GPU work, ID transfer and slot-index construction. Removing the fence alone could recover very little and risks overwriting weights that kernels still use.

With `BADGER_PROFILE=1` the server also measures cumulative bank and routing time at the first and last generated tokens. The new counters use actual slot events at the boundaries. Earlier server logs used the most recent heartbeat for read counts. Logical expert traffic can include bytes served by the filesystem cache. These timings cannot separate physical SSD time from all other work.

| Fixed 256-token replay | Equal slots | Coding allocation | Misses/token before → after | Bank ms/token before → after |
|---|---:|---:|---:|---:|
| Calibration HTML | 12.49 t/s | 12.60 t/s | 21.01 → 18.70 | 37.14 → 35.46 |
| Previous VS Code app | 12.81 t/s | 13.25 t/s | 19.58 → 18.38 | 34.42 → 33.02 |
| Python server source | 11.53 t/s | 11.70 t/s | 24.04 → 23.66 | 42.25 → 40.75 |

Each comparison used the installed reader. All 768 greedy predictions matched. Timing excludes 64 warm-up tokens per replay. The HTML and Python controls used the same source on each side, with the tuned run first. The benchmark used the source before adding this profiling code. Single passes are sensitive to the OS cache and other activity.

The experimental native reader reached 13.45 t/s on calibration HTML, 13.60 on the VS Code file and 11.58 on Python. Splitting off the down-projection read reduced reported bank time on calibration HTML to 24.69 ms, but raised full-step time from 74.33 to 79.78 ms. Neither experimental path runs in this configuration.

#### Repeated prompt control

Replay a 1,536-token prompt, then 96 fixed continuation tokens. For each repeat create fresh KV state and retain the loaded expert rows. Alternate the old and adaptive grouping policies while keeping the same coding allocation. Two warm trials per policy gave the following results. Total includes prefill.

| Grouping | Expert loads during first 32 steps | Decode t/s | Total seconds |
|---|---:|---:|---:|
| Full-width misses | 2,352 / 2,352 | 8.65 / 8.69 | 22.48 / 22.09 |
| Adaptive | 1,066 / 934 | 11.82 / 11.60 | 20.45 / 19.55 |

Mean elapsed time fell by 10.2%. All 97 predictions per pass matched, including the first prompt prediction. A fixed 28-row window reduced misses further but took 22.99 seconds with prefill. The selected policy preserves the original cold grouping.

To run a similar check on an unchanged source file, use the benchmark with the server stopped. Choose a file with at least 1,632 tokens. Compare the second iteration and the prediction hashes across settings. The first pass populates the expert cache.

```sh
runtime=/Applications/oMLX.app/Contents/Resources/Python
for retain in 0 1; do
  BADGER_DEEPSEEK_BALANCE=1 BADGER_DEEPSEEK_RETAIN=$retain HF_HUB_OFFLINE=1 \
  PYTHONPATH="$runtime/framework-mlx-base/lib/python3.11/site-packages" \
  "$runtime/cpython-3.11/bin/python3.11" examples/benchmark_deepseek_decode.py \
    "$model" badger_inference/server.py --prefill 1536 --tokens 96 --warmup 0 --repeats 2
done
```


#### VS Code Agent measurements with adaptive loading

On December 24, 2026, the actual VS Code Agent submitted `create me an html js todo app` in fresh chats with 27 tools and manual permissions. The generated file was archived outside the empty workspace between runs. Timings use the user message, successful create event and final turn end. Decode speed and time to first token are for the file call. All runs used a 110 GB target, compact guidance and lookup depth 15.

| Configuration | Reused prompt tokens | First token | Generated for file call | File call decode | File ready | Turn complete |
|---|---:|---:|---:|---:|---:|---:|
| Previous equal banks, prior session | 0 | 72.16 s | 410 | 10.29 t/s | 112.70 s | 120.14 s |
| Coding allocation, fresh server | 0 | 64.72 s | 545 | 10.35 t/s | 118.35 s | 128.59 s |
| Coding allocation, warm prefix | 20,000 | 20.78 s | 380 | 10.09 t/s | 58.60 s | 68.83 s |

The previous server had processed other requests before its run. Its prompt was 22,076 tokens. The fresh server processed 22,077, and the second chat processed 2,075 new tokens. The reference workspace name also differed. The new first run wrote more code and finished about 8.5 seconds later. The warm run benefited from shorter output and prefix reuse already available in the previous version. These are observations from individual generations. The controlled replays above give the cleaner comparison of the cache policies.

The two new file calls measured 21.12 and 22.60 expert misses/token. The bank took 40.59 and 42.55 ms/token. The remaining route time was 37.59 and 38.29 ms/token. Both rejected all 15 proposed file-call tokens. Both follow-up messages reused the previous context except for 55 new tokens and took about 10 seconds, including nearly six seconds to process the tool result. The expected user-visible gain from reducing this final round is bounded by its measured duration.

Both files matched the validated create arguments byte for byte and passed JavaScript syntax checks. Browser tests verified literal text, adding, completing, persisting completion across reload and persisting deletion. The warm file was ready inside a minute. Neither complete turn finished inside a minute.

The warm file call took 99.10 ms per token after the first. Even eliminating its entire 42.55 ms bank component would leave 56.55 ms/token if other costs held steady. Reaching 20 t/s requires 50 ms/token. Profile the dependent GPU work leading up to router ID materialization, alongside transfer latency, and measure accepted tokens per verification step on new code.

### DSpark verified drafting

For new code, try the V4.1 Flash 1214 checkpoint's own prediction head. This is opt-in. Use the published alias below with the local profile. Stop the previous server first.

```sh
cd ~/dev/badger-inference
model=mlx-community-DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp
BADGER_DEEPSEEK_BALANCE=1 BADGER_DEEPSEEK_RETAIN=1 \
BADGER_DEEPSEEK_SYSTEM_TOKENS=20000 BADGER_PROFILE=1 \
./badger serve "$model" --ram-gb 110 --optimize auto --compact-agent \
    --lookup 15 --mtp-depth 5 --vscode
```

Start a new VS Code Agent chat with this Badger model. Check startup for `V4.1 DSpark depth 5` and all 40 fused Metal layers. A completed request reports how many DSpark tokens the target accepted. The checkpoint, VS Code model ID and oMLX installation stay unchanged.

- Use `--mtp-depth 1` through `5` with `--optimize auto`. Any positive depth keeps all three draft stages in memory. Omit the flag or use zero and restart to recover the memory. This adapter uses MLX and Metal without `--swift`.
- Lower `badger_mtp_depth` or `badger_lookup` independently in a chat completions request. Set both to zero for greedy comparison on the same server. This keeps the loaded weights and expert capacity fixed. For a full memory comparison restart without the head.
- Badger tries matches from the current prompt first. Otherwise the head proposes up to five tokens. Verification stops extending the proposal when its cumulative confidence drops below 0.55. The full target verifies every retained candidate. A rejection keeps the matching prefix, restores the target cache and continues from the target's next prediction. Tool calls still pass through the same DSML parser.
- At the 110 GB target, a measured startup reserved 8.05 GB for DSpark and allocated 72.19 GB for 3,840 expert slots, ranging from 57 to 153 per layer. Without DSpark the previous run had 80.47 GB of expert slots. Total startup MLX allocation with the head was 91.27 GB. Available memory at launch affects admission. With the head, the tested balancing policy accepts an average of 90–128 slots per layer.

#### Measured DSpark verification

For DeepSeek V4.1, `--verify-rows measured` chooses zero to five DSpark candidates using the estimated number of accepted tokens per second. Each request learns how long different widths take and how often candidates at each position and confidence level match. A rejected prefix gives no evidence about its later tokens. Prompt lookup has its own verification rules and does not train these estimates. All six routed experts stay active and DeepSeek still verifies every candidate.

The following launch keeps the editor's tool list intact and uses in-memory prefix reuse. It requires the V4.1 Q4 profile above. Omit `--verify-rows measured` to use the previous confidence threshold policy.

```sh
BADGER_DEEPSEEK_WEB=0 BADGER_DEEPSEEK_VERIFY_GUIDE=0 BADGER_DEEPSEEK_DISK=0 \
BADGER_DEEPSEEK_EARLY_TOKENS=0 BADGER_DEEPSEEK_SYSTEM_TOKENS=20000 \
./examples/serve_deepseek_vscode.zsh --ram-gb 110 --verify-rows measured --vscode
```

Use [the streaming benchmark](../examples/benchmark_stream.py) with `--compare-rows` to alternate the two policies on that server. It turns off lookup, requires identical text and finish reasons for each pair and reports visible decode separately from time to first token. For manual API comparisons set `badger_verify_rows` to `auto` to turn off measured scheduling for a request. Compare with `--compare-dspark 5` to measure against greedy decoding instead.

The editor profile measures actual model memory before deciding whether the budget supports balanced expert banks. It can fit up to eight more slots per layer within the same reserve. Follow-up prompts of up to 128 tokens can keep expanded banks before all layers finish warming up, provided the memory and outstanding-read checks pass.

**M5 Max measurements, January 1, 2027.** [Sixteen local API runs](deepseek-verify-rows.csv) compared these policies on the same 102 GB server with both cache fixes and DSpark depth five. Python and Swift ran to 128 tokens each, then TypeScript and Rust to 192 each. Each prompt ran twice per policy with order reversed on the second pair. Python and Swift had already run on the server for a greedy comparison. Each pair produced identical text and finish reasons. These are capped generation tests, with no editor tools or application grading.

| Policy | Draft tokens accepted | Expert cache misses | Pooled decode | Total time for 8 requests |
|---|---:|---:|---:|---:|
| Adaptive threshold | 1,000 / 1,130 | 21,534 | 21.60 t/s | 64.98 s |
| Measured | 988 / 1,065 | 19,693 | 22.58 t/s | 64.02 s |

Measured verification checked fewer proposals and took six more blocks overall. Pooled throughput rose 4.5% across 1,272 tokens after the first per policy, with a 1.5% reduction in total elapsed time. Rust alone slowed from 20.68 to 20.21 t/s. Cache state and request order affected the results. The second request was faster in every pair. These timings do not establish a speedup for an entire VS Code task.

**VS Code Agent check.** The 110 GB command above ran a text-only Python function request twice in separate chats, with 27 available tools, 22,429 input tokens and 100 generated tokens each time. The first response took 64.0 seconds, including 57.05 seconds to first token, at 14.20 t/s during decode. The second took 36.5 seconds, including 29.47 seconds to first token, at 14.07 t/s. Both used measured scheduling. The second restored 20,000 tokens in 8.32 seconds. Expert cache management and reads took about 50 ms per generated token in both runs. No tools ran.

#### Paired generation tests on the M5 Max

Each pair used the same loaded draft weights and expert capacity. KV and expert mappings were reset between generations. The figures exclude prefill and count actual generated tokens. Each row is a single pair, with no tools. All 544 token IDs matched their respective greedy reference.

| Task | Tokens | Greedy | DSpark | Accepted / proposed |
|---|---:|---:|---:|---:|
| `create me an html js todo app` | 256 | 10.04 t/s | 12.70 t/s | 202 / 216 |
| Swift array deduplication | 144 | 9.13 t/s | 10.56 t/s | 101 / 134 |
| Shopping list from a 577-token HTML prompt | 144 | 9.12 t/s | 11.27 t/s | 106 / 123 |

On the todo prompt, always proposing the full depth gave 12.51 t/s. A separate 160-token comparison with `BADGER_DEEPSEEK_SIMD_ROUTE=1` gave 11.92 t/s versus 11.95 with the original router and identical output. Leave that experiment off. Its isolated top-six kernel ran in microseconds. Waiting for route IDs also waits for preceding GPU work.

#### VS Code Agent with DSpark

On December 24, 2026, three fresh chats used the same empty workspace, manual permissions, 27 tools and the exact prompt `create me an html js todo app`. This is the same setup as the earlier coding allocation trials above, with DSpark enabled. Cold means the first request after server startup. The two warm chats each reused 20,000 exact prefix tokens. Only the preceding test file was moved out of the workspace between trials.

| Run | Input tokens | First token | Generated for file call | DSpark accepted / proposed | File call decode | File ready | Turn complete |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cold | 22,077 | 63.93 s | 362 | 289 / 324 | 14.06 t/s | 90.49 s | 100.66 s |
| Warm | 22,077 | 34.45 s | 355 | 280 / 321 | 14.26 t/s | 59.56 s | 69.22 s |
| Warm repeat | 22,076 | 21.51 s | 408 | 326 / 353 | 14.87 t/s | 49.11 s | 59.24 s |

Elapsed times start at the user message and end at the successful create event or the last assistant turn end. The server measures decode after the first token. Each file matched the create arguments, passed JavaScript syntax checks and worked in the browser. Tests covered adding literal text, completing and deleting tasks, and reloading after completion and deletion.

The previous warm run took 68.83 s at 10.09 t/s. The first new warm run took about the same total time despite faster decoding. Its measured suffix prefill was 20.53 s, leaving 13.92 s before the first token outside that interval. The repeat had a 19.79 s prefill and only 1.72 s outside it. Time restoration of the cached state separately before attributing this difference to any one cause. Generated lengths vary across chats. Only one complete turn finished under a minute.

Across the three file calls, bank time was 39.23–40.45 ms per emitted token and the rest of routing took 20.98–24.08 ms. The fastest call took 67.26 ms per token, so 20 t/s requires saving about 17 ms per token. Measure SSD traffic per committed token and waiting for prior GPU work together. Recheck file integrity and full turn time after each change.

#### Repeat a live comparison

With the DSpark server running, use Python with `tokenizers` installed. From the repository and with the same `model` variable, run

```sh
python3 examples/benchmark_stream.py "$model" --compare-dspark 5 \
    --tokens 256 --repeats 2 --prompt "create me an html js todo app"
```

This client alternates which mode goes first, disables lookup for both modes and checks the visible text and finish reason within each pair. It reports visible streaming speed using the local tokenizer. The client does not send editor tools. Using the server for unrelated prompts can evict its VS Code prefix. For an editor measurement, use fresh Agent chats, an empty test folder, the exact model alias and the same tool set. Compare the server profile with the actual successful create and turn completion times.

### Overlapping SSD reads with Metal

See the [VS Code comparison with stock MTP, cache trials and rollback audit](deepseek-editor.md) for the latest measurements on this Mac.

This opt-in profile targets the offloaded mlx-community V4.1 Flash 1214 conversion with the resident DSpark head. Use the command below to prioritize generation throughput. For the fastest measured short Agent chats, change `BADGER_DEEPSEEK_ELASTIC=1` to `BADGER_DEEPSEEK_ELASTIC=0`. Run one instance at a time. Stop the previous server first. Build the local reader once if `native/.build-muse/rows.dylib` is missing.

```sh
cd ~/dev/badger-inference
./native/muse/build
model=mlx-community-DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp
BADGER_DEEPSEEK_ELASTIC=1 BADGER_DEEPSEEK_STAGE=1 BADGER_DEEPSEEK_FIT=1 \
BADGER_DEEPSEEK_OVERLAP=1 BADGER_DEEPSEEK_KEEP_DECODE=1 BADGER_DEEPSEEK_BALANCE=1 \
BADGER_DEEPSEEK_RETAIN=1 BADGER_DEEPSEEK_SYSTEM_TOKENS=20000 \
BADGER_PROFILE=1 ./badger serve "$model" --ram-gb 110 --optimize auto \
    --compact-agent --lookup 15 --mtp-depth 5 --vscode
```

Check startup for `V4.1 overlapping resident Metal projections and SSD reads`. Use the same Badger model in a new Agent chat. These flags are local to the command. To return to the previous DSpark configuration, restart without the following five flags.

| Setting | Effect |
|---|---|
| `BADGER_DEEPSEEK_OVERLAP=1` | Queue cached and shared expert projections on Metal during native reads for a verification block. Requires the local reader. |
| `BADGER_DEEPSEEK_FIT=1` | With balancing and DSpark, add up to eight slots per layer on average when the measured allocation leaves room. Reserve 15 GB when prefill width exceeds 16,384 tokens, otherwise 12 GB. |
| `BADGER_DEEPSEEK_KEEP_DECODE=1` | With retention enabled, preserve the expert frequency estimates of populated banks after 32 multi-token verification blocks. Use smaller prefill groups to limit eviction. |
| `BADGER_DEEPSEEK_STAGE=1` | Use temporary buffers for sorted misses during warm prefill of 32–4,096 tokens. Requires retention, the native reader and enough free space under the configured target. |
| `BADGER_DEEPSEEK_ELASTIC=1` | With DSpark and balanced banks, grow by up to 12 rows per layer on average after prefill. Reserve 6 GB at growth time. Retain the extra rows for eligible warm inputs of 32–2,304 tokens. Restore the original size before other prefills. Batch the copies of the single-request prompt state on the GPU. |

#### Hardware results for new code

On the 128 GiB M5 Max the original 110 GB DSpark startup admitted 3,840 slots, using 72.19 GB. The standalone trial with 8,192-token prefill width admitted 4,160 slots, with 61–165 per layer, using 78.21 GB and 97.28 GB in total active MLX memory. The additional rows were funded out of measured slack in the loader estimate. The 8.05 GB draft head stayed resident throughout. The budget is a target. Monitor real peaks, especially when changing the context or tools.

The standalone tests used the original weights and five-token DSpark with no tools or prompt lookup. For a controlled check of overlap alone, empty expert mappings and the same 3,840 slots produced 13.43 → 13.75 t/s on 256 todo tokens and 15.18 → 16.78 t/s on 320 shopping-list tokens. Misses per token stayed identical within each pair. These are single runs including first use of the kernels.

The final standalone sequence reset attention state on each request and retained only expert residency and frequency between the requests. Timing starts after prefill, counts tokens after the first and covers the whole decode through the last emitted token. All 1,472 output IDs matched the earlier DSpark reference sequences. These were fixed-length excerpts.

| Standalone sequence with overlap, retention and extra slots | Tokens | Expert misses per token | Decode |
|---|---:|---:|---:|
| Todo, empty banks | 576 | 22.49 | 18.85 t/s |
| Shopping list, warm after todo | 320 | 17.39 | 21.51 t/s |
| Todo, warm after shopping list | 576 | 16.84 | 22.53 t/s |

The previous empty-bank 576-token todo baseline with DSpark was 16.35 t/s. The improvement to 18.85 t/s includes the additional slots. The two warm results benefit from reusing weights. Never use a short faster segment from the end of a generation to report its full speed.

To run a related client-side sequence against an idle server, use Python with `tokenizers` and the model variable above. This measures visible streamed text with the server defaults, including any configured lookup. A new server starts with empty expert slots. Running unrelated requests can evict the editor's prompt cache.

```sh
python3 examples/benchmark_stream.py "$model" --tokens 576 --prompt "create me an html js todo app"
python3 examples/benchmark_stream.py "$model" --tokens 320 \
    --prompt "Create an interactive shopping list, just HTML CSS and Javascript. Use one file, no descriptions."
python3 examples/benchmark_stream.py "$model" --tokens 576 --prompt "create me an html js todo app"
```

#### VS Code Agent results with overlap

On December 24, 2026, each chat started in the same empty test workspace with 27 tools and manual permissions. The prompt was `create me an html js todo app`. The client requested a new file each time. Agent context varies slightly between chats. Cold starts include processing the entire prompt after loading the model. Warm trials each reused 20,000 exact prompt tokens. The [measurement CSV](deepseek-overlap.csv) includes the previous DSpark reference and the intermediate configurations.

The first trial with 104 slots per layer on average hit a 110.77 GB MLX peak on the full editor prompt. That exceeded the 110 GB target. The revised growth budget leaves 15 GB for prefill widths above 16,384, admitting 100 slots per layer on average here. The 4,000 slots now consume 75.20 GB, with 59–159 per layer, 94.28 GB total active MLX at startup and a measured cold prompt peak of 107.76 GB.

Keeping the hot slots but processing cold rows in small groups produced 20.48 t/s during the file call. That warm chat still needed 67.83 s because its 2,073-token suffix took 36.86 s. The staging version keeps the original slot assignments and streams cold rows through one temporary bank split into two halves. On a replay of 2,076 input tokens with 7,735 expert reads in each run, prefill fell from 27.29 to 17.11 s. A 54-token replay fell from 5.78 to 4.74 s. The final prediction scores matched exactly in both comparisons, and the temporary path preserved all 4,000 mapped slots.

The table reports the first model response that created the file. Decode counts emitted tokens after the first, divided by the elapsed time to the last token. File ready and chat complete are measured from the user message to the successful file tool result and final Agent event, respectively. They include prompt processing and tool overhead.

| Profile | Run | File tokens | Decode (t/s) | First token (s) | File ready (s) | Chat complete (s) |
|---|---|---:|---:|---:|---:|---:|
| DSpark baseline | Cold | 362 | 14.06 | 63.93 | 90.49 | 100.66 |
| DSpark baseline | Warm 1 | 355 | 14.26 | 34.45 | 59.56 | 69.22 |
| DSpark baseline | Warm 2 | 408 | 14.87 | 21.51 | 49.11 | 59.24 |
| Overlap | Cold | 380 | 17.52 | 62.52 | 85.31 | 96.33 |
| Overlap | Warm 1 | 364 | 20.48 | 38.38 | 56.35 | 67.83 |
| Overlap + staging | Cold | 343 | 16.13 | 65.60 | 87.53 | 96.35 |
| Overlap + staging | Warm 1 | 355 | 18.50 | 20.84 | 40.23 | 48.95 |
| Overlap + staging | Warm 2 | 352 | 19.14 | 19.97 | 38.57 | 45.22 |
| Overlap + staging | Warm 3 | 343 | 19.21 | 19.72 | 37.76 | 45.37 |
| Decode expansion | Cold | 367 | 17.51 | 63.33 | 85.22 | 99.06 |
| Decode expansion | Warm 1 | 355 | 19.51 | 35.37 | 55.95 | 68.27 |
| Decode expansion | Warm 2 | 355 | 20.61 | 35.99 | 54.97 | 68.69 |
| Retained expansion | Cold | 393 | 17.78 | 60.73 | 83.44 | 92.25 |
| Retained expansion | Warm 1 | 358 | 21.04 | 34.84 | 53.57 | 61.80 |
| Retained expansion | Warm 2 | 365 | 20.00 | 39.19 | 58.03 | 66.78 |
| Retained expansion | Warm 3 | 342 | 20.00 | 36.11 | 54.00 | 60.62 |

The DSpark baseline and staged Warm 1 runs produced byte-identical HTML with 355 output tokens. File creation fell from 59.56 s to 40.23 s and completion from 69.22 s to 48.95 s. Other runs produced different files. Compare both file length and timing when evaluating changes.

Decode expansion reuses memory freed after processing the prompt. A trial that expanded before the 2,076-token prefill changed prediction scores. Another trial kept the old allocation alive when no new slots had been filled. Both were rejected. In the corrected standalone replay the 4,480-slot bank used 103.40 GB of active MLX memory in total, including the model. Resizing back to 4,000 slots restored 94.28 GB. The first and second prefill matched all 129,280 reference scores. The second pass spent 14.18 s in model prefill and 18.53 s including the two resizes. These checks cover one prompt and one checkpoint. Different group shapes and quantized kernels can affect numerical results.


After the corrected replay, a separate 576-token todo generation matched all original output IDs at 17.36 t/s. The first two editor runs with per-request expansion produced identical 355-token HTML. Their 19.51 and 20.61 t/s rates came with prompt restore times of 13.13 and 13.58 s, and five to six seconds of resize work on the small tool result. The complete chats took over a minute even though the average decode rate passed 20.

The retained expansion version groups the single-request state copies into one device evaluation and keeps extra experts across eligible small prompts. Both 2,076-token replays matched the original prediction scores and all 280 copied cache arrays matched their sources on each pass. The warm pass took 15.85 s including staging, peaked at 106.90 GB and returned to 94.28 GB active on explicit shrink. Only the subsequent editor runs measure the full 20,000-token prefix restore. These two changes were tested together in the editor, so their individual contributions are uncertain.

#### Choosing the profile

- For sustained generation, the command above used 4,480 slots (66–178 per layer, 84.23 GB total expert capacity) after the first prompt. The three warm VS Code file responses generated 1,062 tokens after their first tokens in 52.2232 seconds, **20.34 t/s** pooled, versus 761 in 52.1921 seconds, **14.58 t/s**, for two baseline chats. The three rates were 21.0366, 19.9981 and 19.9987 t/s before rounding. This is a 39% increase for that part of this workload. Median expert misses fell from 27.80 to 16.71 per token and median time in the expert bank fell from 39.84 to 27.53 ms per token.
- For short VS Code tasks, use the same command with `BADGER_DEEPSEEK_ELASTIC=0` to retain 4,000 slots and enable staging. It averaged 18.94 t/s pooled across three warm file responses. The median chat completed in **45.37 s** compared with **61.80 s** with expansion and **64.23 s** for the DSpark reference. The expanded cache restored the prefix in 15.60–20.69 s versus 1.36–1.65 s with the smaller cache. The device copy alone did not resolve the live restore delay. Investigate the first GPU submission after idle and memory pressure separately before attributing this time to data transfer.
- These are local measurements with one model loaded. The file tool call and final text response are separate generations. The expanded configuration's warm final responses ran at 10.95–15.16 t/s. The CSV records the file response, the maximum reported MLX peak across prompt phases, and the client event times. The UI timer may include additional overhead. Allocated MLX bytes, process resident bytes and physical RAM use differ.
- The final cold and three warm runs all created a new `index.html` matching the tool arguments. Each passed JavaScript syntax checking and browser tests for adding a task containing literal markup, checking it, confirming persistence after reload, deleting it and confirming deletion after another reload.

### Why a 23 t/s file call took nearly three minutes

A December 24 VS Code turn displayed about 2 min 56 s. The client recorded 174.717 s from the user message to the last assistant turn end. The file tool succeeded at **+167.316 s**. This was a different workspace and prompt from the [controlled series](deepseek-overlap.csv), so keep it separate. The server was still loaded, but the first 13,732 matching IDs fell short of the saved 20,000-token boundary. **Zero tokens were restored.** A warm expert cache and a usable prompt snapshot are independent.

| Attempt in order | Input / reused | Time before output | Output and rate | Worker elapsed |
|---|---:|---:|---|---:|
| First file request, disconnected | 22,072 / 0 | No token arrived | 0, rate undefined | 88.7 s |
| Repeat of file request | 22,072 / 0 | 57.117 s | 496 tokens, 495 after first in 21.2121 s = 23.34 t/s | 78.3 s |
| Tool result and final reply | 22,619 / 22,568 | 3.592 s | 48 tokens, 47 after first in 3.6032 s = 13.04 t/s | 7.2 s |

The first attempt had 27 tools. It shrank to 4,000 slots and logged a 40.97 s prefill batch before ending with a disconnect. The client reported a 502 about 22.6 s into the turn while the server was still occupied. The trace does not establish why the connection failed. On the retry, processing 20,000 tokens took 39.57 s and the remaining 2,072 took 17.54 s including expansion. The three worker intervals total roughly 174.2 s. Adding the 502 interval again would double count it. Even instantaneous decode on the successful file call would have saved only about 21 s.

**How to reproduce the diagnosis**

1. Record a same-workspace chat, a changed workspace or tool set, and a repeat after idle. Keep the model, prompt and limits constant. Collect client event times and the corresponding server attempts in order. Include empty generations and repeated inputs. Avoid logging private prompt bodies.
2. Compare `exact common tokens` with `Prefix reuse`. Record each resize, prompt batch, snapshot restore, first output, accepted drafts, finish reason and tool result. A streamed HTTP 200 header alone says nothing about whether the body completed.
3. If restore dominates, alternate 4,000 and 4,480 slot profiles on the same full prefix and the same idle intervals. Time allocation, first GPU submission, snapshot materialization and suffix prefill separately. Check memory pressure and swap at each boundary. Rerun without extra synchronization to measure actual elapsed time. A small replay cannot explain the live 20,000-token restore.
4. For disconnects, align client retries with server acceptance, heartbeat delivery, cancellation detection and when the worker becomes free. Record overlap. Investigate a smaller safe snapshot boundary only if exact-prefix misses recur. Measure the cost of the extra split on first use.

The [VS Code speed displays](vscode.md#token-speed-in-agent-chat) can report different numbers for the same successful call. The [benchmark template](benchmark-template.md) records both durations and keeps failures in the task timeline. See the [evidence review](optimization-validation.md) for the external comparison and the later mixed workload.

### Memory and model checks

See the [size breakdown](#checkpoint-specifications-and-memory) for the original tensor groups. Loading reserves 12 GB of the available target for temporary memory, context and runtime overhead before applying the oMLX admission estimate. The actual process footprint can vary. All 40 layers retain their own cache and route six of 384 experts per token. Status distinguishes filled slots from allocated capacity.

The first test with a 40 GB admission budget answered Paris and 42. A Badger run with a 100 GB total target allocated 92 slots per layer when 97.84 GB was available. It returned Tokyo and a correct short Python function over streaming HTTP. The verifier compares packed projections and scales in the first and last expert banks against direct file reads. These checks cover short text prompts and the local loader. They do not establish long-context speed or correctness.

## Start an earlier V4 or GLM profile

From the repository, check which server is running. Stop any other large server in its terminal with Control-C before starting another. The alias is the same for all commands.

```sh
./badger list --configured
./badger plan deepseek-v4
./badger serve deepseek-v4 --vscode
```

Wait for Badger ready. Select **deepseek-v4 (Badger)** in VS Code Ask with tools disabled. To switch, stop that server and replace the alias with `glm-5-3` or `glm-5-3-25`. The local profiles use auto with a 100 GB target, 8,192 input, 2,048 output and a 512-token prefill batch. All three select hybrid at that target when enough memory is available. The runtime can reduce the expert cache under pressure. Short prompts can be slow with a cold cache.

## Add another download

Use an exact checkpoint folder or its unique directory name. On a fresh setup, for example, preview and then register the larger GLM variant with these commands.

```sh
./badger auto-add GLM-5.3-Flash-oQ2.5e-mtp --dry-run
./badger auto-add GLM-5.3-Flash-oQ2.5e-mtp
./badger verify Jundot-GLM-5.3-Flash-oQ2.5e-mtp
./badger plan Jundot-GLM-5.3-Flash-oQ2.5e-mtp
./badger run Jundot-GLM-5.3-Flash-oQ2.5e-mtp "What is the capital of France?" --tokens 32
```

Omit `--alias` to keep the [publisher and checkpoint name](configuration.md#model-naming-and-provenance). Use `--ram-gb` to override the 100 GB default. The command matches a tested family, validates headers, checks for duplicates, finds an available local port and saves a profile. It never overwrites an existing alias. Use `list --configured` if the profile already exists. Header validation cannot establish model quality or guarantee runtime compatibility.

The loader selects the installed tower from a fixed registry. It derives expert dimensions, offsets, bit widths and cache costs per layer. DeepSeek uses its own prompt encoder, limited SwiGLU activation and MXFP8 base projections. GLM combines compatible projections in memory, closes the prompt's opening thinking block and supports mixed 2-bit and 3-bit banks. Both reset their attention caches between requests. Unrecognized routing, activations, packing or chat protocols still require reviewed implementation and testing. Badger does not execute Python from model folders.

## Local checks

With the bundled MLX-VLM 0.8.1 build, all three ran in hybrid mode at a 30 GB target and answered Paris. The full and paged operator outputs matched exactly on the sampled inputs, including repeat reads and one bank per distinct expert quantization. Both GLM downloads answered 42 on a multiplication test. DeepSeek returned 7 for one wording and 6 * 7 = 42 for another. Check important answers independently. These short checks do not establish long-context quality or full resident performance. GLM 4.5 Air is a separate model whose local download lacks tokenizer.json.
