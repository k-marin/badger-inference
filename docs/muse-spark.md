# Muse Spark Open on a 128 GiB M5 Max

Badger serves a local text model to a single client at a time. It discovers local checkpoints, validates their layouts, plans memory, formats chat and tool calls and streams results over authenticated loopback HTTP. The same endpoint works with VS Code. A compatible small model can stay resident. Large MoE models can keep the base network in memory and fetch the routed experts on demand. Flash Next and Qwen3-Coder-Next have separate Swift workers. Muse uses Python MLX and Metal.

## VS Code speed profile

The [model manager](vscode.md#automatic-model-switching) uses the saved 110 GB Muse target on this Mac. Select **staccs-Muse-Spark-Open-816B-A42B-lecore-mlx (Badger)** and send a message. When reproducing this configuration, merge the following entry into `~/.config/badger-inference/manager.json` and restart the manager. Build the optional reader with `./native/muse/build` first.

```json
{
  "staccs-Muse-Spark-Open-816B-A42B-lecore-mlx": {
    "args": ["--optimize", "auto", "--compact-agent", "--muse-draft", "6"],
    "env": {
      "BADGER_PROFILE": "1",
      "BADGER_MUSE_ASYNC": "1",
      "BADGER_DIRECT_ROWS": "1",
      "BADGER_MUSE_PREFETCH_ROWS": "2",
      "BADGER_MUSE_TREE": "1",
      "BADGER_MUSE_FRAMES": "1"
    }
  }
}
```

The draft proposes up to six tokens from the prompt or generated history. When two continuations disagree, the verifier can give an alternate path part of that same budget. Both paths share an anchor, with separate position indices and causal masks. Spark commits only the winning prefix. The router retains eight experts per token on every path. Batched verification and different prompts can change wording.

Compact Agent mode keeps tool schemas and shortens the instructions around them. Tool calls can now use drafting, including file contents. Frame proposals use parameter names from the editor schema. Spark must accept each proposal and the complete arguments must pass validation before dispatch. Set `BADGER_MUSE_TOOL_DRAFT=0` for text-only drafting or `--muse-draft 0` to disable it. Use `--no-compact-agent` to recover the original prompt style.

The native reader ranks predicted experts across verification rows and stages them in private buffers. It reduces the speculative width when fewer than 75% of additional reads are useful over 64 predictions. Short reads fall back to normal demand loading. At most four rows can be requested per layer. The active profile uses two.

### Optional experiments

- `BADGER_MUSE_M5=1` uses Apple M5 cooperative tensors for the three grouped Q2 projections. Each expert tile is shared by the rows selecting that expert. FP16 conversion and accumulation order can affect output.
- `BADGER_MUSE_GLIMMER=/local/checkpoint` loads a compatible local Muse Glimmer BF16 text tower, quantizes it to Q4 in memory and proposes up to four tokens when lookup has no candidates. Only a bounded recent context is used. Incompatible special IDs disable neural proposals for that context. This uses the GPU and consumes memory otherwise available to Spark's experts.
- `BADGER_MUSE_EARLY=1` allows two layers of pending reads with the native asynchronous reader. `BADGER_MUSE_ADAPT_DRAFT=0` disables width adjustment.

## January 1, 2027 comparison on the M5 Max

Single passes through the local manager using non-streamed requests with temperature zero. Both engines received the same user text and one forced `create(path, file_text)` schema for the file tasks. The client inspected the returned arguments in memory and never dispatched a write. Different tokenizers and tool templates mean that wall time matters alongside decode rate. These measurements exclude VS Code UI, permissions and large workspace headers.

| Request | Original Spark | Selected Spark | DeepSeek V4.1 Flash |
|---|---:|---:|---:|
| First exact-copy call after short coding prompt | 35.79 s | 30.77 s | 27.15 s |
| Immediate exact-copy repeat | 15.35 s | 8.29 s | 3.58 s |
| Cold launch plus new clamp function | — | 40.62 s | 39.19 s |
| New function after model startup, including prompt | — | 36.55 s | 28.48 s |
| New function decode | — | 4.52 t/s | 14.54 t/s |

The copy task reproduced the same two-function Python source including its final newline. Original Spark used the 110 GB profile without drafting. The selected profile accepted 71 of 77 proposals on each copy. Decode rose from 5.43 to 7.40 t/s on the first call and 6.33 to 11.80 on the repeat. On a separate 60-token capped median-function prompt, original Spark measured 4.52 t/s, selected Spark 4.30 and DeepSeek 12.01. That probe measured throughput only. Both completed clamp functions each passed 1,377 integer cases, including reversed bounds. The new Spark function needed 4,724 demand misses after the first token, about 1.14 GB of logical expert payload per subsequent token. Cache state and memory pressure varied.

Before compact instruction shortening and frame proposals, the two-row reader with adaptive branches took 33.60 s and 9.66 s on the copy pair. Adding M5 grouped projection gave 33.75 s and 10.03 s. Earlier scheduling gave 34.68 s and 10.13 s. The Glimmer proposal experiment, after two text probes, gave 35.00 s and 11.29 s. Its packed weights used 15.68 GB. The higher acceptance did not compensate for the loss of expert cache on this run. All three options remain off in the selected profile. Small timing differences need repeat measurements.

## Earlier measurements

The [latest Muse results](../native/muse/PAGING.md) cover overlapping reads with long prompts, retaining frequently used experts and measuring a fresh chat separately from its follow-up. They include per-request data and commands to check all 62 layers.

See [native paging and verified edits](../native/muse/README.md) for the C reader, paired Metal projection, adaptive layer limits, predictive loading, history and experimental draft path. The original slot-cache trials below serve as the comparison. The main text tower still runs on Python MLX. Use the newer guide for the full build and timing procedure.

## Run or roll back

From the checkout, with the other inference engines unloaded, run the commands below. The verifier exits before the server loads.

```sh
./badger plan staccs-Muse-Spark-Open-816B-A42B-lecore-mlx --ram-gb 100
./badger verify staccs-Muse-Spark-Open-816B-A42B-lecore-mlx
BADGER_PROFILE=1 ./badger serve staccs-Muse-Spark-Open-816B-A42B-lecore-mlx --ram-gb 100 --vscode
```

Search for **staccs-Muse-Spark-Open-816B-A42B-lecore-mlx (Badger)** in a new VS Code chat. Select **Ask** for a text benchmark. The provider offers 45,056 input tokens and 4,096 output tokens. The editor may ask for fewer. Agent prompts can include much larger tool definitions. Check progress from another terminal with `./badger status staccs-Muse-Spark-Open-816B-A42B-lecore-mlx`. Use `./badger set-ram staccs-Muse-Spark-Open-816B-A42B-lecore-mlx 80` to change the saved target to 80 GB while serving. Restore 100 with the same command. The target includes base and runtime allocations. Actual usage depends on pressure and temporary staging.

To restore the previous NumPy pager, stop the server before starting the control.

```sh
BADGER_METAL_ROWS=0 BADGER_PROFILE=1 ./badger serve staccs-Muse-Spark-Open-816B-A42B-lecore-mlx --ram-gb 100
```

## File creation in VS Code

Start a fresh Agent chat with the project's folder open and the file creation tool enabled. The server logs the chosen recipient and then the name of each validated call. A line such as `Muse recipient create` means generation of the file arguments has started. The editor receives the call only after the complete payload passes validation. Check VS Code for the tool result. Only VS Code can apply the change.

### Explicit lists of new files

The Copilot agent can send a deferred-tools reminder after your task with both messages labeled `user`. Badger preserves the reminder, locates the actual task and still respects later corrections. When a request explicitly says **only create the files**, Badger narrows the offered tools to file creation. The editor's `create` operation does not require a shell.

For example, in a fresh Agent chat opened on an empty workspace, try the following.

> Create exactly two files: red.txt and blue.txt. Put the matching color in each. Only create the files. Do not run commands or tests.

For this narrow form, Badger uses the filenames, order and workspace supplied by the request and editor. Muse generates the contents of one file per response. The client still approves and performs each `create` operation. Badger advances only when the next request includes the corresponding tool call ID and a successful editor result for the expected path. After the last confirmation Badger reports the confirmed filenames. A denied, missing or unexpected result stops the sequence. If an existing file blocks creation, review the editor message before asking to edit it.

This behavior applies to explicit English create-only lists with a matching count, up to eight distinct simple filenames at the workspace root, automatic tool choice, the Copilot `create(path, file_text)` schema and a known workspace. It does not apply to paths containing directories, ambiguous instructions, disabled tools or other models. For general tasks Muse selects the next step and may ask questions. A heuristic catches some unsupported completion claims. Badger never inspects the files on disk.

### How to check the integration

A passing editor test requires a successful tool result for each file and no unexpected tools. A text-only answer, HTTP 200, or a model-selected recipient alone cannot establish that a file was created.

Run this local smoke test with the server idle. The client requests three tiny files, checks three distinct calls, simulates their results and expects a final stop. It never executes a tool or writes the requested files.

```sh
python3 examples/muse_files.py
```

### VS Code Agent result on 24 December 2026

The initial simulation passed with simplified tool schemas, but the live editor still returned a text reply with zero calls. The editor sent an additional user-role reminder after the actual request. Correcting the message selection and reducing the available tools lowered the test input from 20,297 to about 9,400 tokens. Muse still chose a text response, so explicit file lists now use the sequence described above.

In an empty benchmark folder, VS Code Agent used Muse Spark with a 100 GB target and automatic optimization. The original three-file todo prompt prohibited commands, inspection, testing and browser use. The editor recorded exactly three successful `create` operations and no other tool executions.

| Editor confirmation | Elapsed since submission |
| --- | ---: |
| `index.html` | 1 min 46 s |
| `styles.css` | 4 min 31 s |
| `app.js` | 6 min 30 s |

The editor reported 212 lines added and zero deletions. This checks file creation and stopping behavior. The application was neither opened nor tested. Timings include cold prompt processing and complete file generation.

## Original slot cache

The installed 260.26 GB checkpoint has a 10.62 GB base and 249.645 GB of expert tensors. All eight selections per layer, quantization, routing and the output head are unchanged. The model directory stays read-only. The 100 GB setting cannot hold the full model.

- The previous path rebuilt nine NumPy stacks and copied the selected tensors into MLX for each layer. A hit still incurred that work.
- [Reusable slots](../badger_inference/slots.py) keep the nine quantized tensors in writable, contiguous MLX buffers. Positional reads fill disjoint ranges directly. A single miss can use six workers for weights and quantization metadata. Large batches queue one job per expert. The main thread joins every read before GPU use. A failed read invalidates the bank.
- An evaluated output is the barrier before slot replacement. Preserve this invariant if adding asynchronous inference. The single-flight server and synchronous grouped prefill make this safe. Only the Muse adapter enables it by default on Metal. The MLX wired allocation limit is process-local. Uncached shard reads reduce competition with the filesystem cache.
- [Budgeting](../badger_inference/budget.py) charges reserved slots once, including unfilled slots. Status reports populated row bytes. The process RSS alone can miss Metal allocations. Prompt rows retain frequency priority. Decode uses recency. A prompt larger than the cache uses a temporary bank and retains the most frequent rows.
- The first padded implementation changed the opening Markdown fence. Comparing the same weights with compact and padded layouts found differences in layers 22, 23 and 24, up to 0.0625. Batched requests now preserve the reference expert count and ordering. Single-token decode uses the slot indices directly. The first bank matched the full operator on first use, hits, replacement, resizing and release. The three corrected responses matched the baseline text. This is limited evidence of parity.

## Controlled Swift prompts

Measurements from 24 December 2026 used one engine at a time on a 128 GiB M5 Max. Each build began with an empty process cache. No OS cache flush. The first question requested an addition function, the second repeated it, the third requested string reversal. The caps were 28, 28 and 24 tokens. Completed answers contained 26, 26 and 23 generated tokens. Decode rates count tokens after the first through the last generated token, excluding EOS. End-to-end time includes prompt processing and the stream terminator.

| Build | Initial t/s | Repeat t/s | Changed t/s | End-to-end seconds in order |
|---|---:|---:|---:|---|
| Original CPU-staged pager | 0.72 | 1.07 | 0.68 | 55.3, 26.0, 54.8 |
| MLX row cache with GPU stacking | 2.58 | 5.34 | 3.35 | 23.5, 5.2, 10.8 |
| Direct slots, corrected compact prefill | 3.09 | 8.22 | 4.81 | 19.1, 3.4, 8.4 |
| Direct slots, split single misses | 3.38 | 8.82 | 5.08 | 19.0, 3.1, 8.5 |
| Installed, recent decode plus prompt | 4.19 | 7.75 | 4.70 | 17.9, 3.6, 8.6 |

The first two builds and the compact trial used a local timing wrapper around synchronized model calls. The split schedule used server profile timestamps, which also include processing between tokens. The differences between the last two rows are small compared with run-to-run changes in memory pressure. Two further repeats of reversal on the compact build measured 8.42 and 8.63 visible t/s. No answer was replayed.

For a harder control, alternating the Swift palindrome and Python even-integer tasks twice after the split-schedule runs produced 4.32, 3.91, 4.76 and 4.12 visible t/s. The pooled rate was **4.36 t/s**. Both repeats returned the same text as their first pass. These are short sample functions. Longer tasks and tool chains need separate runs.

On the installed version, the same alternating rotation measured 4.87, 4.04, 4.13, 4.11 visible t/s, pooled **4.34 t/s**. All seven final direct requests ended with a stop marker. Repeated text matched exactly. The first three requests pooled 5.19 visible t/s across 72 post-first tokens. The immediate repeat is the most favorable case. The broader rotation and the editor results below are the better guides for mixed work.

## Reproduce on any configured text alias

Run the target server first. Use a Python environment with the checkpoint's `tokenizers` package. This example uses the bundled interpreter on the test Mac. Replace the alias to compare other models. Run your direct client and editor trials sequentially.

```sh
bench() {
  PYTHONPATH="$PWD" \
    "$PWD/.badger/venv/bin/python" examples/benchmark_stream.py "$@"
}
bench staccs-Muse-Spark-Open-816B-A42B-lecore-mlx --repeats 2 --tokens 28 \
  --prompt "Write a Swift function that returns the sum of two Int arguments. Return only the code."
bench staccs-Muse-Spark-Open-816B-A42B-lecore-mlx --tokens 24 \
  --prompt "Write a Swift function that reverses a string. Return only the code."
bench staccs-Muse-Spark-Open-816B-A42B-lecore-mlx --tokens 48 --repeats 2 \
  --prompt "Write a Swift function that checks whether a string is a palindrome. Code only." \
  --prompt "Write a Python function that returns only the even integers in a list. Code only."
```

[The client](../examples/benchmark_stream.py) measures first visible content, elapsed time, text retokenized locally, completion reason, agreement with the first response to the same prompt and pooled tokens divided by pooled stream time. It omits answers unless `--show` is supplied. Single-chunk answers have no measurable stream rate. Server counters include internal tokens and exclude prompt reads, the first token and EOS. Client and worker rates can differ. In VS Code record the selected provider, mode, prompt tokens, tools, exact prefix reuse, answer correctness and the elapsed time displayed in chat.

## Real VS Code validation

The provider was **Badger / muse-spark** on port 18101. Each run used a new Ask chat in an empty VS Code window. The same Swift sum question was sent through the editor with seven tool definitions. All times below are seconds. The editor displayed zero token usage, so the input size, first token, decode rate and expert counts come from Badger. The UI supplied the final elapsed time and displayed the answer.

| Cache policy | Input | Reused | First token | Decode t/s | Expert misses in decode | Editor elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Prompt frequency, first | 9,754 | 0 | 67.72 | 3.48 | 2,298 | 75 |
| Prompt frequency, repeat | 9,749 | 3,583 | 56.87 | 2.70 | 2,206 | 66 |
| Recent decode plus prompt, first | 9,746 | 0 | 63.03 | 2.92 | 2,289 | 72 |
| Recent decode plus prompt, repeat | 9,754 | 3,583 | 53.81 | 4.15 | 975 | 60 |
| Same chat, new reversal task | 9,832 | 9,782 | 13.99 | 4.41 | 1,597 | 19 |
| Same chat, new product task | 9,909 | 9,857 | 15.40 | 3.67 | 1,649 | 22 |

All four sum answers produced the same function. The additional same-chat requests asked for string reversal and a product. The displayed functions passed Swift checks covering signed numbers, zero, an empty string and a string containing an emoji. New chats changed the editor header even with identical user text. The same-chat questions only added 50 and 52 fresh tokens. Keep a conversation open when testing related questions. A new chat and a warm conversation measure different costs.

The final policy ranks rows by normalized prompt frequency, adds the distribution of the last 512 routed IDs for long prompts and gives three times the weight to the normalized recent single-token distribution. That counter decays by 3% per single-token step. The frequencies exist only in the server process and affect eviction. Every selected expert still runs. The repeated sum took 56% fewer expert reads during decode than the earlier policy, but the first run was slower during decode. These are individual observations, with different header lengths and memory pressure. The policy did not establish 5 t/s in VS Code.

## Budget for 5, 10 and 20 t/s

Each decode token requests 496 rows. At 15 MiB per row an entirely cold step needs 7.80 decimal GB. Use the actual reads after the first token to estimate the demand on the paging path.

```text
GB per token = reads × 15 × 2^20 / tokens_after_first / 10^9
required GB per second = GB per token × target t/s
time per token for all work = 1,000 ms / target t/s
```

The first split-schedule sum took 1,909 reads for 25 decode tokens, or 1.20 GB per token. Sustaining 5, 10 or 20 t/s at that miss rate implies 6, 12 or 24 GB/s respectively, before allowing any time for the rest of the work. These are logical read volumes. Physical SSD traffic can differ. A 20 t/s budget leaves just 50 ms per token. The corrected compact experiment spent about 45 ms outside expert preparation even on its warm repeat. Preparation also includes synchronization, so that figure combines compute and other costs.

The [follow-up experiment](../native/muse/README.md) tested bounded predicted reads and verified short draft blocks. Count wrong prefetches and bytes per committed token. Require exact fallback on misses and validate causal attention, all KV offsets and the accepted prefix after every rejection. Profile the same editor task after any change. The short time-to-first-token observed with an exact prefix in the client did not transfer to the editor.
