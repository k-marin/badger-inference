# Muse Spark paging and prompt latency

This experiment uses the original 260.26 GB Muse Spark Open checkpoint, a 100 GB Badger target and a single client on the 128 GiB M5 Max. The expert router, original weight packing and draft depth are unchanged. In a matched trial against the [previous build](README.md), nine coding prompts took 101.21 seconds instead of 110.12. Decode reached 6.29 t/s across the nine prompts and 25.90 t/s on a warm series of six repetitive edits. Full requests averaged 3.96 and 8.26 t/s respectively.

## Measurements on 24 December 2026

### Processing the same 9,731 input tokens

| Order | Sequential | Overlapped | Time saved | Layers staged |
|---|---:|---:|---:|---:|
| Sequential first, development run | 52.676 s | 44.507 s | 15.5% | 61 |
| Overlapped first, installed verifier | 62.012 s | 60.639 s | 2.2% | 61 |

Each pass recorded 12,413 logical expert reads. The final logits and all attention cache tensors and offsets were equal across all 62 layers within each pair. The first run used an instrumented development build with the same prefill algorithm. The second used the installed verifier with the order reversed. They used the same synthetic code prefix. The speedup varied considerably. Measure both orders again when changing the machine, storage or memory target. This synthetic test does not predict the latency of an editor header.

### Matched direct tests

The two servers used the same weights, 100 GB target, native reader, six-token draft limit and request order. The installed build ran first and the previous one ran later. Each began with empty expert banks. No additional tracing hooks ran in this comparison. Actual memory available to the operating system and cache sizes varied during each trial.

| Workload | Earlier decode t/s | New decode t/s | Earlier full t/s | New full t/s | Earlier total | New total |
|---|---:|---:|---:|---:|---:|---:|
| All nine prompts | 5.76 | 6.29 | 3.64 | 3.96 | 110.12 s | 101.21 s |
| First seven | 5.64 | 6.24 | 3.15 | 3.43 | 67.72 s | 62.06 s |
| Four alternating Swift and Python requests | 5.74 | 6.39 | 3.46 | 3.81 | 39.91 s | 36.19 s |
| Final two length-limited answers | 5.89 | 6.36 | 4.43 | 4.80 | 42.39 s | 39.15 s |
| Six short edits, first pass | 16.14 | 16.10 | 4.50 | 4.75 | 28.02 s | 26.53 s |
| Same six edits, second pass | 23.55 | 25.90 | 7.91 | 8.26 | 15.93 s | 15.25 s |

Rows two through four show subsets of the nine prompts. The four alternating requests are included in the first seven. All nine answers matched the previous build after trimming outer whitespace. All 12 edits on each build passed the exact text and stop checks.

| Requests | Earlier misses | New misses | Change | Earlier unused predictions | New unused predictions |
|---|---:|---:|---:|---:|---:|
| Nine prompts | 21,899 | 21,063 | -3.8% | 764 | 782 |
| Alternating | 8,180 | 7,262 | -11.2% | 213 | 209 |
| Two length-limited answers | 10,809 | 10,821 | +0.1% | 381 | 396 |

The alternating requests needed 54.2 missing expert rows per token on the installed build. At 15 MiB per row, 20 t/s would require 17.0 decimal GB/s of logical row payload before unused predictions. A sustained 20 t/s on unrelated tasks remains open. The warm multiplier series benefits from prompt reuse, predictable routing and verified copies of the function.

Both pairs showed a reduction on alternating requests. The development trace went from 7,871 to 7,238 misses on that subset. For the two longer outputs, the installed build needed 12 more logical reads than the previous build. Unused predictions also increased slightly overall. The earlier server measured 6.15 t/s with tracing and 5.76 t/s in the matched trial. The installed server’s 6.29 t/s is a measured result on this workload. The small number of runs and variable memory pressure limit the conclusions about the size of a sustained improvement.

An exploratory change to the draft rejection rules changed the generated HTML. It was dropped. The installed version keeps the original draft acceptance rules.

### VS Code Ask

Both trials used the Welcome window and the same two requests after nine mixed prompts and 12 edits on each server. The endpoint received seven tool definitions. VS Code showed zero token counts in the response details, so input, reuse, first-token timing and decode rates below come from Badger. The elapsed time comes from the chat UI. The displayed functions contained the requested multipliers. The editor responses used Python code fences despite the request for plain text.

| Build and request | Input | Reused | First token | Worker decode | VS Code elapsed |
|---|---:|---:|---:|---:|---:|
| Previous, new chat | 9,780 | 2 | 59.912 s | 4.99 t/s | 65 s |
| Installed, new chat | 9,775 | 2 | 61.034 s | 5.95 t/s | 65 s |
| Previous, follow-up | 9,863 | 9,808 | 13.571 s | 7.94 t/s | 17 s |
| Installed, follow-up | 9,858 | 9,803 | 13.399 s | 8.64 t/s | 16 s |

The new chats tied at 65 seconds. The follow-up took one second less in the editor. The input lengths differed by five tokens between trials. Both follow-ups had 55 uncached input tokens. The installed build overlapped reads on 58 layers in the new chat. The follow-up spent 13.4 seconds reaching its first token, compared with 2.9 seconds for the next 25 tokens. The editor test is one pair per build. Use the same chat for related edits to retain the prefix.

### How to read the results

The client counts visible text with Muse’s tokenizer. Decode is total visible tokens after the first chunk divided by their combined streaming time. Full-request rate divides all visible tokens by combined request time. The nine prompts produced 401 visible tokens, 392 after the first chunks. Seven completed naturally. The HTML and Swift examples reached their output limits. They measure a prefix of each answer and do not establish that a completed app works. The separate edit client checks all six functions for exact text after trimming outer whitespace and requires a clean stop.

[Per-request data](paging.csv) includes the earlier server (`control`) and installed server (`prod`) with normal server timing enabled. For context it also includes a previous-build trace (`base`) and a development trace (`h2`). The development trace used a single decay factor during decode and waited for outstanding predictions before issuing other reads. Tracing added a timer around row preparation. Compare within each pair. The traces are diagnostic runs, not independent replications of the installed build. Times are in seconds. The `misses` column represents logical rows absent from the expert cache after the first token, including useful predicted reads. The `extra` column covers unused predictions across the entire request. Neither measures bytes physically transferred from SSD.

In the earlier trace, row preparation took about 31.6 seconds over the nine responses, compared with 63.7 seconds of client streaming. The preparation timer also covers copies, synchronization and cache maintenance and can include work after the last visible token. Eliminating that wait alone would still leave a substantial gap to 20 t/s. For the next experiment, measure how many new tokens the target accepts per verification pass on previously unseen code. Compare the cost of rejected drafts and additional expert reads with the cost of ordinary decoding.

## What changed

**Long prompts.** Each layer processes causal attention in tiles of 2,048 tokens. Once the first output tile is complete, the following layer can run its first attention tile and select the exact expert rows it will use. The native reader fills a private buffer while the GPU evaluates the remaining output tiles of the previous layer. The engine waits for reads to finish before using or releasing the buffer, including on failure. The next layer skips the attention work already completed, checks the row order, appends any additional experts and uses the usual compact expert layout. It never advances the KV cache twice for a tile.

Overlap is enabled by default for grouped Muse batches of at least 6,144 tokens with the native reader. Stage only when the first tile would overflow that layer’s persistent bank. Limit the extra bank to 4 GiB and check system headroom and the process target. Skipped stages use normal demand reads. The profile reports the number of staged layers. A 4,097-token six-layer experiment measured 2.50 seconds sequentially and 2.55 with overlap, which motivated the threshold.

**Mixed coding.** The cache counts each distinct expert once per batch. Its score decays by a factor of 0.80 on a new multi-token prompt, 0.96 per early decode step and 0.93 after 24 steps. When the previous routing pattern remains predictive, the cache favors experts likely to be needed soon. With drafting and routing history enabled, each layer can select among four recent traces with up to 48 steps per trace. It picks the closest initial expert group and looks forward at most 20 steps. The traces contain routed expert IDs and influence which rows stay in memory. A divergent selection falls back to frequency and recency.

**Decode reads.** Independent demand reads can start before a pending prediction finishes. An incorrect or failed prediction cannot supply the selected weight. A failed prediction for a required row triggers a checked demand read. Only the target router chooses the eight experts.

## Controls and verification

Build the reader with `./native/muse/build`. Use `BADGER_MUSE_OVERLAP=0` to disable the long prompt pipeline or `BADGER_MUSE_FREQUENCY=0` to disable frequency ranking and the four-trace history. To isolate demand reads, use `BADGER_LOOKAHEAD=0`. Restart after changing these environment variables.

Run the test with other models unloaded and the Muse server stopped. It resets expert banks before each pass, evaluates synthetic code and compares the last-position logits, every KV state tensor and its offset. Timings exclude loading the base model. Use `--layers 6` for a smaller check.

```sh
./test
./badger verify staccs-Muse-Spark-Open-816B-A42B-lecore-mlx
export PYTHONPATH="$PWD"
"$PWD/.badger/venv/bin/python" -B native/muse/verify_prefill.py
"$PWD/.badger/venv/bin/python" -B native/muse/verify_prefill.py --staged-first
```

## Reproduce the request sequence

Start a fresh server with the native reader built. Use one client at a time.

```sh
BADGER_PROFILE=1 ./badger serve staccs-Muse-Spark-Open-816B-A42B-lecore-mlx --ram-gb 100 --muse-draft 6 --vscode
```

In another terminal, run the [seven requests](../../docs/muse-spark.md#reproduce-on-any-configured-text-alias) first. Keep the same shell and server for the following commands. Add `--show` to each benchmark command to compare generated text.

```sh
bench staccs-Muse-Spark-Open-816B-A42B-lecore-mlx --show --tokens 104 \
  --prompt 'Implement a JavaScript todo list in a single HTML file. Return only HTML.'
bench staccs-Muse-Spark-Open-816B-A42B-lecore-mlx --show --tokens 84 \
  --prompt 'Write a Swift function to return the first non-repeated character of a string. Include an example. Code only.'
export PYTHONPATH="$PWD"
for pass in 1 2
do
  "$PWD/.badger/venv/bin/python" -B examples/benchmark_muse_edits.py --case sum
done
```

Choose **staccs-Muse-Spark-Open-816B-A42B-lecore-mlx (Badger)** in VS Code Ask and start a new chat. Send the following prompt.

```text
Return only the complete Python function below with the requested change, no Markdown.
def total(numbers):
    return sum(number for number in numbers if number > 0) * 2
Change only the multiplier from 2 to 3.
```

In the same chat send `Now change only the multiplier from 3 to 4. Return the whole function in the same format.`
