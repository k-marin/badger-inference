# Badger Swift versus oMLX on M5 Max

Both local servers used the same NexVeridian Qwen3-Coder-Next-8bit directory, one at a time. Badger used the fused Swift worker with FP16 conversion. These are streamed HTTP requests using the servers’ own templates. Badger added 49 input tokens on the first coding request. Output content can differ. This measures latency and throughput, not code quality or VS Code tool execution.

| Median for three coding prompts repeated three times | oMLX | Badger Swift |
|---|---:|---:|
| First visible text | 62 ms | 129 ms |
| Visible decode tokens/s | 72.28 | 105.12 |
| Total for 256 tokens | 3.596 s | 2.558 s |

Each server received a separate warmup. The nine measured prompts rotated in the same order. oMLX already had the short prefixes cached from a preliminary trial. Badger keeps only the latest prompt and one batch boundary. The preliminary trial had overlapping requests and is excluded from this table. Temperature was zero. Decode rate counts visible tokens after the first text chunk divided by time between the first and last text chunks. Both servers sent one token in the first chunk. Total time includes the entire HTTP request through the stream terminator.

## Repeated long prompt

A generated Swift file and question occupied 20,479 tokens on oMLX. The last two exact repeats took 2.740 and 2.753 seconds on oMLX versus 1.593 and 1.594 on Swift, with 128 output tokens. The first uncached Swift request took 9.017 seconds. The initial oMLX cold sample overlapped another request, so there is no clean cold comparison. Exact repeats favor full-prompt snapshots. Normal agent turns change the suffix.

A separate Swift check compared a repeated prompt and a changed suffix with fresh results. All 64 visible tokens matched for each pair. The changed suffix took 229 ms to first text with a matching boundary versus 1.518 seconds after eviction. This is a single observation.

## Reproduce locally

Use the bundled Python with tokenizers installed. From the native directory, run each command while only its corresponding server holds the checkpoint. The benchmark never unloads models. It reads the local API keys and stores only synthetic prompts, responses and timings in the output files. Choose new filenames to preserve previous runs.

```sh
R=/Applications/oMLX.app/Contents/Resources/Python
export PYTHONPATH="$R/framework-mlx-base/lib/python3.11/site-packages"
PY="$R/cpython-3.11/bin/python3.11"
"$PY" compare_chat.py omlx /tmp/omlx.json
"$PY" compare_chat.py omlx /tmp/omlx-long.json --long
# Release Qwen from oMLX, then start Badger with --swift in another terminal.
"$PY" compare_chat.py swift /tmp/swift.json
"$PY" compare_chat.py swift /tmp/swift-long.json --long
```
