# Swift Metal Q8 generation on M5 Max

The installed Qwen3-Coder-Next-8bit worker exceeded 150 visible tokens/s in all 12 structured code runs. The four open-ended coding controls remained below 150. The same 84.66 GB checkpoint served every request in resident mode with FP16 compute and a single active stream. No auxiliary model or prompt copying was used.

| Task | Visible tokens | Baseline decode | Run 1 | Run 2 | Run 3 | Slowest end-to-end | Slowest worker |
|---|---:|---:|---:|---:|---:|---:|---:|
| swift | 631 | 104.2 | 470.1 | 437.3 | 464.8 | 388.9 | 429.3 |
| sql | 495 | 104.3 | 329.8 | 320.4 | 324.6 | 282.6 | 314.5 |
| c | 355 | 104.5 | 363.9 | 355.9 | 357.1 | 302.9 | 346.3 |
| python | 475 | 105.0 | 426.5 | 415.9 | 420.6 | 362.7 | 408.1 |
| lru | 256 | 104.6 | 104.3 | 103.0 | 103.8 | 97.6 | 102.9 |
| csv | 256 | 104.4 | 103.4 | 102.4 | 103.2 | 97.5 | 102.4 |
| queue | 256 | 105.5 | 103.6 | 102.2 | 102.9 | 97.5 | 102.3 |
| todo | 512 | 104.2 | 102.5 | 102.4 | 103.3 | 100.4 | 102.4 |

All rates use tokens per second. The first four tasks completed normally. They generate a Swift channel enum, SQL hourly schema, C interrupt prototypes and Python register enum. Swift and C passed type or syntax checks, Python passed AST parsing, and the SQL DDL loaded in SQLite. The requested numeric ranges were checked. SQLite only checks the portable subset. The remaining rows measure the first 256 tokens for LRU, CSV and queue and 512 for the todo app. They do not measure time to a working app.

Each round issued eight requests sequentially. The server logged zero reused input tokens for all 32 requests. The 24 accelerated outputs matched the baseline byte for byte. Floating-point differences may produce different results on other requests. The worker compares proposed tokens with causal Q8 predictions. After any disagreement it restores the original state and processes the accepted portion again.

Decode uses checkpoint-tokenized visible text after the first content chunk divided by the interval to the last content chunk. End-to-end includes prompt processing through stream completion on a loaded server. Worker timing counts actual emitted IDs over generation time with one millisecond added to cover log truncation. Both slowest columns use the three accelerated rounds only.

## Reproduce

Run the following from the repository root with this model unloaded elsewhere.

~~~bash
./badger serve qwen-coder --swift --compact-agent --pattern 64
~~~

In a second terminal from the same directory run

~~~bash
R=/Applications/oMLX.app/Contents/Resources/Python
export PYTHONPATH="$R/framework-mlx-base/lib/python3.11/site-packages"
P="$R/cpython-3.11/bin/python3.11"
out=$(mktemp -d)
"$P" native/benchmark_pattern.py "$out/base.json" --width 0 --controls
for i in 1 2 3; do
  "$P" native/benchmark_pattern.py "$out/run$i.json" --width 64 --controls --reference "$out/base.json" || break
done
~~~

The server accepts widths from 0 to 256. Zero is the default on restart. A request can override the setting with `badger_pattern`. The 64-token width worked well across four structured tasks in an exploratory sweep of 32, 64, 96 and 128. The sweep reused prompt prefixes and is separate from the final measurements. VS Code can use the existing qwen-coder (Badger) entry. These measurements use the local streaming API.

## Why ordinary code remains slower

The pattern predictor looks for recurring sequences with changing decimal fields in the current answer. No candidate blocks reached verification on the four controls. A separate simulation of copying the latest matching suffix of at least two tokens, assuming perfect rejection and each block costing only one step, estimated 107 to 116 tokens/s for those controls. That estimate applies only to that heuristic. The existing single-token path has about 9.5 ms per token. Reaching 150 requires under 6.67 ms. Estimated active weight reads and recurrent state traffic at that rate are about 591 GB/s versus roughly 567 GB/s in a local Metal streaming test. Cache effects make this an estimate. A learned draft model with high acceptance would be worth testing on open-ended code.
