# DeepSeek OpenCode benchmark suite

Use this suite for future Badger versus oMLX DeepSeek comparisons. Keep both raw runs and failures. The [scenario manifest](deepseek-scenarios.json) defines the order, exact prompts, fixture and expected results. Both todo cases read the [standard todo prompt](benchmark-prompt.txt) directly. Never substitute the old short prompt. If a scenario changes, version the workload and rerun both engines.

[25 December 2026 results and optimization priorities](deepseek-opencode-pair.md)

[Follow-up checkpoint and prefetch results](deepseek-tuning.md)

[Expert residency and eviction results](deepseek-expert-trials.md)

[GPU profiling and prefetch depth comparisons](deepseek-prefetch.md)

See the [prediction and eviction benchmark](deepseek-prediction.md) for the optional suffix predictor (`BADGER_DEEPSEEK_SUFFIX=1`), repeated miss-based redistribution (`BADGER_DEEPSEEK_PRESSURE=1`) and five-tick eviction (`BADGER_DEEPSEEK_ROUTE_AGE=5`). The pressure policy takes precedence over one-shot learning.

The [expert allocation experiment](deepseek-residency.md) keeps the fixed balanced layout by default. Set `BADGER_DEEPSEEK_LEARN_SLOTS=1` before starting the launcher to test one in-memory redistribution. Route recording is separate and disabled by default.

## Cases and grading

| Order | Case | Measurement | Pass condition |
|---|---|---|---|
| 1 | `todo-first` | First fresh chat in this series | Three completed writes, only index.html, styles.css and app.js present, no extra tool calls |
| 2 | `todo-repeat` | New chat with the same user text, path and loaded server | Same grading as the first case. Report actual prefix hits separately |
| 3 | `theme-edit` | Read and edit an existing stylesheet | Read first, use edit, change just the normal and hover backgrounds and preserve the cancel rule and all other bytes |
| 4 | `logic` | Small JavaScript reasoning task with no tools | Exact JSON values, sum and count. No Markdown, tools or files |

Every case uses a new session and an empty directory at the same absolute path, with only the specified fixture added. A successful CLI exit alone is insufficient. Record length stops, invalid tool calls, retry errors and missing files. For the todo prompt only the event stream, filenames and timestamps are used. Do not open, run or evaluate the app. CSS checks run outside the timed interval. The logic case parses the answer as JSON without executing generated code.

## Run both engines

Use OpenCode 1.19.6 for a matched rerun. Log the physical host, OS, engine versions, exact checkpoint, memory targets, cache state and all flags. Start each timer after its model is loaded. Have only one engine serving the checkpoint at a time with no other traffic. These scripts use local OpenAI-compatible providers and read credentials from the existing Badger and oMLX settings. They leave the user's OpenCode configuration intact. Keep the result folder private because it contains tool arguments and output.

Keep the Mac awake and connected to power. Check `pmset -g batt` before each leg and periodically throughout both runs. Record the power profile with `pmset -g custom` and check `pmset -g log` for interruptions. The commands below prevent idle sleep during each leg. Exclude any case interrupted by sleep, retain its raw data and label the rerun with its cache state.

From the repository root choose a new absolute results directory outside the repository and use that same path in each terminal. The runner refuses to reuse a case directory. Allow enough space for generated files and events.

```sh
export SUITE="$HOME/badger-benchmarks/deepseek-pair-01"
./native/muse/build
./examples/serve_deepseek_opencode.zsh
```

In a second terminal, set the same SUITE path and run the first leg.

```sh
export SUITE="$HOME/badger-benchmarks/deepseek-pair-01"
caffeinate -i python3 examples/benchmark_deepseek_suite.py badger "$SUITE"
```

The optional comparison client takes credentials from `OMLX_BENCH_KEY`, the server port from `OMLX_BENCH_PORT` (default 8000) and a separate log file from `OMLX_BENCH_LOG`. Supply these only to the comparison process. It no longer searches for app settings or logs.

After the leg ends, stop the idle Badger server. In oMLX, select `mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp`, turn on SSD Engram offload, MoE expert offload at **28% resident**, and Lightning MTP. Check that the machine has enough memory for this profile. Load it and confirm the server log reports 108/384 experts resident per layer and DSpark active. Use the local HTTP endpoint and oMLX default log location. Then run the other leg and produce a sanitized report.

```sh
caffeinate -i python3 examples/benchmark_deepseek_suite.py omlx "$SUITE"
python3 examples/report_deepseek_suite.py "$SUITE" > "$SUITE/metrics.jsonl"
```

Restore previous settings and model after the test. For repeated pairs alternate engine order and use a clean root per pair. Always preserve case order within a leg. For a closer control, keep path lengths and the skill inventory constant. The same user prompt need not produce an identical system prompt. Different model aliases, agent metadata, changing skill locations and engine chat templates can alter the actual token sequence.

## Client and timing contract

OpenCode runs via its CLI in the default build agent. Keep title generation and the normal tool inventory. Disable sharing, model-list refresh and auto-update. Restrict access outside the workspace. Require approval for shell and web tools, which none of the cases require. Context is 49,152 tokens with a 4,096-token response cap. This profile differs from the [file-edit-only microbenchmark](deepseek-opencode.md) and from an interactive TUI session. Never pool these profiles.

- **Files ready** measures CLI launch to the last required file modification, including automatic title work. Only successful file tasks get this number.
- **Chat time** measures CLI launch through process exit, including the last follow-up, and is recorded for failures too.
- **Model TTFT** starts at the first main model request, excluding the automatic title. Title time is its own model duration. Requests can overlap. Avoid summing durations to reconstruct wall time.
- **Decode t/s** pools generated tokens after the first token of each applicable call over its decode seconds. Use all main calls through the final file write, or all main calls for text-only tasks. Exclude title and post-write commentary. A failed task can have a decode rate but no successful file time.
- **Instrumentation** uses Badger's local speed samples and oMLX completion events, with OpenCode step and tool events. Use the single extra small request as the title only when there is exactly one more model call than reported agent steps. Inspect any warning before trusting rates. Badger's meter keeps six recent calls. oMLX timings are rounded to hundredths. Zero logged cache hits can reflect missing telemetry, so check the backend logs.
