# DeepSeek V4.1 Flash with OpenCode

> Historical measurements from the retired runtime. For the current setup, see [standalone DSpark](standalone-dspark.md).

For Badger versus oMLX DeepSeek comparisons, use the [standard four-case OpenCode suite](deepseek-suite.md) and report all cases, including failures.

The profile targets the local mlx-community DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp checkpoint on a 128 GiB Mac. Unload other large models before starting. The target is 110 GB. Badger still checks available memory at launch. Rebuild the native reader after updates.

```sh
./native/muse/build
./examples/serve_deepseek_opencode.zsh
```

With the local OpenCode provider named `badger-deep`, start a chat from the intended project in a second terminal.

```sh
opencode -m badger-deep/mlx-community-DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp
```

On a new installation configure an OpenAI-compatible provider with the server's printed loopback base URL (here `http://127.0.0.1:18108/v1`), the exact Badger alias as model ID and a file reference to the corresponding `~/.config/badger-inference/<alias>.key`. The benchmark used a 49,152-token client context with a 4,096-token output limit.

For a one-shot CLI task, supply a short title to skip the extra model call for automatic naming. In the repository root the following runs the standard prompt in a new temporary workspace. It assumes the local provider above is configured.

```sh
prompt="$(cat docs/benchmark-prompt.txt)"
workspace="$(mktemp -d)"
opencode run --dir "$workspace" --title "Todo app" -m badger-deep/mlx-community-DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp "$prompt"
```

The standard suite keeps automatic titles. Use a fresh results directory and add `--fixed-title` to the benchmark runner for a separate experiment. Check `fixed_title` and `title_s` in the resulting report.

See [checkpoint and prefetch measurements](deepseek-tuning.md) for the AC comparison. To reproduce the title-only control after a standard leg, choose a fresh directory and run the following command.

```sh
caffeinate -i python3 examples/benchmark_deepseek_suite.py badger "$SUITE-title" --case todo-first --fixed-title
```

See the [expert residency and eviction trials](deepseek-expert-trials.md) for the later 110 GB tests. Eligible warm suffixes through 3,328 tokens can keep the expanded expert banks when the staging buffer and scratch space fit.

See the [prediction and eviction benchmark](deepseek-prediction.md) for the optional suffix predictor (`BADGER_DEEPSEEK_SUFFIX=1`), repeated miss-based redistribution (`BADGER_DEEPSEEK_PRESSURE=1`) and five-tick eviction (`BADGER_DEEPSEEK_ROUTE_AGE=5`). The pressure policy takes precedence over one-shot learning.

The [expert allocation experiment](deepseek-residency.md) keeps the fixed balanced layout by default. Set `BADGER_DEEPSEEK_LEARN_SLOTS=1` before starting the launcher to test one in-memory redistribution. Route recording is separate and disabled by default.

## State reuse

- The system checkpoint ends at the first user marker, subject to the configured upper bound. A 512-token minimum allows short OpenCode prompts to qualify. Shorter prefixes skip this split. Moving workspace metadata or changing tool schemas can prevent reuse.
- A compact agent server retains up to two system boundaries and three recent prompt ends within a combined 512 MiB state budget. The longest exact match wins. Snapshots include the complete seven-field layer state. Incomplete or padded states are ineligible.
- Up to 4,096 input tokens, the in-memory entry can also retain prompt logits and the DSpark hidden features to start decoding immediately on an identical request. A changed token disqualifies the full hit. Every response is generated again with target verification.
- The OpenCode launcher enables `BADGER_DEEPSEEK_DISK=1`. This persists up to two system snapshots, each limited to 256 MiB of tensors, under `~/.cache/badger-inference/deepseek/<alias>/`. These files contain sensitive model state derived from the prompt. They are private to the user and unencrypted. Set the flag to 0 before launch to disable disk reads and writes. Remove that specific cache directory while the server is stopped to purge existing entries.
- The SSD key checks prefix length and token digest. The runtime signature covers the model path, checkpoint metadata, adapter and vendor source, MLX version and CED setting. Files use atomic replacement and a checksum. Corrupt files are discarded and the server falls back to prefill. Only a matching system state survives restart. Expect the suffix and expert cache to need work.
- DSML's tool block starts with a blank line. The template supplies it on replay. Preserve ordinary text while avoiding duplicate separators for assistant tool messages. Badger reuses live state only if the full committed tokens still match. A changed tool argument or ordering can force fallback. The client still executes each tool and sends real results.

## Experimental controls

This opt-in launcher selects the combined async, adaptive and predictive settings used for the retention trials. Standard server invocations keep the native asynchronous reader, adaptive DSpark threshold, prediction and SSD persistence opt-in. For a synchronous comparison with prompt caching, use the following command.

```sh
BADGER_DEEPSEEK_ASYNC=0 BADGER_DEEPSEEK_ADAPTIVE=0 BADGER_DEEPSEEK_PREFETCH=0 \
    ./examples/serve_deepseek_opencode.zsh
```

| Environment variable | Effect |
|---|---|
| `BADGER_DEEPSEEK_SYSTEM_TOKENS=7168` | OpenCode launcher default. Save one checkpoint at this token count or the first user marker, whichever comes first. A changing skill list can shorten the common prefix. Restore only exact token matches. |
| `BADGER_DEEPSEEK_EARLY_TOKENS=0` | A positive value below the system boundary adds a second split. This can increase cold prefill time and displace the shared checkpoint when automatic titles use another slot. |
| `BADGER_DEEPSEEK_DRAFT_ROWS=auto` | Start at two predicted rows per next layer. Reassess after at least 128 scheduled rows. Increase by one at 90% or higher use and decrease by one below 75%, staying within 1–6. Integers 0–6 select fixed widths. Zero disables speculative row reads and keeps route retention. |
| `BADGER_DEEPSEEK_ROUTE_AGE=4` | OpenCode launcher default. Age expert popularity by four ticks per fused verification route on the elastic DeepSeek profile. Set 1 to restore the original eviction rate. Other supported values are 2, 5 and 8. |
| `BADGER_DEEPSEEK_ASYNC=1` | Start a native C++ dispatch group after the bank fence and before submitting resident Metal projections. Join before exposing any new row, including error paths. Rebuild the native library before testing. |
| `BADGER_DEEPSEEK_PREFETCH_LAYERS=1` | Queue speculative reads up to one through four layers ahead in draft mode. Default 1. See [GPU and prefetch measurements](deepseek-prefetch.md). |
| `BADGER_DEEPSEEK_GPU_PROBE=1` | Optional profiling with sampled Metal fences and remaining host read waits. Disable for normal use. |
| `BADGER_DEEPSEEK_PREFETCH=draft` | Use the previous 16-token context and the DSpark proposal to predict routes. Stage up to six missing experts of the next layer using alternate CPU buffers. Only target-selected misses can be installed. Protect likely next-block hits within slot capacity. Predictions remain in memory only. |
| `BADGER_DEEPSEEK_ADAPTIVE=1` | Adjust the cumulative probability threshold in 0.10 steps after at least 32 proposed tokens. High acceptance allows more proposals. Low acceptance shortens them. Hardware-independent ceiling is the model's five DSpark positions. |
| `BADGER_DEEPSEEK_BRANCHES=0` | Disable multi-boundary retention for a direct server invocation. The OpenCode launcher sets it to 1. |
| `BADGER_DEEPSEEK_REUSE=0` | Disable prefix hits for a control run. |

Read time in the profile is the remaining wait after kernel submission. With prediction, work moves into the route and staging phases. Compare total decode time, expert misses and the full client time before deciding a change helps. Never add overlapping timings or infer SSD bandwidth from the final wait alone.

## Reproduce

Use the [standard todo app prompt](benchmark-prompt.txt) verbatim in interactive sessions. The OpenCode benchmark reads this file directly. Report interactive timings separately from the restricted CLI benchmark.

After starting the server, run `python3 examples/benchmark_deepseek_opencode.py --runs 2` using the preconfigured `badger-deep` provider with only this client active. This launches two fresh CLI chats and gives them the same empty path by moving each result directory outside that path. Only file edits are allowed. Generated files and JSON measurements are left in the printed temporary directory. It checks the three filenames and timestamps but does not evaluate the generated applications. The server should have no other traffic during sampling.

CLI times start before launching OpenCode, with the server already loaded. The file time is the modification time of the third file. Chat time includes the final model turn and CLI exit. First token is measured from model request start. Decode speed through the third file is the sum of generated tokens after the first token in each writing turn divided by total decode seconds. Retain the output counts because different completions can change elapsed time independently of throughput. Change the workspace, prompt or tools to measure partial cache reuse rather than an exact repeat.

## Measurements on the 128 GiB test Mac

OpenCode 1.19.6, three-file HTML, CSS and JavaScript todo prompt. The previous session used a slightly different workspace and 3,003 input tokens. All new runs used 3,004 input tokens. These are single observations per configuration. Cold means no prompt hit after server load. The previous session is context for the measurements rather than an isolated A/B test.

| Run | Prompt reused | First token (s) | Tokens | t/s | All files (s) | Follow-up model time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Prior cold | 0 | 27.150 | 1590 | 18.50 | 114.07 | 21.47 |
| Prior repeat | 0 | 21.950 | 1597 | 21.67 | 96.30 | 20.04 |
| Short checkpoint before DSML fix | 0 | 30.549 | 1693 | 19.43 | 118.61 | 17.79 |
| Async, adaptive, predictive cold | 0 | 29.756 | 1693 | 19.51 | 117.50 | 5.11 |
| Async, adaptive, predictive repeat | 3004 | 0.660 | 1693 | 21.10 | 81.55 | 2.76 |
| With retention, cold | 0 | 26.843 | 1693 | 19.21 | 115.80 | 2.89 |
| With retention, repeat | 3004 | 0.003 | 1693 | 22.06 | 77.35 | 3.18 |
| SSD restart, synchronous reads | 2933 | 10.930 | 1693 | 19.72 | 97.68 | 3.36 |

On the retention repeat the DSpark head accepted 1,386 of 1,520 proposals. Badger used 31,568 of 32,086 predicted rows. The final client turn reused 4,696 of 4,737 tokens instead of replaying the generated files. These rates apply to a repeated task. Only 137 of 426 speculative row reads were useful in the cold run. Route history is not saved across restarts.

The minimum time to generate 1,693 tokens at 22.06 t/s is about 77 seconds, even with a fully cached prompt. A sub-minute result at that length requires more than 28.2 t/s, plus room for client and prefill latency.

### Controlled response checks

Each profile generated up to 192 tokens three times on the same JavaScript class request, with greedy target verification, without tools. The two warm columns use exact prompt hits. The synchronous and full predictive configurations followed the todo workload, while the two intermediate configurations started in fresh workers. Compare the warm columns and avoid attributing differences solely to one flag.

| Profile | First t/s | Repeat 1 t/s | Repeat 2 t/s | Warm mean t/s |
|---|---:|---:|---:|---:|
| Synchronous | 20.63 | 24.30 | 25.79 | 25.05 |
| Native async | 16.06 | 25.97 | 27.03 | 26.50 |
| Async + adaptive DSpark | 16.22 | 26.43 | 27.67 | 27.05 |
| Async + adaptive + draft routes and retention | 20.85 | 27.38 | 27.09 | 27.24 |

All 12 generated responses had the same SHA-256 digest. The 192-token rates do not predict whole-task speed.
