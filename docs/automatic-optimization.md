# Automatic optimization for local MoE models

Run commands from the Badger checkout. `--mode auto` chooses where the model fits. Add `--optimize auto` to select the implementation. These flags are per launch. The saved RAM target and the model files stay unchanged.

For Flash Next Q4, use [`--preset normal`, `fast` or `fastest`](flash-presets.md) to choose the draft, verification policy and GPU kernels together. Run `./badger presets` to see the choices without loading weights.

## Start with a known model

```sh
cd ~/dev/badger-inference
./badger list --by-size
./badger plan muse-spark --ram-gb 100 --optimize auto
./badger serve muse-spark --ram-gb 100 --optimize auto --vscode
```

Use one engine at a time. Wait for **Badger ready**, then select **muse-spark (Badger)** in VS Code Ask. Stop the server with Control-C before starting another. A plan made with a server running sees the memory available for a second load.

## Before choosing a larger Q4 checkpoint

```sh
./badger plan muse-spark --ram-gb 100 --estimate-q4
./badger plan deepseek-v4 --ram-gb 100 --estimate-q4
```

The forecast replaces the three packed expert matrices with four bits per weight and preserves all dimensions, scales, biases, group sizes and base tensors. It reads headers only. It neither converts the checkpoint nor infers the quality of another quantization.

For the installed Muse layout this gives about **459.98 GB** of text weights, including 10.62 GB of base weights. At 100 GB usable the estimated startup requirement is 41.89 GB for hybrid and 478.90 GB for resident. The conservative cache estimate after startup reserves is 33 of 256 rows per bank. One token with no expert cache hits could require 14.04 GB of expert data, up from 7.80 GB. The forecast is a capacity check. It does not prove that a different download will load or reach a given speed. Use a Q4 checkpoint quantized from higher-precision weights to evaluate Q4 quality.

## Add a downloaded model

Use a local MLX directory or its unique folder name. Replace the sample path and use the [publisher-qualified alias](configuration.md#model-naming-and-provenance) shown in the preview. First preview the match and then save the profile.

```sh
MODEL="$HOME/.omlx/models/Publisher/Model-4bit"
./badger auto-add "$MODEL" --ram-gb 100 --dry-run
./badger auto-add "$MODEL" --ram-gb 100
./badger plan Publisher-Model-4bit --ram-gb 100 --optimize auto
./badger verify Publisher-Model-4bit --optimize auto
./badger run Publisher-Model-4bit 'What is the capital of France?' --tokens 24 --optimize auto
./badger serve Publisher-Model-4bit --ram-gb 100 --optimize auto --vscode
```

Select **Publisher-Model-4bit (Badger)**. Keep the server running during chat. Use `./badger status Publisher-Model-4bit` in another terminal to inspect the live cache, then stop the server when finished. For text-only GLM and DeepSeek use Ask with tools disabled. The verification command checks one full expert bank per quantization signature, including slot replacement on Metal. It can require more temporary memory than a single decode step.

The checkpoint must match a [registered adapter and supported tensor layout](configuration.md#compatibility-boundaries). Validation checks the affine weight, scale and bias tensors for all three expert projections. An unsupported family, dense model, GGUF or custom packing still needs its own implementation. Flash Next has a dedicated mapped Swift worker with its own [validation procedure](../native/flash-next/README.md).

## Decision rules

| Situation | Selected path |
|---|---|
| Supported Qwen3-Next fits in RAM | Fused Swift when the worker is built, the exact decoder dimensions match and the expert and shared projections are eligible Q4 or Q8 with groups of 64. Otherwise resident MLX. |
| Other supported model fits | Resident MLX. Flash Next retains its dedicated Swift path with mapped PLE. |
| Supported affine model exceeds usable RAM | Hybrid paging when base, context and scratch estimates fit. Reserve space for two active expert banks. Decline the load if headroom is inadequate. |
| Apple Silicon with compatible hybrid weights | Metal-backed slots, frequency ranking, recent routing traces and asynchronous evaluation. Apportion slots by layer demand only for equal-size rows. |
| Native positional reader built | Sample checkpoint read batches on launch. Use one isolated predicted row ahead of demand when supported. An incorrect prediction never selects an expert. |
| Small routed payload and wide bank | For non-Muse banks at least four times the routing width with up to 32 MiB per routed group, gather only the requested rows when the live bank is more than twice the active group. |
| Muse hybrid | Default to six verified draft tokens. Keep its long-prompt overlap and router-specific prediction separate. Only the matching eight-expert 4096 × 4096 Q2 layout with group size 64 uses the paired Metal kernel. |

The optimizer reads the per-token routing width from model metadata. The installed DeepSeek routes six experts, GLM and Muse eight, and Qwen Coder ten. The reported cold bytes count the packed weights and metadata for those rows across the text tower. They are an upper estimate of demand at zero hits. Actual disk traffic depends on reuse and file caching.

### Controls and measurement

- Omit `--optimize` to retain existing family defaults. Use `--optimize off` for the NumPy pager in hybrid mode or ordinary MLX in resident mode. Flash Next always uses its dedicated worker. Off sets its MTP depth to zero.
- Use `--mode hybrid` to force offloading or `--mode resident` to require a full load. The RAM target is a process budget with live pressure feedback. Actual usage varies.
- Build the shared C reader with `./native/muse/build`. It retains its original build location. Without it, the slots use Python workers and native prefetch and read tuning are skipped. Without Metal, the hybrid engine falls back to the NumPy pager.
- Planning reads metadata by default. To time the reader on a supported hybrid plan, add `--probe-io` to `plan --optimize auto`. Serving and running an optimized native hybrid model do this automatically. Each trial uses at most 64 MiB and the entire sample at most 192 MiB. The fastest sampled group size limits each native call. The reported effective rate may include cached pages and is unsuitable as an SSD specification.
- Use `BADGER_PROFILE=1` for worker timings and miss counts. Set `BADGER_GATHER=0`, `BADGER_HISTORY=0`, `BADGER_PIPELINE=0`, `BADGER_FREQUENCY=0` or `BADGER_ADAPT=0` to isolate individual non-Muse paths. `BADGER_LOOKAHEAD=0` and `BADGER_NATIVE_READS=0` apply across native hybrid adapters. See [Muse controls](../native/muse/README.md#controls) for Muse-specific switches.

## Local validation on 24 December 2026

The 128 GiB M5 Max ran one engine at a time. The Qwen3-Coder-Next checkpoint has 44.84 GB of indexed tensors and Q4 routed experts. At 64 GB the planner selected the fused Swift worker and a one-shot arithmetic request returned 42. At 24 GB the weights exceeded the target, forcing SSD-backed hybrid operation. The saved profile remained at 64 GB.

### Five streamed requests with a 24 GB target

| Run | Decode t/s | Full request t/s | Total client time | Logical misses after first token |
|---|---:|---:|---:|---:|
| baseline | 10.11 | 5.79 | 25.22 s | 9,321 |
| final1 | 21.34 | 11.44 | 12.76 s | 5,597 |
| off | 10.28 | 6.06 | 24.11 s | 9,224 |
| final2 | 27.80 | 15.00 | 9.74 s | 5,439 |

[Per-request measurements](automatic-q4.csv) include all four runs. The baseline used the previous build. The installed build ran auto, off, then auto with a fresh server each time. All 20 responses stopped naturally and matched the baseline text for their respective prompt. Each series produced 146 visible tokens. Decode uses pooled tokens after the first visible chunk divided by total stream time. Full request throughput includes time to first text. The same two short prompts recur, so these measurements include warm expert reuse. They do not establish performance on long, novel tasks or larger models.

A development run on wide slots without compact gathers measured 8.04 decode t/s, including a repeated response with just two post-first misses. Turning off asynchronous evaluation measured 7.86 t/s. Gathering the selected rows before the projection improved this small-row workload. The faster storage sample occurred in the slower of the two optimized runs.

To reproduce, start a fresh server for each value of `--optimize` and run the client in another terminal. The off switch is the reference comparison on the installed code.

```sh
BADGER_PROFILE=1 ./badger serve qwen-coder-fast --ram-gb 24 --optimize auto
```

```sh
PY=/Applications/oMLX.app/Contents/Resources/Python
export PYTHONPATH="$PY/framework-mlx-base/lib/python3.11/site-packages"
swift_prompt='Write a Swift function that returns the sum of two Int arguments. Return only the code.'
python_prompt='Write a Python function that returns only the even integers in a list. Code only.'
"$PY/cpython-3.11/bin/python3.11" examples/benchmark_stream.py qwen-coder-fast --tokens 48 --show \
  --prompt "$swift_prompt" --prompt "$swift_prompt" --prompt "$python_prompt" \
  --prompt "$swift_prompt" --prompt "$python_prompt"
```

### VS Code Ask with Qwen Q4 at 24 GB

A new Welcome window used **qwen-coder-fast (Badger)** and seven tool definitions. It sent the Swift prompt above and then `Change only the function name to addInts. Return only the complete Swift function.` Both trials returned the correct sum and the requested rename. Each started a fresh server. The second trial added exact recurrent-state reuse to the optimized pager. The short direct requests above were measured before that addition and are shorter than the 2,048-token snapshot threshold.

| Version | Request | Input tokens | Reused tokens | Worker time to first token | VS Code elapsed |
|---|---|---:|---:|---:|---:|
| Auto before recurrent reuse | Sum | 10,836 | 0 | 31.06 s | 34 s |
| Auto before recurrent reuse | Rename | 10,926 | 0 | 32.43 s | 35 s |
| Auto with recurrent reuse | Sum | 10,835 | 0 | 34.48 s | 36 s |
| Auto with recurrent reuse | Rename | 10,925 | 10,240 | 5.02 s | 7 s |

These are single UI observations. The editor showed zero token counts, so token counts come from the server. Fresh chats still pay the full prompt cost. Only a follow-up with a matching prefix can resume.

Qwen3-Next mixes full attention and recurrent layers. For optimized hybrid Metal execution, Badger retains one complete prompt-batch boundary. It saves at most 256 MiB of recurrent state and checks the input token IDs before reuse. On a match it restores the linear layers and trims full attention to the same offset. An earlier mismatch forces a fresh pass. Set `BADGER_RECURRENT_REUSE=0` on launch to turn this off.

With servers stopped, run [the integration check](../examples/verify_recurrent.py) from the checkout. It needs the local Q4 alias and Metal. A 2,112-token prompt followed by a changed suffix reused 2,048 tokens. Final logits, KV and recurrent states matched an independent full pass across all 48 layers. An unrelated prompt discarded the saved state.

```sh
PY=/Applications/oMLX.app/Contents/Resources/Python
export PYTHONPATH="$PY/framework-mlx-base/lib/python3.11/site-packages"
"$PY/cpython-3.11/bin/python3.11" -B examples/verify_recurrent.py
```

### Other checkpoints

Expert verification returned zero maximum error on the sampled inputs for Muse, Qwen Coder Q4 and Q8, DeepSeek V4 and both GLM 5.3 profiles, including replacement and resize checks. Muse answered Paris at the 100 GB target. Both GLM profiles returned 42 for six times seven. DeepSeek V4 returned 14 on both the previous and optimized engines for the exact wording `What is 6 times 7? Reply with only the number.` DeepSeek and mixed-bit GLM both generated January, February, March in the 40 GB multi-token check. Matching a reference verifies execution, while answer accuracy needs its own tests.
