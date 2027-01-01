# Qwen4-35B-A3B oQ4e on Apple Silicon

Use [mlx-community/Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/tree/d1223e32c3fcd2bcd984824c7ec2f5d7bd55921e). This adapter serves text and editor tools. It uses the bundled `tokenizer-compat` files with remote code disabled. It does not load the vision encoder. Other quantizations, including oQ8e, are outside the validated layout.

## Register an oMLX download

Download the full repository in oMLX. Keep the publisher directory, all seven weight shards and the tokenizer subdirectory together. From a Badger checkout with the pinned environment installed, run the following once. Choose a free port.

```sh
./badger add qwen4-35b-q4 "$HOME/.omlx/models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp" \
  --ram-gb 64 --port 18110 --input 49152 --output 16384
./badger plan qwen4-35b-q4
./badger run qwen4-35b-q4 'What is six times seven? Reply in digits.' --tokens 16
```

The 64 GB value is a process budget. The language model keeps all 40 routed expert banks resident, selects eight of 256 experts per token and maps the 12.8 GB n-gram table from the checkpoint. It caches a recent prompt boundary. With a budget of at least 48 GB and the default 512-token batches, it also retains the first 16,384 tokens of long prompts. This reserves another 2 GiB and can save prefill work after chat compaction. Reuse requires an exact prefix match. The native MLX path supports a single request at a time.

## Choose a backend

- Use `--mtp-depth 0` for greedy target decoding with one asynchronous step in flight.
- Use `--mtp-depth 3` to propose up to three tokens with the embedded Qwen4 MTP head. This is the default native setting. The target verifies the candidates. Compare depths on your own workload.
- Use `--preset normal` for the default depth-three decoder or `--preset fast` for Badger's independent speculative decoder. Both need only the Qwen4 checkpoint and the pinned Badger environment.

## Native Fast

```sh
./badger plan qwen4-35b-q4 --preset fast
./badger run qwen4-35b-q4 'Write a Python binary search tree.' --preset fast --tokens 1024
```

Badger runs the embedded MTP layer, maintains its draft cache and selects proposals with a Metal kernel for the six-bit vocabulary projection. Other head layouts use MLX. The Q4 name refers to the expert weights. MLX-VLM supplies the model layers, target forward pass and cache transactions. The embedded draft needs no separate download.

The decoder usually proposes three tokens. When a 14-token sequence repeats it can copy seven candidates from the current response. After a full match it can use an eight-token lookup until a copy is rejected. The target checks every candidate and supplies the correction or bonus token. Badger commits only the verified prefix and rebuilds the draft tail from the target states. Copy history and draft state are request-local. The decoder keeps verification at eight rows or fewer because wider copies slowed the repeated-card trial.

Fast with compact tool requests and a budget of at least 64 GB reserves another 4 GiB for prompt checkpoints at 512, 4,096, 8,192 and 20,480 tokens with the default batch size. Badger restores the longest exact match that leaves a suffix for computing logits. A change near the beginning can still force a full prefill. Only prompt states are retained. A trial reusing generated states changed a Python continuation and was discarded.

## VS Code

```sh
./badger serve qwen4-35b-q4 --preset fast --vscode
```

Select **qwen4-35b-q4 (Badger)** in a fresh Agent chat. Compact prompting is on by default and thinking is off. Optional reasoning levels are `low`, `high` and `xhigh`. If the [model manager](vscode.md#automatic-model-switching) owns the port, register with `./badger vscode qwen4-35b-q4`, put the launch flags in the profile's manager settings and restart the idle manager.

For a separate fast profile in the same Badger group, register the same checkpoint on another port with a new alias, for example `qwen4-35b-q4-fast`. Merge the following entry into `~/.config/badger-inference/manager.json` and restart the idle manager. Both aliases now use native MLX.

```json
{
  "qwen4-35b-q4-fast": {"args": ["--preset", "fast", "--compact-agent"]}
}
```

## Native Fast vs standalone Splash

On January 1, 2027, an M5 Max with 128 GiB on AC power ran [the subscription task](benchmark-template.md#subscription-prompt-test) sequentially in fresh VS Code Agent chats. Both used Allow All before submission, thinking off, a 16,384-token output limit and warm servers with zero initial prefix hits. Both workspaces passed preflight with Playwright 1.66.1 and Chromium 161.0.8219.4.

| Engine | All files | Editor elapsed | Requests | Output tokens | Decode tokens/s | Verification |
|---|---:|---:|---:|---:|---:|---|
| Native Badger Fast, compact MTP depth 3 | Incomplete | 240 s | 7 | 14,183 | 76.6 | Never started |
| Standalone Splash 1.9.3, DFlash2 auto | 39.8 s | 79 s | 19 | 17,173 | ~347.4 | Passed on retry 1 |

Badger wrote HTML at 77.1 s and CSS at 173.3 s. Its last two requests reused no prefix and took 35.0 s combined to reach their first tokens. VS Code displayed a tool call attached to a status sentence as text. The agent stopped without writing JavaScript. The parser now withholds ambiguous inline requests and allows one guided retry before any tool dispatch. The results above predate this fix and the extra prompt checkpoints.

Splash failed dialogs and mobile on round 0 at 20:48:47–20:48:59 UTC. A CSS repair passed both checks at 20:49:02–20:49:10 UTC. Its pooled decode rate is estimated from rounded server speeds. On the CSS write Badger emitted 3.76 tokens per cycle in 49.4 ms, compared with Splash’s reported 6.2 tokens per cycle at 374.6 tokens/s, about 16.6 ms. Outputs and tool histories differed.

## VS Code pricing-page trial before native copy optimization

One [subscription prompt](benchmark-template.md#subscription-prompt-test) per engine on an M5 Max, 40 GPU cores, 128 GiB, AC power, 2027-01-01. VS Code 1.151.1 Agent used 40,960 input and 16,384 output tokens as client limits. All servers were warm after unrelated smoke requests. Each started with no matching benchmark prompt cached and could reuse prefixes during its run. Thinking was disabled. Badger used compact mode with no jsdom guidance. No Badger prompt rewriting applied to the two standalone servers.

| Backend | Three files | Wall to final or stop | Editor elapsed | Requests | Output tokens | Decode tok/s | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Badger MLX, MTP 3 | 194 s | 287 s | 247 s | 9 | 14,675 | 73.6 | PASS on round 0 |
| Splash 1.9.3 standalone, DFlash2 auto | 62 s | 90 s | 72 s | 16 | 17,440 | ~362 | PASS after one repair |
| oMLX 0.8.7, MTP 3 and copy | 79 s | 188 s to stop | 160 s | 45 | 20,177 | ~158 | FAIL on round 0, stopped after invalid retry |

Wall times start at CLI submission and include approvals. Final times use the final server response or cancellation. Editor time excludes roughly 40, 18 and 28 seconds respectively, including approval waits and client overhead. All chats started with Manual permissions. Splash and oMLX showed Allow All partway through their runs. Rates pool generated tokens over decode time, estimated from rounded request speeds for Splash and oMLX. Engine accounting and tool histories differ. These are individual observations.

- Badger passed all six groups at 20:04:54–20:05:04 UTC. An earlier 40-second attempt returned raw function markup before any file write. After fixing special-token handling, the measured run used a fresh folder and chat.
- Splash failed dialog confirmation at 20:07:20–20:07:32. After a JavaScript change, group 5 passed at 20:07:35–20:07:43.
- oMLX failed desktop, dialog and mobile checks at 20:09:42–20:09:57. Its Agent attempted another initial check and then retried unchanged files at 20:11:11–20:11:20. The latter failed the same groups and is excluded as a valid repair. No successful completion time was recorded.

The unchanged verifier used Playwright 1.66.1 and Chromium 161.0.8219.4. SHA-256 was `fe0d509360cd41f224711fc9f7fa7388553d0ba97d2775fc427a77f87febc351`.

On a separate warm 129-token weather-dashboard sample, native depths 0 through 4 produced identical output at 72.2, 95.6, 119.4, 125.0 and 124.2 tok/s respectively. Depth 3 is a starting point for this hardware. The longer editor session shows why a short decode sample alone cannot predict end-to-end time.

## Native verification and streaming follow-up

With MTP enabled, a repeated 14-token suffix in the current output can supply seven candidates instead of running the draft head. The target verifies the entire block. Only matching tokens and the target's next prediction are emitted. Low acceptance pauses lookup for two cycles. Depth zero disables speculation. The speed file records cycles, copy cycles, accepted copies and cached prompt tokens. Plain text streams incrementally, with full XML validation for tool calls.

In paired 1,024-token tests, baseline and optimized token IDs matched on all three tasks. The repeated SVG list improved from 126.1 to 137.1 tok/s. The weather dashboard moved from 122.9 to 117.0 and Python from 120.5 to 120.3 tok/s. A wider 12-candidate trial lost speed and was discarded. In a synthetic history change with 16,384 reusable tokens, first-token time fell from 6.96 s to 0.13 s with identical 96-token output. This depends on shared context.

### Direct API comparison

Single warm, sequential local requests on the same hardware with temperature zero, thinking off and a 4,096-token cap. Rates use reported completion tokens divided by client wall time, including prefill. A short arithmetic request loaded each model before timing. The prompts requested a 60-item HTML list with repeated SVG checkmarks and a Python binary search tree library with tests. These requests used no editor tools or verifier. Output hashes differed across engines. The numbers measure throughput and do not establish equivalent code quality.

| Engine | HTML tokens / seconds | HTML tok/s | Python tokens / seconds | Python tok/s |
| --- | ---: | ---: | ---: | ---: |
| Badger native MLX with MTP 3 and copy | 4096 / 31.433 | 130.3 | 3524 / 29.194 | 120.7 |
| Standalone Splash DFlash2 | 4096 / 8.118 | 504.5 | 3800 / 8.469 | 448.7 |

On HTML, native Badger accepted 2,311 of 2,401 copy proposals over 343 copy cycles. Across 851 total cycles it averaged 4.8 tokens and 36.8 ms per cycle. Splash reported 7.3 tokens per cycle and 506.5 decode tok/s, about 14.4 ms per cycle. Native target verification remains the largest cost.
