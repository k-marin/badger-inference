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

The 64 GB value is a process budget. The language model keeps all 40 routed expert banks resident, selects eight of 256 experts per token and maps the 12.8 GB n-gram table from the checkpoint. Single-request decoding caches a recent prompt boundary. With a budget of at least 48 GB and the default 512-token batches, it also retains the first 16,384 tokens of long prompts. This reserves another 2 GiB and can save prefill work after chat compaction. Reuse requires an exact prefix match.

## Choose a backend

- Use `--mtp-depth 0` for greedy target decoding with one asynchronous step in flight.
- Use `--mtp-depth 3` to propose up to three tokens with the embedded Qwen4 MTP head. This is the default native setting. The target verifies the candidates. Compare depths on your own workload.
- Use `--preset normal` for the default depth-three decoder or `--preset fast` for Badger's independent speculative decoder. Both need only the Qwen4 checkpoint and the pinned Badger environment.
- Use `--preset fastest` with the separate Qwen4 DFlash2 weights for single-request coding. All eight routed experts stay active.
- Use `--max-concurrent-requests 2` through `4` on a directly served alias for continuous batching. Omit presets and use target-only decoding. The model manager serializes requests while a selected model owns its slot.

## Native DFlash2

Download only the configuration and weights from [incoai/Qwen4-35B-A3B-DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/tree/c57d1bbcaafd9d1f76926faeec721d46328d4272). The CLI checks both SHA-256 digests before loading the target. Flash Next weights have a different layout.

```sh
.badger/venv/bin/hf download incoai/Qwen4-35B-A3B-DFlash2 config.json model.safetensors \
  --revision c57d1bbcaafd9d1f76926faeec721d46328d4272 \
  --local-dir "$HOME/.cache/badger-inference/qwen4-35b-dflash2"
./badger plan qwen4-35b-q4 --preset fastest
./badger serve qwen4-35b-q4 --preset fastest --compact-agent
```

Use `--dflash2 DIR` for a different directory. A 64 GB budget with the limits above gives a 46.49 GB working-set estimate. Badger uses the pinned MLX-VLM layer implementations with its own scheduler, Metal projections, target verification and cache handling.

The five-layer draft reads the learned attention inputs of zero-based target layers 20, 24, 28, 32 and 36. It retains up to 2,047 context positions and proposes up to seven tokens in parallel. Badger scores the 16 candidates at each position against each possible predecessor. Conditional probabilities determine whether the target should check two, four, six or eight rows. If the target corrects a token to another candidate, the next cycle can verify a confident continuation from that branch. Only the accepted prefix updates the target state. This is one path per verification pass. Use `--verify-rows all` for the full neural block.

The Metal Q4 projections pair routes to the same expert to share reads, including the affine scale and bias. Q8 projections reuse weights across verification rows. The verifier appends the attention keys and values once per block, maintains causal sparse selections in pairs and scores the entire Q6 target vocabulary in groups of up to four rows. MLX-VLM retains the recurrent states needed for rollback.

The experimental setting `BADGER_QWEN4_DRAFT_AHEAD=1` queues draft context and key/value projections on another MLX stream after the last feature arrives. It leaves the draft cache untouched until the target commits. Short trials showed mixed throughput, so it defaults to off. GPU concurrency has not been confirmed by a trace.

## Local API

Qwen4 accepts `POST /v1/chat/completions` and a stateless subset of `POST /v1/responses` on the same authenticated loopback port. Use `stream: true` for server-sent events. For Responses, pass text or a full history of text messages, function calls and function outputs. The local endpoint has no hosted tools, background jobs, server-side conversation IDs or priority tier.

```json
{
  "model": "qwen4-35b-q4-fast",
  "instructions": "Return only the revised function.",
  "input": "Rename answer to result in this code.\nfunction answer() { return 42; }",
  "prompt_cache_key": "editor-project-7",
  "prediction": {"type": "content", "content": "function answer() { return 42; }"},
  "reasoning": {"effort": "none"},
  "max_output_tokens": 256,
  "stream": true,
  "store": false
}
```

- Put stable instructions, schemas and shared context first. Append changing diffs and tool results in chronological order. For keyed requests Badger orders tools by name and checks every prefix token. The key selects a local cache slot. With a 64 GB budget, two keys can hold independent snapshots in addition to the unkeyed cache. Smaller budgets retain one key. Keyed snapshots cover 512, 4,096 and the last complete batch up to 16,384 tokens. Shorter prompts can miss the cache entirely. Changing keys isolates reuse.
- For edits, put the source in the input. The optional `prediction.content` string supplies draft candidates only. A mismatch falls back to the target token and a six-token match can resume copying. Prediction counts describe proposed tokens tested by the verifier. The first target token and bonuses are excluded. Predictions and keyed caching require a single lane. Predictions also require MTP or DFlash2.
- Set `reasoning.effort` or `reasoning_effort` to `none`, `low`, `high` or `xhigh` per request. The server default is thinking off. Set `parallel_tool_calls` to `true` to allow up to eight separate validated calls. The client controls permissions, execution and concurrency. Keep this off when one operation depends on another.
- A three-lane test served three concurrent, 48-token Responses streams with the same output text as individual calls. Use a directly served port for batching. The extra lanes increase the memory budget and disable speculative decoding.

## Native Fast

```sh
./badger plan qwen4-35b-q4 --preset fast
./badger run qwen4-35b-q4 'Write a Python binary search tree.' --preset fast --tokens 1024
```

Badger runs the embedded MTP layer, maintains its draft cache and selects proposals with a Metal kernel for the six-bit vocabulary projection. Other head layouts use MLX. The Q4 name refers to the expert weights. MLX-VLM supplies the model layers, target forward pass and cache transactions. The embedded draft needs no separate download.

For draft predictions, the Metal kernel reads the first 98,304 and last 512 vocabulary rows directly from the checkpoint. This retains chat and tool delimiters without allocating another projection matrix. A target bonus outside these ranges restores full drafting for four neural rounds. Target verification always uses all 248,320 vocabulary rows.

The decoder usually proposes three tokens. When a 14-token sequence repeats it can copy seven candidates from the current response or the most recent 16,384 prompt tokens. After a full match it can use an eight-token lookup until a copy is rejected. The target checks every candidate and supplies the correction or bonus token. Badger commits only the verified prefix and rebuilds the draft tail from the target states. Copy history and draft state are request-local. The decoder keeps verification at eight rows or fewer because wider copies slowed the repeated-card trial.

Fast with compact tool requests and a budget of at least 64 GB reserves another 4 GiB for prompt checkpoints at 512, 4,096, 8,192 and 20,480 tokens with the default batch size. Badger restores the longest exact match that leaves a suffix for computing logits. A change near the beginning can still force a full prefill. Only prompt states are retained. A trial reusing generated states changed a Python continuation and was discarded.

### Native verification measurements

The verifier shares input and output projections across a block, selects sparse attention blocks in pairs and preserves each row’s causal limit. The reference and optimized paths produced identical hidden states and next-step logits after rollback across 42 checks with widths three through eight near the sparse attention boundary.

In one 512-token comparison with approximately 21,000 input tokens, Python went from 63.2 to 71.3 decode tokens/s and HTML from 86.0 to 96.3. Both outputs matched token for token. On a separate 512-token Python copy task, prompt lookup reduced cycles from 131 to 84, improving decode from 136.7 to 157.8 tokens/s. On a new Python implementation it found no prompt copies and measured 113.4 versus 114.3 tokens/s. These are short local measurements. They exclude time to first token and do not measure end-to-end editor performance.

In a separate draft vocabulary comparison, the full, reduced, reduced and full runs each produced 256 tokens with 20,992 cached prompt tokens. The two-run mean for HTML rose from 92.3 to 96.3 tokens/s and Python from 62.3 to 65.3. The outputs matched for each prompt. Before the change, a synchronized Python profile measured 26.8 ms per cycle in the target layers, about 82% of the four measured stages. The profile excludes other overhead. These measurements do not establish a new subscription benchmark.

## VS Code

```sh
./badger serve qwen4-35b-q4 --preset fast --vscode
```

Select **qwen4-35b-q4 (Badger)** in a fresh Agent chat. Compact prompting is on by default and thinking is off. Optional reasoning levels are `low`, `high` and `xhigh`. If the [model manager](vscode.md#automatic-model-switching) owns the port, register with `./badger vscode qwen4-35b-q4`, put the launch flags in the profile's manager settings and restart the idle manager.

For a separate fast profile in the same Badger group, register the same checkpoint on another port with a new alias, for example `qwen4-35b-q4-fast`. With the draft installed, merge the following entry into `~/.config/badger-inference/manager.json` and restart the idle manager. Use `fast` instead of `fastest` to select the embedded MTP head.

```json
{
  "qwen4-35b-q4-fast": {"args": ["--preset", "fastest", "--compact-agent"]}
}
```

## Matched streaming measurements

On January 1, 2027, a 40-core M5 Max with 128 GiB on AC ran each server separately against the same oQ4e checkpoint. Each server received one 64-token warm-up and one request per table row in order. The same HTTP client used streaming Chat Completions, temperature zero, thinking off and no tools. All four requests per server produced 512 tokens. Decode speed is 511 divided by seconds between the first and last visible content chunks. Badger Fast used a direct local port, Fastest used the local manager, and standalone Splash 1.9.3 used automatic verification. Both DFlash2 runs used the same pinned draft weights.

| Prompt | Input tokens | Badger Fast MTP | Badger Fastest DFlash2 | Standalone Splash DFlash2 |
|---|---:|---:|---:|---:|
| HTML | 46 | 141.2 tok/s | 169.7 tok/s | 417.4 tok/s |
| Python | 46 | 122.8 tok/s | 170.5 tok/s | 461.4 tok/s |
| HTML with long prefix | 21,046 | 122.2 tok/s | 141.9 tok/s | 429.3 tok/s |
| Python with shared long prefix | 21,046 | 108.9 tok/s | 147.0 tok/s | 407.4 tok/s |

The prompts were `Write HTML for a weather dashboard with 14 daily forecast cards. Use inline SVG icons. Output code only.` and `Write a Python library implementing a binary search tree with insertion, deletion and iteration, with tests. Output code only.` The long inputs prepend 10,500 repetitions of `sample text` each followed by one space. The two Badger modes produced the same text hashes on each prompt. The other engine's outputs differed. These synthetic decode trials do not measure code quality or completion of the VS Code subscription task.

On the cold long prefix, first content took 8.824 s with Badger Fastest and 2.296 s with standalone Splash. Reusing the long prefix took 0.094 s with Badger (20,992 tokens cached) and 0.537 s with Splash (16,384 cached). Prefix reuse affects first-token latency. The remaining decode gap is mainly time per verification cycle.

| Implementation | Tokens per cycle | Cycle duration |
|---|---:|---:|
| Badger Fast | 3.34–3.84 | 26.8–31.7 ms |
| Badger Fastest | 5.49–5.74 | 32.2–39.1 ms |
| Standalone Splash | 5.7–6.3 | ~13.7–14.4 ms |

Badger's timings use the server's cycle counts and decode durations. The standalone estimates use rounded server rates. The reference engine uses [adaptive tree verification](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/model/VerifyBudget.cpp), [grouped expert dispatches](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/ops/MoE.cpp) and a [Metal command graph for Qwen4](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/model/Qwen4ExpTarget.cpp). Its [published benchmark](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/docs/performance.md) uses different weights, prompts and hardware.

An isolated eight-row target probe took 32.8 ms. Bypassing stream mixing reduced it to 21.7 ms, bypassing feed-forward layers to 22.9 ms and bypassing recurrent layers to 26.1 ms. These diagnostic runs changed the computation. The differences overlap and cannot be added. They motivated the specialized Q8 projections. A broader Q8 variant changed two long continuations and was discarded. The retained path matched the reference hidden states and next-step logits after rollback on 49 random-input checks at widths two through eight around sparse attention activation.

On a separate 256-token interval-tree request with a 2,236-token prompt, Badger Fastest produced 112.1 tok/s without a prediction, 222.1 with the prior output as a hint and 184.9 with an intentionally corrupted span. Both hinted runs reused 2,048 prompt tokens and matched the original text hash. The verifier accepted 223 of 223 tested candidates on the exact hint and 210 of 217 on the corrupted one. Prediction speed depends on how much text survives the edit.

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
