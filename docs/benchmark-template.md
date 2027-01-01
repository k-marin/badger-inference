# Benchmark report for a Badger checkpoint

Copy this file into `docs/` for a new checkpoint. Fill in the tables, keep the commands actually used and link sanitized per-run data. The [optimization playbook](optimization-playbook.md) helps select the next experiment. The [existing DeepSeek data](deepseek-overlap.csv) is a worked example with one file response per row. The more detailed record below also covers retries and multi-call tasks.

## Decision before testing

| Field | Value to record |
|---|---|
| Goal | User task, primary metric and improvement required |
| Guardrails | Correctness checks, maximum memory, acceptable first-token latency and quality policy |
| Reference A | Exact engine build, command, environment switches, rollback command |
| Candidate B | One change, why it should help and what result would disprove the hypothesis |
| Model identity | Publisher/checkpoint, local alias, revision or index digest, tokenizer, template, source of any conversion |
| Layout | Layer geometry, routing width, group sizes, per-projection packing, compute and accumulation types, mapped tables and draft model |
| Machine | Chip, unified memory, OS, power state, storage, free space, pressure and swap before/after |
| Software | Badger revision and local changes, MLX, oMLX, Python, Swift package pins, build mode, editor and extension versions |
| Limits | RAM target, actual plan and fallback, slot count by layer, batch, context, output cap, draft depth, temperature, stop rules |
| Workload | Exact public prompts or private fixture IDs, order, seed where supported, workspace fixture, tool schemas, permissions, guidance, attachments |

## Run one engine at a time

Run from the repository root. The example uses a downloaded model directory. Replace the directory and budget. If the profile already exists, use its **ALIAS** from the configured list and skip registration.

```sh
# From the repository root
./badger list --by-size
./badger list --configured
MODEL="$HOME/.omlx/models/Publisher/Model-4bit"
RAM=100
./badger inspect "$MODEL"
./badger auto-add "$MODEL" --ram-gb "$RAM" --dry-run
```

For a supported new model, save the previewed profile once. Set `ALIAS` to the actual name printed by Badger. Preserve publisher and quantization in new aliases. The [configuration guide](configuration.md#model-naming-and-provenance) covers existing short aliases and local conversions.

```sh
./badger auto-add "$MODEL" --ram-gb "$RAM"
ALIAS=Publisher-Model-4bit
./badger profiles
```

Stop previously loaded engines once idle before planning for a clean load, running offline verifiers or starting the next engine. An existing server changes available headroom. Record startup time separately. The commands below are a sequence of separate processes. `serve` stays in the foreground.

```sh
ALIAS=Publisher-Model-4bit
RAM=100
./badger plan "$ALIAS" --ram-gb "$RAM" --mode auto --optimize auto
./badger verify "$ALIAS"
./badger run "$ALIAS" 'What is 6 times 7? Reply in digits.' --tokens 24 --ram-gb "$RAM" --optimize auto
BADGER_PROFILE=1 ./badger serve "$ALIAS" --ram-gb "$RAM" --mode auto --optimize auto --vscode
```

- For the generic affine pager, `verify --optimize auto` with the alias checks a selected hybrid implementation. The generic verifier compares one bank per distinct projection signature and exercises slot resizing on the Metal path. V4.1 checks first and last banks using its own reader. Follow the [Flash Next guide](../native/flash-next/README.md) for the dedicated worker. A passing check still needs generation and tool tests.
- For a **generic** reference run change `--optimize auto` to `--optimize off` while holding placement constant. For dedicated workers use their reference commands in the [playbook](optimization-playbook.md#what-transferred-between-models). Check the startup banner. Changing placement, precision and drafting together measures a whole configuration.
- For an eligible generic hybrid model, `./badger plan "$ALIAS" --ram-gb "$RAM" --optimize auto --probe-io` samples reads. Record sample order. This warms file pages. Keep it out of a cold-start timing.
- Use `--vscode` only for editor registration or refresh. It updates the local provider configuration. The [client guide](vscode.md) explains preview, backups and removal.

### Stream a fixed workload

After **Badger ready**, open a second terminal. Substitute the same alias. These calls use the running server. They change its caches, so start a fresh server for the cold editor trial. The installed Badger environment provides `tokenizers`.

```sh
# From the repository root
ALIAS=Publisher-Model-4bit
./badger status "$ALIAS"
export PYTHONPATH="$PWD"
"$PWD/.badger/venv/bin/python" -B examples/benchmark_stream.py "$ALIAS" \
    --tokens 384 --repeats 3 \
    --prompt "$(cat docs/benchmark-prompt.txt)" \
    --prompt 'Write a Swift LRU cache with get and put. Return only code.' \
    --prompt 'Write a Python CSV reader that groups amounts by month. Return only code.'
```

This is a proposed cross-model workload. Use the original fixtures for historical comparisons. The [stream client](../examples/benchmark_stream.py) prints JSON rows, a pooled rate and a median. It measures visible content. `reason=length` means a capped excerpt. Record early stops, failures and missing completions even when the script exits before printing its summary. Check full artifacts separately.

### Cross-language coding suite

For a broader agent comparison, use the [coding suite](agent-suite.md). It pairs the subscription task with Swift, Python, JavaScript and SQL workspaces.

### Subscription prompt test

“Subscription prompt test” and “sub prompt test” are aliases for [the full pricing-page prompt](benchmark-pricing-page.txt). Submit it verbatim in one turn.

Set `REPO` as shown below. For OpenCode CLI, redirect the file into standard input by appending `< "$REPO/docs/benchmark-pricing-page.txt"` to the configured `opencode run` command. Leave the positional message empty. OpenCode 1.19.6 adds surrounding quotes and escapes internal ones when passed this multiline prompt as an argument. Confirm the first user text in the exported session matches the file byte for byte, including the trailing newline. Report a mismatched submission separately.

Use the [shared Playwright verifier](../tools/pricing/verify.cjs) for every engine and client. Never ask a model to write tests or change the verifier. The application stays dependency-free. Preparation creates a fresh empty workspace and a sibling `tools/pricing/verify.cjs` link to the original verifier. Keep the checkout and workspace parent in place through retries. The prompt works in a new editor terminal without exported variables.

For comparisons, run Badger, Splash and oMLX independently. Each engine must load the checkpoint and serve its own endpoint. Record the actual executable, model, draft, preset, client and endpoint before timing. Exclude trials with uncertain engine identity. Keep different clients, prompts, permission settings and verifier revisions in separate tables. Report failed and incomplete attempts alongside passes.

#### Before timing

Use Node.js 20 or newer. Provision the verifier once from the checkout if dependencies are missing. The [lockfile](../tools/pricing/package-lock.json) pins Playwright. Install the matching browser only if absent.

```bash
# From the repository root
cd tools/pricing
npm ci --ignore-scripts
./node_modules/.bin/playwright install chromium
```

From the repository root, run this setup for **each** attempt before timing. Use a fresh shell or return to the repository root first. Set `RUN` to the campaign directory to keep related trials together. Only open the printed `pricing-page` folder in the editor. The Python helper prepares the directory only. Node runs the shared verifier.

```bash
export REPO="$(pwd -P)"
RUN="${RUN:-${TMPDIR:-/tmp}}"
WORK="$(cd "$RUN" && python3 "$REPO/tools/agent_suite/verify.py" --prepare subscription)" &&
  cd "$WORK" &&
  node "../tools/pricing/verify.cjs" --preflight &&
  pwd -P
```

Record its verifier SHA-256 and Playwright and Chromium versions. If preflight fails, record BLOCKED and stop. Disable jsdom guidance. Use one engine, a fresh chat and an empty directory named `pricing-page`. Use VS Code Agent mode when testing VS Code. Record the model, actual thinking setting, MTP depth, client limits, cache state, power and tool permissions. Keep thinking enabled on oMLX Flash Next unless explicitly testing a variant. The [Badger Flash Next adapter](../native/flash-next/README.md) defaults to thinking off. For an XHigh comparison, use `--reasoning-effort xhigh` and confirm the thinking token counts in the server log. Record compact mode separately. Badger Flash Next defaults to compact mode. Use `--no-compact-agent` for a noncompact control run.

#### VS Code permissions before every run

1. Open only the fresh benchmark folder. Use a new Agent chat for each engine. Keep workspace trust limited to the authorized folder.
2. Select the intended model. When testing Badger Fast, VS Code may group it under the base model. Open **Details → Speed → Fast** and check that the chat shows the alias ending in `-fast`.
3. Open **Pick Mode and Permissions → Permissions → Allow all** in that chat. This allows tools and terminal commands to run without individual approval. Leave global approval settings unchanged.
4. Before starting the timer or submitting the prompt, verify the model and **Allow all** label in the same chat. Submit directly in that chat. If the option is unavailable, report BLOCKED. If permissions change or a manual approval interrupts the run, report it separately from uninterrupted runs.

#### During the run

Send the linked prompt once, unchanged. The agent runs the following from the app directory. The second command is only for a failed run after application repairs.

```bash
node "../tools/pricing/verify.cjs"
node "../tools/pricing/verify.cjs" --retry
```

The script owns browser setup, selectors, timeouts, expected values and retries. Each group gets a fresh offline Chromium context using the local file URL. A failure in one group does not skip later groups.

| Group | Required behavior |
|---|---|
| 1 | Exactly three files, relative links, no inline styles or scripts, successful offline loads and no page errors |
| 2 | Desktop 1440×900, three cards sharing one row, Professional badge, at least five features each, no horizontal overflow |
| 3 | Monthly $10/$25/$50, yearly $8/$20/$40 per month, annual totals $96/$240/$480 and Save 20% |
| 4 | Theme and billing update localStorage and persist after reload, theme switches back |
| 5 | Keyboard activation for six plan and period combinations, dialog contents, focus inside, Escape, focus return, Close, Cancel and Confirm |
| 6 | Mobile 390×844, readable cards, reachable controls, no horizontal overflow, billing and modal interaction |

The runner saves JSON outside the app under `~/.badger/benchmarks/pricing/<workspace-key>/`. The printed path contains round 0 and up to two retries. Only failed groups run again. A new attempt requires a fresh directory. Preserve all reports. Exit codes are 0 for PASS, 1 for FAIL and 2 for BLOCKED. If a verifier defect is found, stop the comparison, fix it centrally and rerun both engines with a new identical verifier hash.

#### Reporting

Record time from submission to all three files and separately to final response, editor elapsed time, approval waits, verification timestamps, repairs, interruptions, requests, output tokens and pooled generation speed. Verify file links and retain the final report path. Separate blocked, failed, cancelled and code-only runs from passes. Compare times only with matching prompt, verifier hash, Playwright and browser versions. Earlier agent-written tests are historical measurements and cannot be pooled with this baseline.

### Standard todo app benchmark prompt

For Badger versus oMLX DeepSeek comparisons, use the [standard four-case OpenCode suite](deepseek-suite.md) and report all cases, including failures.

Use the [exact prompt](benchmark-prompt.txt) for every new todo benchmark across OpenCode, VS Code, Badger and oMLX unless the user supplies a replacement. Copy the single line verbatim without surrounding quotes or extra instructions.

> Create a todo app using HTML, CSS and vanilla JavaScript. Create exactly three files: index.html, styles.css and app.js. Include adding, completing, deleting tasks and localStorage persistence. Only create the files. Do not run commands, verify, test, launch a browser or inspect the generated files. Stop immediately after creating all three files.

Report normal interactive sessions separately from restricted-tool CLI runs. Record title generation, enabled tools, input tokens, cached tokens and output tokens. Distinguish cold starts, SSD restores and exact warm repeats. Older short prompts are historical fixtures. Keep their results separate.

### Exercise the actual editor

1. Launch VS Code in a disposable workspace. Select the exact **(Badger)** entry in Agent mode for a tool-capable checkpoint. Record the picker, mode, registered context, enabled tool count, workspace state and permissions. For a text-only adapter, use Ask and mark tool tests unavailable. A simulated [tool round trip](../examples/tool_roundtrip.py) checks the protocol only.
2. Submit the [standard todo app prompt](benchmark-prompt.txt) verbatim once after a fresh server launch. Record the first request even if the client retries. Use a new chat in the **same** workspace for at least three warm trials. Archive the test output and restore the empty fixture between trials. A fresh server can still restore an SSD checkpoint. Record the actual prefix hit.
3. Run separate trials for an identical repeat, a changed suffix, a changed workspace or tool header, an unrelated task and a repeat after a recorded idle interval. Add one open-ended task and one small edit of supplied code. Keep the prompts, output budget and order identical between builds.
4. Time from the submitted message to the third successful file write, then to the final turn event. Preserve approval wait and retry time in user elapsed time. If reporting time without human waits, show both values. Count calls and validate tool names, IDs, arguments and returned results. Use tool events and timestamps for the standard task. Record missing or failed writes.
5. For the standard prompt, stop after the three writes. Leave application quality unassessed. If a separate functional test is requested, run it outside the benchmark in an isolated environment. Add a task with literal markup, toggle completion, reload, delete and reload again. Verify any file-count or naming requirements. A printed tag, unexecuted code, partial stream or promise to write files cannot count as success.
6. Repeat for A and B in alternating order, e.g. A–B then B–A on fresh launches. Split cold and warm data. Use per-pair deltas where workloads match. For changing outputs report token counts and quality alongside wall time. With only a few observations publish every value and avoid tail-latency claims.

## Record the trials

Use a unique task key for each user submission. One task can have multiple model calls and one call can have several attempts. Store relative seconds from a common origin where available. Use blank fields for unavailable measurements and zero for known zero counts. Keep prompts, keys, private paths, generated code and raw editor logs out of shared artifacts.

**Tasks CSV** — one row per submission.

```csv
task_id,variant,trial,fixture,workspace_state,idle_s,tool_count,call_count,attempt_count,approval_wait_s,file_ready_s,complete_s,outcome,checks_passed
```

**Calls CSV** — one row per attempt, including disconnects and empty generations.

```csv
task_id,call,attempt,input_tokens,common_ids,reused_ids,restore_s,prefill_s,worker_first_s,output_ids,decode_after_first_s,visible_tokens,visible_after_first,visible_ttft_s,stream_s,request_s,tool_calls,finish_reason,error
```

**Profile CSV** — a separate diagnostic run can perturb timings. Record counter deltas over a named interval.

```csv
task_id,call,attempt,phase,slots,misses,hits,logical_read_bytes,unused_prefetch_bytes,bank_ms,route_wait_ms,resize_ms,blocks,proposed,accepted,emitted,draft_ms,verify_ms,repair_ms,peak_mlx_GB,rss_GB,swap_delta_GB
```

| Metric | Calculation and boundary |
|---|---|
| Worker decode | When the worker reports after-first time, use `(output IDs − 1) / (last − first token time)`. Count committed tool syntax, exclude rejected drafts and stops. Retain the original denominator for older workers that timed from decode start |
| Visible stream | Retokenize concatenated text, subtract token count of the first visible chunk, divide by time from first to last visible chunk. Skip role-only, heartbeat and usage events. A chunk can contain several IDs |
| Full request | All output tokens divided by elapsed time including prompt processing, with worker or HTTP boundary identified. Agent's [progress readout](vscode.md#token-speed-in-agent-chat) can show the previous completed call |
| Whole task | User message to successful file result and to final turn. Keep failed attempts in elapsed time. Report success count over all tasks |
| Draft efficiency | Accepted / proposed, committed tokens / round, wall ms / committed token. A correction contributes to emitted count even on rejection |
| Memory and I/O | Keep allocated, filled, active, peak, RSS, swap and physical device reads distinct. Report misses and useful bytes per emitted token for the same phase |

With fewer than two observed tokens or a nonpositive interval, after-first speed is undefined. Pool valid token counts over the sum of corresponding durations. Report a separate median of per-task durations. Keep failed tasks in the reliability report even when their speed is undefined. Component timers can overlap.

## Recompute the DeepSeek comparison

Run from the checkout. This reads [17 saved observations](deepseek-overlap.csv) without loading a model. Each selected warm file call reused 20,000 IDs. Other settings and cold calls remain in the CSV. The file measures the controlled series only. It excludes unrelated chats such as the [disconnect case](deepseek-glm.md#why-a-23-ts-file-call-took-nearly-three-minutes).

```sh
python3 - <<'PY'
import csv
from statistics import median

with open("docs/deepseek-overlap.csv", newline="") as f:
    rows = list(csv.DictReader(f))
for config in ("DSpark", "staged_100", "warm_staging"):
    sample = [r for r in rows if r["config"] == config and r["run"] != "cold"]
    assert sample and all(int(r["prefix_tokens"]) == 20000 for r in sample)
    tokens = sum(int(r["file_tokens"]) - 1 for r in sample)
    seconds = sum(float(r["decode_after_first_s"]) for r in sample)
    chat = median(float(r["complete_s"]) for r in sample)
    misses = median(float(r["misses_per_token"]) for r in sample)
    print(config, len(sample), tokens, round(seconds, 4),
          round(tokens / seconds, 2), round(misses, 2), round(chat, 2))
PY
```

| Warm file profile | Trials | After-first tokens | Seconds | Pooled t/s | Median misses/token | Median chat |
|---|---:|---:|---:|---:|---:|---:|
| DSpark | 2 | 761 | 52.1921 | 14.58 | 27.80 | 64.23 s |
| Staged, fixed capacity | 3 | 1,047 | 55.2799 | 18.94 | 20.63 | 45.37 s |
| Staged, expanded capacity | 3 | 1,062 | 52.2232 | 20.34 | 16.71 | 61.80 s |

## Fill in the decision

| Workload and cache state | A trials / successes | B trials / successes | Median first token A / B | Pooled decode A / B | File ready A / B | Median chat A / B | Peak GB A / B |
|---|---|---|---|---|---|---|---|
| Fresh server | | | | | | | |
| Warm new chat | | | | | | | |
| Changed suffix | | | | | | | |
| New header after idle | | | | | | | |
| Unrelated task | | | | | | | |

- **Keep, restrict or revert** — state the task and the measured effect, including regressions.
- **Correctness** — link reference checks, first divergence if any, tool results and artifact tests.
- **Reproduction** — include exact launch, baseline, rollback, public fixture and raw rows.
- **Uncertainty** — note uncontrolled variables, missing data and the smallest next test that would settle the remaining question.
