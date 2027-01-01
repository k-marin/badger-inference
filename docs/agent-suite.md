# Cross-language coding benchmark

Use **coding suite** or **broad benchmark** for this five-case comparison. A subscription prompt test still means just the [original subscription scenario](benchmark-template.md#subscription-prompt-test). The [DeepSeek OpenCode suite](deepseek-suite.md) measures a different workload and keeps its own scores.

| ID and exact user message | Starting point | What the verifier checks |
|---|---|---|
| [subscription](benchmark-pricing-page.txt) | Empty pricing-page folder | Six offline Playwright groups including keyboard, mobile and persistence |
| [swift-cache](agent-cases/swift-cache.txt) | Two Swift files, one editable | Compile with the unchanged caller, LRU order, expiry, renewal, capacity and integer boundaries |
| [python-ledger](agent-cases/python-ledger.txt) | Empty folder, create API and CLI | One-pass input, exact cents, duplicates, dates, malformed records, stdin, CSV files and JSON |
| [js-pool](agent-cases/js-pool.txt) | Broken async JavaScript module | Deferred promises control completion order, slot refill, rejection, late failures and frozen input |
| [sql-retention](agent-cases/sql-retention.txt) | Existing schema, add a query | Five reporting dates on read-only SQLite data with duplicate events, leap day, zero retention and excluded accounts |

No model, prompt or benchmark-specific changes to engine behavior during a campaign. These are user tasks with fixed acceptance checks. Passing does not grade design taste, every edge case or general model quality. Never use the verifier or reference implementations as extra generation context.

## Plan the comparison

Use the same physical Mac on AC power, checkpoint, quantization, editor build, extension, tool inventory, approval mode, thinking setting, client limits and sampling settings. Record actual token caps, draft depth, memory target and cache hits. Use one loaded engine at a time. Keep compact mode fixed. A comparison of configured agents includes their different guidance and tool handling. For a decoder claim, run the [fixed workload](benchmark-template.md#stream-a-fixed-workload) separately.

Use a new campaign directory. The example schedules four pairs per case, 40 chats in total. Alternate the starting engine per case and rotate task order. Choose the number of pairs and timeout before looking at results. Use four pairs for exploration and repeat with more pairs for a stronger claim. Keep cold and warm trials in separate campaigns. Start a fresh server for cold trials and confirm zero reused prompt tokens. If disk reuse cannot be disabled, label the comparison as configured and report the difference.

```sh
# From the repository root
export REPO="$(pwd -P)"
export RUN="$(mktemp -d "${TMPDIR:-/tmp}/campaign.XXXXXX")"
python3 "$REPO/tools/agent_suite/score.py" --template 4 > "$RUN/results.csv"
```

## Run a scheduled row

For subscription, follow the [subscription procedure](benchmark-template.md#subscription-prompt-test) verbatim, including its own preflight and unchanged Playwright verifier. Use `--prepare subscription` for workspace setup only. The pricing prompt runs the original Playwright verifier.

For the other four cases use Python 3.11+, Node.js 20+ and a working Swift compiler. No package downloads are required. The verifier executes model-written code on the local machine. A temporary copy protects the fixture from accidental build artifacts but provides no security isolation. Use a disposable test account or sandbox without credentials or sensitive files for untrusted code.

Set CASE to the row ID. Repeat preflight before timing each row. Keep the checkout in place during the campaign. Preparation links the shared verifier under `../tools/` outside each editable workspace. A fresh parent keeps reports outside the editable workspace.

```sh
CASE=swift-cache
cd "$RUN"
python3 "$REPO/tools/agent_suite/verify.py" --preflight &&
WORK="$(python3 "$REPO/tools/agent_suite/verify.py" --prepare "$CASE")" &&
printf '%s\n' "$WORK" &&
cat "$REPO/docs/agent-cases/$CASE.txt"
```

Open only the printed folder in VS Code. Select the scheduled local model, Agent mode and manual permissions. Submit the complete linked text once, unchanged, in a fresh chat. Do not give hints, fix files yourself or prompt the agent to continue. Allow required file operations and the specified verifier. Preserve the transcript, server logs, preflight versions and hashes, and round JSON outside the workspace. Check matching prompt, suite hash and versions across engines. Inspect final files against the report. Record any unsolicited commands or client interventions. Keep unrelated runs separate.

The shared verifier infers the case from the current folder name. It writes round-0.json into the parent. Exit code 0 means PASS, 1 means FAIL and 2 means BLOCKED. A retry requires changed application files after FAIL, with at most two repairs. A corrected tool call before verification counts toward elapsed time and tool errors, not verifier retries. Missing outputs, early stops and claims of success without a matching passing report count as INCOMPLETE.

## Score and report

Fill the CSV in scheduled order. Keep one row per attempt, including failures. Use a 20-minute timeout per chat unless a different limit was fixed before the run. Count submission through final response including tool execution, repairs and approvals. For a timeout record the full timeout. For a blocked preflight record zero seconds and keep the failure evidence. Use PASS, FAIL, TIMEOUT, INCOMPLETE, BLOCKED or INTERRUPTED. Record permission wait seconds separately, counting overlapping intervals once. Include a path to the supporting report or failure log under evidence. Never replace an incomplete attempt with a later success. Schedule additional runs as new complete pairs.

Record output tokens including failed calls, pooled decode tokens per second, and verifier repair count. Keep time to first token, time to all files, tool errors, prompt reuse and settings in per-run notes. Use the [benchmark template](benchmark-template.md) for details. The scorer checks the row structure and relies on the recorded outcomes. Check the linked evidence before publishing.

```sh
python3 "$REPO/tools/agent_suite/score.py" --score "$RUN/results.csv" > "$RUN/report.md"
```

The primary result is wall time with pass rate alongside. A paired ratio above 1 favors Badger. Case medians include only pairs where both passed. The overall ratio is the geometric mean of the five median paired ratios, giving every case equal weight. It is withheld if any attempt did not pass. Report losses, timeouts, and all-attempt totals even when a median is favorable. Check whether differences persist after subtracting permission waits and across both engine orders. Do not infer statistical confidence from one pair or treat five tasks on one checkpoint as evidence for every model. Name the model, client, settings and workloads in any speed claim.
