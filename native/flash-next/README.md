# Qwen3.8 Flash Next on Badger

This adapter targets the full Jundot Qwen3.8-Flash-Next-oQ4e-mtp checkpoint on Apple Silicon. It supports text chat, client-provided functions, one active request, greedy sampling and optional multi-token prediction (MTP). It disables thinking. Vision, sampling controls, paged experts and the pruned or repacked variants are outside this adapter.

## Run from the repository root

The installed binary is ready to use. For a clean checkout, install Xcode and the standard Badger dependencies and run `./native/flash-next/build`. It resolves the pinned Swift packages and patches a private checkout under `native/.build-flash-next`. The Coder and DFlash workers have separate builds.

Create the profile once, skipping this step if `./badger list` already shows the alias.

```sh
./badger auto-add "$HOME/.omlx/models/Jundot/Qwen3.8-Flash-Next-oQ4e-mtp" --alias flash-next --ram-gb 100
```

Stop other large model workers before loading. Keep the checkpoint in place while running.

```sh
./badger plan flash-next
./badger verify flash-next
./badger serve flash-next --mtp-depth 4 --vscode
```

Select **flash-next (Badger)** in a new VS Code chat. Reload the window if the profile is missing. Use `./badger status flash-next` in a second terminal. Stop with Ctrl-C. To remove the VS Code registration use `./badger vscode flash-next --remove`.

For a one-shot run with the server stopped, use `./badger run flash-next "Write a Swift stack" --tokens 256 --mtp-depth 4`. Depth zero uses greedy target decoding, one uses the library's single draft step and two through six enable Badger block verification.

## Experimental fast verification

The normal launch keeps ten experts and requires every accepted proposal to match the target's top token. A packed projection lets the recurrent Metal kernel read QKV and the three gates from one buffer during short verification blocks. This optimization runs in both modes. It leaves the original checkpoint files alone.

For a speed and quality tradeoff, stop the current worker and run the following from the repository root.

```sh
BADGER_FLASH_FAST=1 BADGER_DRAFT_HEAD=shortlist BADGER_PROFILE=1 ./badger serve flash-next --mtp-depth 4 --vscode
```

The alias and port stay the same. Choose **flash-next (Badger)** in a new VS Code chat. The startup log says `Approximate Flash Next verification enabled`. To restore strict verification, stop the worker and restart without `BADGER_FLASH_FAST`.

* The optional mode uses the five highest-scoring routed experts out of the usual ten and renormalizes their weights during block verification. The shared expert remains active. Prompt processing and the MTP head keep their original routing.
* A proposed ordinary token can win if the five-expert target scores it within 1.5 logits of the top choice. This is roughly 22% or more of the top token's probability. The final bonus token always comes from the target. A mismatch involving a control token or a client stop ID always uses the target choice. The `relaxed` counter records accepted mismatches. Reducing the expert count can also change the target's own choices.
* This option can alter code, tool arguments and answers even with temperature zero. Use the default for fidelity checks. Review generated code and run its tests. The option requires grouped experts. Use MTP depth four to reproduce the measurements. Depths zero and one do not use the block verifier.
* `bench.py` reports the median, pooled rate and number of streams at or above 150 tokens/s. The pooled rate divides all visible tokens after the initial chunk by total time from first to last chunk. It excludes prompt processing and tool execution. See [measured results](RESULTS.md) for the separate VS Code test.

## Verification controls

The Metal expert kernel loads an eight-element input and its sum once for two shared-expert rows. Sparse attention walks contiguous positions of one selected KV block at a time, clipping the last partial block without changing attention order. Neither change removes routes or alters the context window.

The worker submits independent GPU work during mapped embedding reads. Set `BADGER_OVERLAP_ROWS=0` before launch to disable the early submission. On snapshot rounds, it also schedules the draft graph before copying committed checkpoint state. Cache trimming still waits for the proposed IDs.

Draft depth is fixed by default. To experiment with a variable depth, launch from the repository root.

```sh
BADGER_ADAPTIVE_MTP=1 BADGER_PROFILE=1 BADGER_DRAFT_HEAD=shortlist ./badger serve flash-next --mtp-depth 4 --vscode
```

Depth starts at the requested maximum. Two consecutive rounds with less than half the proposals accepted reduce the depth by one, down to two. Two successive fully accepted rounds increase it by one, up to the requested limit. A short tail is excluded from learning. The history resets for each request. `Flash depth counts` shows the number of rounds by actual proposed length, including short tails. Depth zero and one bypass this controller. A different width can change floating point reductions and greedy output even with strict verification. This flag is independent of the approximate five-expert mode.

Use the following checks with a saved copy of the preceding patched kernel source and a newly patched checkout. The kernel tests require the local MLX Python environment with Metal. The controller test needs Swift.

```sh
python3 native/flash-next/check_depth.py
python3 native/flash-next/verify_routes.py --kernels "$NEW_KERNELS" --baseline "$OLD_KERNELS"
python3 native/flash-next/verify_attention.py "$OLD_KERNELS" "$NEW_KERNELS"
```

## VS Code context and replies

New Flash Next profiles reserve 28,672 tokens for input and 4,096 for replies. VS Code displays the combined window as **33K**. The Swift worker accepts up to 32,768 tokens in total and up to 8,192 generated tokens. Badger uses the profile's reply limit when a chat request omits both token limits.

Copilot counts its own instructions and tool definitions before contacting Badger. If it reports that these cannot fit, check for an older profile with only 8,192 input tokens. Stop the worker, set `"input": 28672` and `"output": 4096` in the `flash-next` entry of `~/.config/badger-inference/models.json`, then restart with `./badger serve flash-next --mtp-depth 4 --vscode` and start a new chat. Re-registering alone copies the current profile unchanged.

### Agent tools

For an existing installation, restart the server with `--vscode` or run `./badger vscode flash-next` after restarting. Open a **new Agent chat** with **flash-next (Badger)** and keep manual permissions. To receive code in chat, select Ask or request a code block without workspace changes.

VS Code sends available tools with the request. Badger passes their schemas to the checkpoint template, validates the generated function name and arguments, then returns one structured call. VS Code manages approval, execution and results. Badger never runs the proposed command. Check the tool result or file diff before relying on the model's summary.

If literal `<tool_call>` markup appears, check that the server log reports a positive tool count for the Agent request. An older registration can send zero tools. Refresh the registration and start a new chat so that old XML is absent from the history. A request with `tool_choice: "none"` disables calls even when the client lists functions.

## Reuse between Agent requests

With MTP depths 2 through 6 the worker keeps one branch of token IDs and model state in memory. It searches for an exact common prefix, rewinds the attention and indexer caches, restores convolution, recurrent and n-gram state together, then processes the suffix. The MTP head needs the following token as input, so it rewinds one position further and pairs the saved feature row with the actual next token. A repeated prompt can use its saved next prediction directly.

The worker keeps up to 16 intermediate checkpoints plus the end of a shared header, one longer boundary for a nested retry, a point near the end of the prompt, the prompt itself and a rolling checkpoint during generation. It records only accepted target inputs. A changed token excludes every checkpoint beyond that position. If the cache offsets disagree, the worker starts over. Restarting clears all saved state. Requests are serialized and unrelated chats can evict each other.

* `BADGER_PREFIX_CACHE=0` disables cross-request reuse. Use this when comparing cold prompts or when prompt state should be released between requests.
* `BADGER_PREFILL_STEP=2048` sets the maximum target prefill chunk. Accepted values range from 512 to 2048. The draft still uses up to 512 tokens. Different chunk boundaries can change floating-point rounding and occasionally the greedy continuation.
* `BADGER_PARALLEL_ROWS=0` restores serial gathers for the mapped embedding table. Large prefill chunks use up to 64 independent token ranges. For verification blocks of two to eight positions, each token uses four disjoint ranges of hash heads so several mapped pages can be read concurrently. This scheduling change preserves the original row addresses and packed values.
* `BADGER_PROFILE=1` adds target prefill time and MLX allocation statistics. In each `Flash prefix` line, `common` counts matching IDs, `reused` is the restored target position, `fresh` is the suffix length and `draft` is the restored MTP position. The Python expert-cache counter measures a different operation.

To test on the full checkpoint, stop the server and unload any other large model. Run this from the repository root using Badger's Python environment.

```sh
BADGER_DRAFT_HEAD=shortlist BADGER_PROFILE=1 python3 native/flash-next/check_prefix.py \
  "$HOME/.omlx/models/Jundot/Qwen3.8-Flash-Next-oQ4e-mtp" --long
```

## Architecture

* Badger validates the 48-layer qwen4_exp text model, 512 experts, ten routes per token, embedded MTP head, and 128 PLE shards. The Python service handles local HTTP, tokenization and lifecycle. A persistent Swift worker runs the forward passes using MLX Swift and Metal.
* The checkpoint occupies about 107.7 GB. The worker maps the original 32.0 GB per-layer embedding (PLE) table. It computes two- and three-token indices and reads 16 selected compressed rows per token. macOS can retain touched pages. The 100 GB setting governs startup admission, with runtime headroom. It is not a hard RSS limit. Only auto mode is supported.
* The packed routed weights stay Q4 and shared projections stay Q8. Floating BF16 parameters are converted to FP16 in memory. The fused Metal kernels cover ten routed experts plus the shared expert and reuse Q8 projection rows across the verification block. Numerical differences can change greedy output versus oMLX. Check quality separately from speed.
* The draft head consumes accepted tokens and shifted hidden streams. By default, verification compares proposed tokens with target argmax in order, emits the matching prefix and first correction, and trims speculative attention entries. Recurrence and PLE history are restored from the checkpoint at the accepted position. At depths two through six, compatible requests share a bounded prefix cache. The worker logs proposal acceptance and wall time for draft and verification in seconds.
* `./badger verify` compares expert loading with the Python MLX reference. It does not check the custom Metal math. Use the integration checks and review generated text as well.

## Verification scheduling

During multi-token verification, Badger submits the current hidden state to MLX every four decoder layers. Metal can start the earlier layers while Swift builds later ones. The draft depth controls the number of proposed tokens independently.

Set `BADGER_VERIFY_STRIDE` when starting the server to change the group size. Values from 1 through 48 specify a layer count. Use 0 to defer evaluation to the final logits read. The field applies to this worker only. For a baseline run, stop the active server and use the command below.

```sh
BADGER_VERIFY_STRIDE=0 ./badger serve flash-next --mtp-depth 4
```

Restart without the variable to restore the default. The server log shows the selected stride. Compare the same prompts with matching depth, buffer settings and power conditions.

## Grouped expert execution

The default is `BADGER_EXPERTS=grouped`. With fast verification off, the router selects ten of 512 experts per position. During short verification blocks the worker places gate and up projection tiles for the same expert near one another. This helps reuse cached weights. Activations go back to their original positions, and the weighted sum still uses score order. The setting leaves the weights, vocabulary and acceptance rule unchanged. Other shapes keep the previous selection path.

Use the commands below for separate launches from the repository root. Stop the previous server before each launch. The first command reproduces the original execution order. The second enables both grouped routing and the experimental draft shortlist. Omit the draft setting to use the original Q8 draft head with grouped routing.

```sh
BADGER_EXPERTS=original BADGER_PROFILE=1 ./badger serve flash-next --mtp-depth 4
BADGER_EXPERTS=grouped BADGER_DRAFT_HEAD=shortlist BADGER_PROFILE=1 ./badger serve flash-next --mtp-depth 4
```

### Check the Metal router

Use Python with MLX and Metal available. The first command extracts the selected Metal code from `flash.patch` and compares its scores, winners and tile order with a CPU reference. The second adds a bitwise comparison of the grouped and original gate and up projections. It needs a patched Swift LM checkout from a source build. Replace the path with that checkout. Both checks use synthetic values without loading the model.

```sh
python3 native/flash-next/verify_routes.py
python3 native/flash-next/verify_routes.py --kernels /path/to/mlx-swift-lm/Libraries/MLXLMCommon/Models/Qwen4ExpKernels.swift
```

## Profiling the worker

Use one server at a time. The default draft head reads the original Q8 rows. Add `BADGER_PROFILE=1` to get a per-request breakdown on stderr for MTP depths two through six.

```sh
BADGER_PROFILE=1 ./badger serve flash-next --mtp-depth 4 2>flash-profile.log
```

Run the benchmark below from another terminal. Then aggregate the nine measured requests, excluding the short warmup.

```sh
python3 native/flash-next/summarize.py flash-profile.log --min-tokens 380
```

Omit the filter to include shorter requests, including VS Code chats. Keep separate logs for each engine setting. The server log can contain request metadata. The summary reads only the profile lines. The worker measures wall time after the first token. Draft includes prediction, materializing guesses and trimming provisional draft entries. Verify includes the target forward pass and waiting for the predicted IDs. Other time includes acceptance, cache updates, streaming IDs and loop bookkeeping. A GPU kernel trace is a separate measurement. A histogram bin at index 0 means no guesses were accepted. The last block can propose and validate tokens past the response limit. The throughput numerator includes only tokens actually emitted after the first. The HTTP benchmark measures visible text and can differ slightly.

### Experimental draft shortlist

Start the server with the following setting to try it. Stop the current worker first.

```sh
BADGER_DRAFT_HEAD=shortlist BADGER_PROFILE=1 ./badger serve flash-next --mtp-depth 4 2>flash-shortlist.log
```

On first use the draft worker builds a Q4 copy of the common 65,536 output rows in memory, about 105 MB at group size 32. It selects one candidate per interleaved group of 256 IDs, rescores the 256 candidates with the original Q8 rows and also considers the special tokens. The target still verifies every position over the full vocabulary. The shortlisting pass can miss the usual draft winner. Check accepted lengths as well as draft time. The checkpoint files are unchanged. Restart with `BADGER_DRAFT_HEAD=original` or omit that setting to disable the experiment.

## Reproduce the streaming benchmark

See [measured results](RESULTS.md). The installed worker uses 16 operations and 128 MB as the MLX command-buffer thresholds for Flash Next. The Coder worker keeps its existing settings. The verification kernel shares affine Q8 weights across three to seven rows of a short sequence for supported shapes. Other shapes use MLX.


Use the Badger Python environment with tokenizers available. With the server running, execute the following in a second terminal.

```sh
python3 native/flash-next/bench.py flash-results 3
python3 native/flash-next/smoke.py
```

On a bundled oMLX install, use the Python environment selected in the root badger script. The benchmark writes flash-results.json including generated text. It uses the local profile port and key, an arithmetic warmup and three rounds of HTML todo, Swift LRU and Python CSV. Each request has a 384-token cap. Visible throughput counts retokenized output after the first chunk over the first-to-last visible interval. End-to-end time includes prompt handling and the final stream marker. These are local API tests without editor context or tools. The cap can truncate code.
