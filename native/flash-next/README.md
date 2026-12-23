# Qwen3.8 Flash Next on Badger

This adapter targets the full Jundot Qwen3.8-Flash-Next-oQ4e-mtp checkpoint on Apple Silicon. It supports text chat, one active request, greedy sampling and optional multi-token prediction (MTP). It disables thinking. Vision, tool calls, sampling controls, paged experts and the pruned or repacked variants are outside this adapter.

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

Select **flash-next (Badger)** in VS Code Chat with Ask mode. Reload the VS Code window if the profile is missing. Use `./badger status flash-next` in a second terminal. Stop with Ctrl-C. To remove the VS Code registration use `./badger vscode flash-next --remove`.

For a one-shot run with the server stopped, use `./badger run flash-next "Write a Swift stack" --tokens 256 --mtp-depth 4`. Depth zero uses greedy target decoding, one uses the library's single draft step and two through six enable Badger block verification. The profile defaults to 8,192 input and 2,048 output tokens. The adapter limits the combined sequence to 32,768 tokens and the output to 8,192. Only the shorter contexts described in the measurements have been exercised.

## Architecture

* Badger validates the 48-layer qwen4_exp text model, 512 experts, ten routes per token, embedded MTP head, and 128 PLE shards. The Python service handles local HTTP, tokenization and lifecycle. A persistent Swift worker runs the forward passes using MLX Swift and Metal.
* The checkpoint occupies about 107.7 GB. The worker maps the original 32.0 GB per-layer embedding (PLE) table. It computes two- and three-token indices and reads 16 selected compressed rows per token. macOS can retain touched pages. The 100 GB setting governs startup admission, with runtime headroom. It is not a hard RSS limit. Only auto mode is supported.
* The packed routed weights stay Q4 and shared projections stay Q8. Floating BF16 parameters are converted to FP16 in memory. The fused Metal kernels cover ten routed experts plus the shared expert and reuse Q8 projection rows across the verification block. Numerical differences can change greedy output versus oMLX. Check quality separately from speed.
* The draft head consumes accepted tokens and shifted hidden streams. Target verification compares proposed tokens with target argmax in order, emits the matching prefix and first correction, and trims speculative attention entries. Recurrence and PLE history are restored from the checkpoint at the accepted position. Each request gets fresh caches. The worker logs proposal acceptance and wall time for draft and verification in seconds.
* `./badger verify` compares expert loading with the Python MLX reference. It does not check the custom Metal math. Use the integration checks and review generated text as well.

## Reproduce the streaming benchmark

See [measured results](RESULTS.md). The installed worker uses 16 operations and 128 MB as the MLX command-buffer thresholds for Flash Next. The Coder worker keeps its existing settings. The verification kernel shares affine Q8 weights across three to seven rows of a short sequence for supported shapes. Other shapes use MLX.


Use the Badger Python environment with tokenizers available. With the server running, execute the following in a second terminal.

```sh
python3 native/flash-next/bench.py flash-results 3
python3 native/flash-next/smoke.py
```

On a bundled oMLX install, use the Python environment selected in the root badger script. The benchmark writes flash-results.json including generated text. It uses the local profile port and key, an arithmetic warmup and three rounds of HTML todo, Swift LRU and Python CSV. Each request has a 384-token cap. Visible throughput counts retokenized output after the first chunk over the first-to-last visible interval. End-to-end time includes prompt handling and the final stream marker. These are local API tests without editor context or tools. The cap can truncate code.
