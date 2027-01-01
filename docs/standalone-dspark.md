# Standalone DeepSeek V4.1 DSpark

Badger loads `mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp` directly. The checkpoint declares DSpark. No distinct DSpark2 format was identified or tested. The inference process uses the locked Python environment, MLX, MLX-VLM and the optional Badger native row reader. There is no oMLX application, patch, server, settings or API key dependency.

## Run

Use [the pinned installer](configuration.md#runtime). Build the optional parallel reader with Xcode command-line tools. Despite the directory name, this shared C/C++ row reader works independently of the Muse model. Without it, Badger uses synchronous reads. The commands assume a 128 GiB Apple Silicon Mac, fast local SSD and no other loaded engine.

```sh
./install
./native/muse/build
model=mlx-community-DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp
./badger list
```

If the alias is absent, register the checkpoint once. Substitute any local checkpoint directory. The original weights stay in place.

```sh
./badger auto-add "$HOME/.omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp" --ram-gb 100
```

```sh
./badger verify "$model"
./badger plan "$model" --ram-gb 100 --mtp-depth 5
./badger serve "$model" --ram-gb 100 --mtp-depth 5 --optimize auto --vscode
```

If the manager owns the profile port, use its VS Code entry instead of launching a second server. The manager's `deepseek_vscode` preset uses the [editor launcher](../examples/serve_deepseek_vscode.zsh). Explicit manager arguments take precedence. Check its launch budget separately. The manager starts a worker only after an authenticated request.

| Control | Effect |
|---|---|
| `BADGER_MODELS` | Alternate checkpoint library |
| `BADGER_INCLUDE_OMLX=0` | Skip automatic scanning of `~/.omlx/models`. Explicit registrations still work. |
| `--mtp-depth 0` | Greedy baseline without draft weights |
| `--mtp-depth 1` through `5` | Proposal ceiling. Cumulative probability limits actual verification length. |
| `--verify-rows measured` | Adapt width using observed verification costs and acceptance |
| `--optimize auto --lookup 15` | Also verify up to 15 candidate tokens copied from the current input |
| `BADGER_DSPARK_PREFETCH=2` | Opt into up to two predictive reads per eligible next layer. Default 0. |
| `BADGER_DEEPSEEK_NOCACHE=0` | Allow file caching on expert shards for comparison |
| `BADGER_PROFILE=1` | Print first-token latency, decode rate, draft acceptance and read counters |

## Memory and execution

The 511.91 GB checkpoint includes 202.76 GB of Engram tables. At a 100 GB decimal process target, this checkpoint admitted 84 expert slots per layer across 40 layers, about 63 GB for routed weights. The plan accounts separately for the 12.32 GB base estimate, 8.05 GB of draft tensors, headroom and workspace. These are estimates. The base includes vision data omitted in text mode. Actual RSS and macOS file cache vary.

1. [Badger validates the index](../badger_inference/adapters/deepseek_v41.py) and reads the checkpoint's `omlx_deepseek_v41` metadata. That field describes the stored tensor layout.
2. [The loader](../badger_inference/adapters/deepseek_portable.py) reads packed MXFP8 Engram rows by ID. Larger prompt batches group routed rows by expert, compute each group and restore token order. The target uses MLX quantized gather operations on Metal.
3. [The drafter](../badger_inference/adapters/deepseek_native.py) strictly loads three stages, binds the target embeddings and output head, and receives verified target features from layers 37, 38 and 39. MLX-VLM's DSpark block API provides the Markov correction. Badger applies greedy selection, a confidence cutoff or the measured scheduler.
4. [Verification](../badger_inference/adapters/deepseek_lookup.py) evaluates the anchor and candidates together on a private copy of the target state. A full match commits the trial. A rejection replays the anchor and matched prefix on the original state. The trial suffix cannot enter the live cache. Only accepted features reach the next draft.
5. [Predictive reads](../badger_inference/adapters/deepseek_bank.py) approximate the next route with the next layer's gate applied to the current activation. Reads land in free Metal-visible slots while the current layer runs. Only the actual route can promote a completed read. Misses release the reservation. Every projection finishes before that bank is overwritten.

This release rebuilds prompt state between requests. A warm repeat below reuses expert residency. Prior oMLX-backed disk prompt snapshots, fused kernels and elastic residency measurements do not describe this implementation.

## Reproduce

Stop other loaded engines first. The microbenchmark loads the model once with the drafter resident for every comparison, including the depth-zero control. It rotates mode order, empties expert slots for the first pass and immediately repeats with the same experts for the warm pass. Both reset KV. OS caches and compiled kernels may persist. It checks token IDs exactly across modes and exits on any difference. Timings exclude model loading. Elapsed ends at the last emitted token. Decode rate excludes the first token and prompt processing.

```sh
.badger/venv/bin/python -m examples.benchmark_standalone_dspark "$model" --ram-gb 100 --warm
.badger/venv/bin/python examples/verify_deepseek_rollback.py "$model" --ram-gb 100
```

The rollback check forks a 125-token prefix, varies rejected suffixes, checks cached arrays and compares next-token predictions across a compression boundary. It covers zero to five accepted proposals. This verifies the cases exercised. Numerical differences on other prompts or devices remain possible.

## Local results

M5 Max, 128 GiB unified memory, 100 GB process target, pinned Python 3.12 environment, native reader. These [18 short trials](standalone-dspark-results.jsonl) cover one empty-bank run and one immediate repeat per mode and task. The counting task stopped at 13 tokens. Python and SQL were capped at 32 tokens. Every mode produced identical token IDs within each task. This checks decoding, not completion of the coding tasks.

| Task | Expert slots at start | Greedy t/s | DSpark t/s | DSpark with prefetch t/s | Greedy elapsed s | DSpark elapsed s |
|---|---|---:|---:|---:|---:|---:|
| count | Empty | 6.04 | 9.96 | 9.49 | 5.623 | 4.35 |
| count | Warm | 13.83 | 37.86 | 32.86 | 1.245 | 0.694 |
| python | Empty | 5.67 | 5.95 | 5.78 | 8.095 | 7.991 |
| python | Warm | 10.2 | 10.9 | 8.75 | 3.704 | 3.62 |
| sql | Empty | 5.39 | 7.51 | 7.23 | 9.407 | 7.576 |
| sql | Warm | 6.33 | 11.53 | 8.97 | 6.192 | 3.976 |

Predictive prefetch reduced decode throughput in all six comparisons. It reserves two slots per layer, sometimes reads unused experts and incurs another gate evaluation. Keep it off by default. The high rate on repeated counting did not carry over to coding. The largest remaining costs to investigate are expert I/O and replay after rejection. In Python, 20 of 33 proposals were accepted and five blocks needed replay. SQL accepted 23 of 24 and replayed one.

An early configuration with unpinned slot arrays and ordinary filesystem caching slowed dramatically on the Python request and was interrupted. The final loader caps its wired memory request at the smaller of the plan and the device recommendation and enables F_NOCACHE on expert shards. The experiment changed both settings together. No individual speedup is attributed to either one.
