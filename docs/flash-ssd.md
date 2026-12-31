# Flash Next predictive SSD reads

The experimental MLX pager supports full Flash Next Q8 and Q4 checkpoints. It runs one request at a time. Keep the default Swift worker for normal use. The trials below reduced reads on the critical path but did not show a speedup.

Build the native reader with `./native/muse/build` if missing and install the [optional Core ML dependencies](qwen-batching.md#experimental-neural-engine-prefill). Stop other model servers before loading this large checkpoint.

```sh
model=mlx-community-Qwen3.8-Flash-Next-oQ8e-mtp
./badger plan "$model" --ane-prefetch 6 --ane-draft
./badger serve "$model" --ane-prefetch 6 --ane-draft
```

Use the same flags with `run` for a single prompt. The existing alias, endpoint and authentication stay the same. `--ram-gb` overrides the profile for this process. Use a zero PLE preload and auto or hybrid mode.

| Option | Behavior |
| --- | --- |
| Omit both flags | Existing Swift worker |
| `--ane-prefetch 0` | MLX paging with demand reads only |
| `--ane-prefetch 4` through `--ane-prefetch 8` | MLX paging with that many layers of lookahead |
| `--ane-draft` | Add an independent local draft, with demand-only paging if lookahead is omitted |

The pager has a fixed per-layer slot limit calculated at startup. It requires at least 64 slots per layer and maps the n-gram embedding table. At 512 slots, a warmed layer may have no missing experts to predict. This path bypasses Swift MTP, prefix reuse, continuous batching and shared-expert ANE prefill. It does not change saved settings.

## Execution

1. The GPU runs the target model. Each layer's true route determines every expert that contributes to the result.
2. During decode, a separate worker projects the current activation through the gate of the layer four to eight steps ahead. The worker receives a private activation copy and a snapshot of that layer's cache keys. Core ML must prefer the Neural Engine for these projections. macOS controls actual scheduling.
3. The CPU considers the highest scoring expert per token, preferring the seed during verification. It schedules at most one absent expert per destination per step. After six forecasts with fewer than four useful predictions the scheduler skips 24 opportunities for that layer. Two outstanding forecasts and two background read jobs are allowed. Saturation skips work.
4. The native reader uses parallel positional reads with macOS file caching disabled on the checkpoint descriptors. Each predicted expert goes to private CPU buffers. The foreground issues demand reads for the other missing experts before joining a confirmed prediction. Failed reads fall back to demand loading. Unconfirmed rows never enter the live cache. A request drains the workers on completion or cancellation.
5. With `--ane-draft`, startup trains the [small local code model](qwen-batching.md#flash-next-neural-engine-trials) in memory. A separate worker predicts possible continuations during GPU inference. A proposal needs at least 50% probability within the small draft vocabulary. The target verifies it before output. The trial checks equality with greedy tokens. Runtime predictions can differ across numerical kernels.

Look for `Flash SSD decode` in stderr. `scheduled` counts speculative read submissions, `used` counts confirmed staged rows, `ready_used` counts those already complete when demand was scheduled and `extra` counts unused submissions. `prepare_ms` includes CPU slot management and demand loading. It is not a GPU idle-time measurement. `join_ms` measures the remaining wait for correct predictions after other reads. Timings exclude prompt processing but include output handling in the server.

## M5 Max results

```sh
./badger ane-trial mlx-community-Qwen3.8-Flash-Next-oQ8e-mtp --trial ssd
```

The [recorded Q8 run](flash-ssd-results.jsonl) used 64 slots per layer to exercise misses. It cleared cache mappings before each run, prefilling the same Python binary-search prompt. All 24 token IDs matched. Each Q8 row contains 5,222,400 bytes. Counts describe application-level reads. Physical device traffic was not measured.

| Layers ahead | Decode seconds | Demand rows | Ready rows used | Unused submissions |
| --- | ---: | ---: | ---: | ---: |
| 0, first control | 1.991 | 2,225 | 0 | 0 |
| 4 | 2.048 | 2,189 | 36 | 21 |
| 6 | 2.005 | 2,195 | 30 | 19 |
| 8 | 2.004 | 2,198 | 27 | 21 |
| 6 plus independent draft | 2.206 | 2,273 | 37 | 20 |
| 0, final control | 1.959 | 2,225 | 0 | 0 |

The draft made one proposal on this short case and the target rejected it. In a separate HTTP smoke test with 89 slots and a 46 GB target, the factorial prompt accepted five of eight proposals. Its 33 generated tokens produced the same text as a demand-only CLI control. The two runs used different front ends and should not be treated as a paired speed benchmark. A Q4 smoke test with five layers of lookahead also completed.
