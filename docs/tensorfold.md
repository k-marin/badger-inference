# TensorFold ideas for Badger

[TensorFold's residency design](https://github.com/ashhart/TensorFold/blob/main/docs/recipes/fluid-subgraph-residency.md) describes SSD-backed routed weights for Flash Next. Treat that design as a source of experiments. No TensorFold dependency, runtime or checkpoint conversion is required here.

## Compare eviction before changing the serving path

The [replay command](../examples/replay_deepseek_routes.py) accepts the same private DeepSeek traces as the [prediction experiments](deepseek-prediction.md). It compares two fixed-size policies at each average bank size using identical ordered groups. Both warm up from empty and skip the same number of groups before scoring. The stored IDs do not include hidden activations. They cannot validate next-layer router predictions.

```sh
python3 examples/replay_deepseek_routes.py "$dir/routes.tsv" --start 32 --clock 110 119 127
```

* Age 5 models a 12.8-group half-life. The alternative CLOCK ring gives each new row zero credits. A hit adds a credit up to three. The hand skips protected demand, otherwise spending a credit or evicting an uncredited row.
* Every miss represents one logical 18,800,640-byte expert. Positive clock_saved_GB favors CLOCK. This comparison omits prompt eviction, adaptive resizing, asynchronous work, physical filesystem caching, and next-block protection. A miss count is not throughput.
* Keep traces private. Use an exclusive path under a temporary directory. Set BADGER_DEEPSEEK_ROUTE_TRACE only for a dedicated diagnostic run. Remove the trace after scoring.

## Other priorities

1. Prototype a shadow next-layer forecast only for compatible layers. Measure agreement on **absent** rows, bytes wasted, demand wait and extra GPU synchronization. Start without issuing speculative reads. Actual target routing must always win. Require a matched end-to-end improvement before enabling.
2. Preserve the existing shared-buffer positional reader and live-slot fences. [Prior measurements](deepseek-editor.md) give no reason to enable filesystem bypass across all models.
3. Flash Next already maps PLE while keeping expert banks resident. An optional bounded SSD expert pool would reduce its RAM requirement. It adds I/O on misses. Validate exact logits against resident execution and benchmark on real hardware before promising smaller Mac support.
4. Compare kernels only on compatible weight layouts, shapes and batch sizes. A different checkpoint format or multi-device throughput cannot establish a single-stream gain here.

## DeepSeek Q4 trial, December 26, 2026

A standalone 768-token CLI probe used the pricing task with open-ended verification and no editor tools on mlx-community DeepSeek V4.1 Flash 1214 oQ4e with DSpark depth 5. The reader recorded 153 ordered groups of 40 layers. The generator separately reported 163 draft blocks. Only the recorded groups enter this simulation. The first 32 groups warmed each simulated bank and the remaining 121 were scored.

| Expert capacity, decimal GB | Age 5 misses | CLOCK misses | Additional logical GB with CLOCK |
|---:|---:|---:|---:|
| 82.723 | 12,772 | 12,835 | 1.184 |
| 89.491 | 11,461 | 11,572 | 2.087 |
| 95.507 | 10,468 | 10,578 | 2.068 |

With a longer 64-group warmup on this same trace, CLOCK saved nine misses at 82.723 GB and added 50 and 55 at the larger capacities. Keep the current policy. Moving from 89.491 to 95.507 GB at age 5 avoided 993 misses (8.66%, 18.67 GB logical) in the primary replay. That larger capacity was simulated only. No measured speedup follows from the replay alone.

The separate instrumented CLI probe measured 17.69 t/s, 33.638 ms/token for demand reads and 0.191 ms/token in the normal fence category. Across 85 sampled groups the post-fence read join averaged 2.572 ms, p95 7.219 ms. These are per sampled group and the added fence changes scheduling. The next experiment should test next-layer forecasts before spending additional effort on synchronization.

## Live next-layer router experiment

[NextRouter](../badger_inference/adapters/deepseek_forecast.py) runs during multi-token DSpark verification on the offloaded DeepSeek V4.1 path. It uses the installed MLX Metal gate of the next feed-forward layer with the current layer's normalized input. This is a proxy for the next input. Attention and residual updates will change the actual hidden state. Both index arrays materialize in a joint MLX evaluation at the existing host readback. No extra network or service is involved.

Within a draft block, a first-ranked expert earns six points per token down to one for sixth place. Ignore resident rows, sum points across tokens, and nominate the highest-scoring missing row per target layer. The actual next layer supplies the ground truth. Only per-layer counters survive a block. The stage uses the existing bounded scratch pool and is subordinate to exact history and suffix prediction. A match can be useful only if the row is still missing and actually requested. The target router, slot reservation, and synchronization before writes are unchanged.

The optional native transfer partitions the six confirmed slabs into disjoint chunks of at most 1 MiB. It joins all copies before publishing the slot. Speculation never writes directly into a live bank. This costs a copy but avoids evicting useful rows on a bad forecast.

| Environment variable | Effect |
|---|---|
| BADGER_DEEPSEEK_NEXT_ROUTER=off | Default. Keep the existing prefetch policy. |
| BADGER_DEEPSEEK_NEXT_ROUTER=shadow | Run the next gate and count matches without adding forecast reads. |
| BADGER_DEEPSEEK_NEXT_ROUTER=auto | Require at least 12 observations and 80% accuracy. Pause a layer below 60% for 64 blocks. Halve counters at 32 observations. |
| BADGER_DEEPSEEK_PARALLEL_COPY=1 | Use the native staged-transfer path when available, including for existing history reads. |

To try the experimental path on a stopped server, use the existing VS Code profile.

```sh
BADGER_DEEPSEEK_NEXT_ROUTER=auto BADGER_DEEPSEEK_PARALLEL_COPY=1 ./examples/serve_deepseek_vscode.zsh
```

To reproduce the paired CLI check, stop the model and run `./examples/benchmark_deepseek_router.zsh` from a clean shell. The script saves local logs and checks every response against the first. These probes use the unmodified pricing prompt with 512 generated tokens, no editor tools, a fresh process per leg, 110 GB planning target and DSpark depth five. They measure identical short greedy generation. They do not measure time to create the pricing files. Demand rows exclude staged hits. Add scheduled rows to demand rows to account for speculative traffic, including unused predictions. These are logical requests, not physical disk counters.

### December 26 paired results

| Mode | Decode t/s | Demand rows | Total scheduled prefetch | New router ready / read |
|---|---:|---:|---:|---:|
| Existing history and suffix | 17.70, 17.80 | 13,537 | 144 | — |
| Shadow | 17.64 | 13,537 | 144 | 0 / 0 |
| Initial 75% threshold, serial copy | 17.49 | 13,157 | 693 | 387 / 564 |
| 80% threshold, parallel copy | 17.68, 17.62 | 13,312 | 448 | 232 / 319 |

All six outputs matched byte for byte. Each run accepted 403 of 466 DSpark proposals. The shadow gate correctly nominated 2,067 of 3,823 missing-row candidates. For the final policy, both trials evaluated 2,103 gates and skipped 1,875. The retained candidate accuracy was 1,263/1,988. The stricter actual read threshold and history precedence narrowed the issued reads to 319. Both tuned runs used 232 of them. The remaining prefetch counts include the original suffix policy.

The control pooled 1,022 post-first tokens in 57.5908 s (17.75 t/s). The tuned version took 57.8964 s (17.65 t/s), 0.53% lower throughput. Demand wait averaged 33.898 vs 33.597 ms/token. Submission and copy rose from 0.891 to 1.108 ms/token. The combined count of demand and scheduled rows increased by 79, equivalent to about 1.49 GB of additional logical requests per probe. The initial shadow and 75% diagnostic runs charged joint route evaluation outside the route timer. The final pair includes that time. All decode rates use elapsed wall time.

Keep both options off for normal service. The small time difference does not establish a speedup. An experiment worth testing separately is a dedicated shared staging slot addressed by the cold projection without a second copy, with slot lifetime tied to completion of the Metal command.

## Direct predictive staging in shared Metal slots

The [slot manager](../badger_inference/adapters/deepseek_slots.py) and [overlap path](../badger_inference/adapters/deepseek_overlap.py) can skip the private-to-bank transfer for verified single-row predictions. Here zero-copy means no additional application-level staging copy for those hits. The OS still moves data from storage into memory. The slots are existing MLX allocations visible to Metal, so the existing projection kernels can consume their normal local indices.

1. After reserving real demand, wait for the existing GPU fence. Record a free slot or retire one unprotected victim if a prediction requested a spare. Never evict a current route or a protected history row. Idle layers reclaim the spare on the next miss.
2. Before submission, check the MLX storage aliases, require the same six views and remove the unmapped spare from the free list. The worker reads all six slabs directly into that row. The ordinary private scratch path handles unavailable spares and multi-row predictions.
3. Join the worker before handing the slot back. Check the real router's demand and storage identity again. Reserve the matching row first. The hot projection skips it and the cold projection consumes it in place. Never publish a failed or rejected prediction. Complete the ordinary demand reads before publishing the mapping.
4. Cancellation drains outstanding work before recycling slots. Clear spare eligibility at request end. Only use the existing single-flight DeepSeek verification path.

To compare direct slots with parallel staging, stop the model first and run the following in a clean shell.

```sh
./examples/benchmark_deepseek_router.zsh --zero-copy
```

Both legs use the same next-layer predictor and parallel fallback. The script alternates copy, direct, direct, copy. It compares each generated file of CLI text byte for byte and checks that the direct path actually installed rows.

To try the experiment with the VS Code server after stopping any other instance, run

```sh
BADGER_DEEPSEEK_NEXT_ROUTER=auto BADGER_DEEPSEEK_PARALLEL_COPY=1 BADGER_DEEPSEEK_ZERO_COPY=1 ./examples/serve_deepseek_vscode.zsh
```

### Direct-slot measurements, December 26

On AC power with Q4 and the same 110 GB budget, the initial policy kept spares indefinitely and scored 17.56 t/s. It caused 2,250 spare evictions and 75 additional misses. The revised policy released idle spares and reduced those counts to 447 and three. The table compares the revised policy with the original parallel-copy controls. An exploratory initial run occurred between the first control and first revised trial.

| Measurement | Parallel staging | Direct slots |
|---|---:|---:|
| 512-token CLI decode trials, t/s | 17.77, 17.70 | 17.63, 17.42 |
| Pooled post-first t/s | 17.73 | 17.53 |
| Mean submit incl. transfer, ms/token | 1.131 | 0.902 |
| Mean demand wait, ms/token | 33.491 | 34.040 |
| Expert misses per run | 13,840 | 13,843 |
| Direct placements per run | 0 | 220 of 309 submitted |
| Application copy bytes avoided per run | 0 | 4,136,140,800 |

All five CLI outputs matched byte for byte. Each accepted 403 of 466 draft tokens. Direct placements saved 220 × 18,800,640 bytes of staging transfers per run, not SSD traffic or allocated RAM. Lower submission time did not offset the observed wait time. Pooled throughput fell 1.15% on this short workload. Keep direct slots off by default. The result does not establish a general slowdown or a VS Code end-to-end speedup.
