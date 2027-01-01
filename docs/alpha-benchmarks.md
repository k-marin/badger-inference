# Flash Next Q4 on VS Code Agent

Historical development run, before the standalone installer. Follow the [coding suite](agent-suite.md) with the same five scenarios. This is a configured-agent comparison on one Mac. Speed estimates include different output lengths and varying approval delays. Two long runs included screen-lock delays. All 40 attempts remain in the table. Only eight pairs passed on both engines, so these results cannot establish a general speed advantage. No portable DeepSeek numbers are inferred from this run.

20 completed pairs. Each pair uses the same prompt and preflight versions. Only pairs where both engines passed contribute timing comparisons. All completed pairs count toward pass rates.

Values in each column are Badger / oMLX.

| Task | Passes | Both passed | Median seconds | Median seconds less approvals | Median output tokens | Median estimated decode t/s |
|---|---|---|---|---|---|---|
| subscription | 3 of 4 / 3 of 4 | 2 | 425.9 / 401.8 | 412.3 / 386.9 | 22619.5 / 19154.0 | 69.0 / 58.2 |
| swift-cache | 2 of 4 / 2 of 4 | 1 | 116.0 / 163.7 | 95.6 / 121.2 | 3975.0 / 5285.0 | 66.5 / 65.5 |
| python-ledger | 2 of 4 / 0 of 4 | 0 | — | — | — | — |
| js-pool | 4 of 4 / 3 of 4 | 3 | 67.5 / 72.4 | 58.7 / 64.1 | 1990.0 / 2323.0 | 65.8 / 57.7 |
| sql-retention | 3 of 4 / 2 of 4 | 2 | 118.1 / 124.2 | 101.4 / 103.3 | 3246.5 / 4016.5 | 56.1 / 54.7 |

- Badger passed 14 of 20, with 9 verified first-round passes. Median estimated decode speed across attempts was 61.0 t/s. Total elapsed was 4989.1 seconds including 1517.6 seconds in permission requests.
- oMLX passed 10 of 20, with 5 verified first-round passes. Median estimated decode speed across attempts was 57.4 t/s. Total elapsed was 5206.2 seconds including 1356.7 seconds in permission requests.
- With either first, Badger won 6 of 8 comparable pairs and 6 after subtracting approval waits.
- With badger first, Badger won 3 of 3 comparable pairs and 3 after subtracting approval waits.
- With omlx first, Badger won 3 of 5 comparable pairs and 3 after subtracting approval waits.

## Attempt details

| Run | Case | Engine | Outcome | Seconds | Approval s | Tokens | Est. t/s | Repairs |
|---|---|---|---|---|---|---|---|---|
| 01 | subscription | badger | PASS | 387.5 | 19.4 | 24952 | 87.5 | 0 |
| 02 | subscription | omlx | PASS | 392.2 | 15.8 | 20332 | 64.6 | 1 |
| 03 | swift-cache | omlx | PASS | 163.7 | 42.5 | 5285 | 65.5 | 2 |
| 04 | swift-cache | badger | PASS | 116.0 | 20.4 | 3975 | 66.5 | 0 |
| 05 | python-ledger | badger | PASS | 143.1 | 27.4 | 4851 | 66.9 | 0 |
| 06 | python-ledger | omlx | INCOMPLETE | 192.3 | 15.6 | 6283 | 60.2 | 0 |
| 07 | js-pool | omlx | PASS | 56.0 | 10.5 | 2152 | 71.7 | 0 |
| 08 | js-pool | badger | PASS | 47.4 | 3.8 | 1431 | 72.6 | 0 |
| 09 | sql-retention | badger | FAIL | 154.2 | 62.5 | 3090 | 70.5 | 0 |
| 10 | sql-retention | omlx | FAIL | 116.2 | 25.3 | 3602 | 60.3 | 2 |
| 11 | swift-cache | badger | INCOMPLETE | 220.2 | 105.1 | 6037 | 84.3 | 2 |
| 12 | swift-cache | omlx | PASS | 115.4 | 13.2 | 3039 | 45.6 | 1 |
| 13 | python-ledger | omlx | FAIL | 424.3 | 69.3 | 12222 | 44.9 | 1 |
| 14 | python-ledger | badger | FAIL | 248.0 | 34.7 | 6157 | 52.9 | 2 |
| 15 | js-pool | badger | PASS | 81.6 | 7.9 | 2157 | 61.1 | 0 |
| 16 | js-pool | omlx | INCOMPLETE | 265.4 | 30.1 | 10417 | 57.1 | 2 |
| 17 | sql-retention | omlx | INCOMPLETE | 143.9 | 13.3 | 4768 | 48.5 | 0 |
| 18 | sql-retention | badger | PASS | 98.6 | 14.3 | 2364 | 49.6 | 1 |
| 19 | subscription | omlx | PASS | 411.3 | 13.9 | 17976 | 51.9 | 0 |
| 20 | subscription | badger | PASS | 464.3 | 7.7 | 20287 | 50.6 | 0 |
| 21 | python-ledger | badger | PASS | 143.9 | 17.0 | 3663 | 49.2 | 1 |
| 22 | python-ledger | omlx | FAIL | 181.4 | 36.4 | 5303 | 51.4 | 2 |
| 23 | js-pool | omlx | PASS | 148.0 | 31.2 | 4008 | 54.7 | 1 |
| 24 | js-pool | badger | PASS | 90.3 | 14.1 | 2319 | 54.5 | 0 |
| 25 | sql-retention | badger | PASS | 117.8 | 15.0 | 2727 | 53.7 | 2 |
| 26 | sql-retention | omlx | PASS | 188.6 | 38.0 | 6147 | 51.5 | 2 |
| 27 | subscription | badger | FAIL | 545.4 | 36.6 | 22604 | 55.1 | 2 |
| 28 | subscription | omlx | PASS | 501.7 | 10.0 | 21445 | 50.9 | 0 |
| 29 | swift-cache | omlx | FAIL | 152.9 | 27.1 | 5355 | 55.9 | 1 |
| 30 | swift-cache | badger | FAIL | 182.5 | 32.1 | 5456 | 61.0 | 2 |
| 31 | js-pool | badger | PASS | 67.5 | 8.7 | 1990 | 65.8 | 0 |
| 32 | js-pool | omlx | PASS | 72.4 | 8.3 | 2323 | 57.7 | 0 |
| 33 | sql-retention | omlx | PASS | 59.7 | 3.8 | 1886 | 57.8 | 0 |
| 34 | sql-retention | badger | PASS | 118.4 | 18.3 | 3766 | 58.5 | 1 |
| 35 | subscription | omlx | TIMEOUT | 1200.0 | 907.4 | 16749 | 63.8 | 0 |
| 36 | subscription | badger | PASS | 431.7 | 23.5 | 23223 | 69.7 | 2 |
| 37 | swift-cache | badger | PASS | 170.7 | 25.6 | 5658 | 63.3 | 0 |
| 38 | swift-cache | omlx | FAIL | 108.8 | 16.8 | 3951 | 60.1 | 0 |
| 39 | python-ledger | omlx | INCOMPLETE | 311.9 | 28.3 | 14263 | 59.7 | 0 |
| 40 | python-ledger | badger | FAIL | 1160.1 | 1023.5 | 3967 | 52.3 | 0 |

## Portable backend smoke checks

These independent checks used the pinned arm64 Python 3.12 environment with a local checkpoint and separate profiles. Keep them separate from the editor comparison above. The times include prompt processing and generation, exclude model loading and come from single runs with another server resident. They are functional checks only.

| Checkpoint | Check | Observation |
|---|---|---|
| mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp | 31 GB target, seven slots per layer, five-token limit, two plus two | Correct digit 4 in 17.4 s |
| Same DeepSeek | Count from 1 to 5, 12-token limit | Truncated after the fourth number in 20.6 s |
| Same DeepSeek | Repeat with a 24-token limit | Complete sequence in 24.0 s, 13 tokens, 5,574 expert reads and 2,208 cache hits |
| pipenetwork/Inkling-Small-MLX-REAP25-4bit | Compare paged and direct computations at layers 2 and 41 | Maximum absolute error 0 across six checks |

To repeat the counting check, register the specified DeepSeek checkpoint as `ds-test` with `--ram-gb 31` and run the following command. Use `--tokens 12` to exercise the truncation case.

```sh
BADGER_V41_BACKEND=portable ./badger run ds-test "Count from 1 to 5, separated by commas. No other text." --tokens 24
```
