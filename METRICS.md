# Metrics

Only measured numbers go in this file. Raw data is in `results/`.

## Headline

At 32 concurrent users, baseline to final stage, with no repeated inputs:

| | Baseline | Final | Change |
|---|---|---|---|
| Throughput | 27.3 req/s | 187.9 req/s | 6.9x |
| p95 latency | 1,238.1 ms | 205.1 ms | 6.0x lower |
| Accuracy | 91.06% | 90.25% | -0.80 points on 872 examples |

The final stage uses ONNX, INT8 and parallel workers. **It does not use dynamic batching**, so don't credit batching for this speedup.

## Machine

AMD Ryzen 7 7435HS, 8 cores / 16 threads, 16 GB RAM, Windows 11 Home, plugged in, Turbo power mode. Server pinned to logical CPUs 0-7 (4 physical cores), Locust to 8-15. No memory limit, no Docker. Package versions and the git commit are in `results/bench/*_machine.json`.

## Latency and throughput

Date: 2026-12-26. Median of three 30-second runs, with the lowest and highest run in brackets. Memory is what the server process was using at the end of the run.

`uv run python -m bench.run --stage baseline torch-tuned onnx onnx-int8 batching cache parallel`

| Stage | Users | p50 ms | p95 ms | p99 ms | Requests/s | Errors | Memory MB |
|---|---|---|---|---|---|---|---|
| baseline | 1 | 38.2 | 45.1 (42.4 to 46.5) | 49.6 | 26.5 (25.7 to 27.0) | 0% | 651 |
| baseline | 8 | 294.3 | 319.1 (304.2 to 330.2) | 337.6 | 27.0 (26.0 to 27.8) | 0% | 654 |
| baseline | 32 | 1,167.1 | 1,238.1 (1,189.5 to 1,420.0) | 1,279.5 | 27.3 (25.7 to 28.0) | 0% | 658 |
| baseline | 64 | 2,307.9 | 2,517.9 (2,363.5 to 2,536.7) | 2,538.1 | 27.4 (26.8 to 28.0) | 0% | 660 |
| torch-tuned | 1 | 33.5 | 42.0 (41.6 to 44.0) | 47.5 | 29.2 (26.7 to 29.2) | 0% | 663 |
| torch-tuned | 8 | 266.0 | 289.0 (283.4 to 331.2) | 334.8 | 29.8 (26.4 to 30.2) | 0% | 663 |
| torch-tuned | 32 | 1,057.1 | 1,123.0 (1,097.1 to 1,341.7) | 1,134.4 | 30.1 (25.5 to 30.1) | 0% | 666 |
| torch-tuned | 64 | 2,126.7 | 2,219.1 (2,211.1 to 2,482.3) | 2,261.3 | 29.9 (26.7 to 30.2) | 0% | 670 |
| onnx | 1 | 17.4 | 24.9 (21.0 to 26.9) | 29.2 | 54.5 (51.2 to 58.4) | 0% | 549 |
| onnx | 8 | 135.7 | 158.0 (133.7 to 172.0) | 172.5 | 56.7 (53.4 to 64.2) | 0% | 550 |
| onnx | 32 | 542.8 | 593.2 (586.4 to 629.3) | 642.9 | 58.4 (54.4 to 61.7) | 0% | 552 |
| onnx | 64 | 1,089.5 | 1,148.3 (1,147.9 to 1,282.2) | 1,183.8 | 58.3 (54.6 to 58.8) | 0% | 558 |
| onnx-int8 | 1 | 11.5 | 16.4 (13.3 to 17.1) | 18.7 | 83.8 (81.2 to 88.2) | 0% | 363 |
| onnx-int8 | 8 | 85.3 | 98.6 (96.3 to 100.6) | 111.4 | 92.2 (91.2 to 99.2) | 0% | 363 |
| onnx-int8 | 32 | 341.9 | 368.6 (356.0 to 385.1) | 496.3 | 92.6 (91.9 to 95.8) | 0% | 364 |
| onnx-int8 | 64 | 685.5 | 733.7 (731.9 to 737.8) | 759.3 | 92.7 (91.5 to 97.2) | 0% | 367 |
| batching | 1 | 31.6 | 40.1 (37.4 to 62.4) | 77.4 | 30.4 (28.2 to 31.6) | 0% | 372 |
| batching | 8 | 78.9 | 100.8 (73.0 to 102.1) | 118.2 | 96.8 (94.9 to 115.0) | 0% | 371 |
| batching | 32 | 329.1 | 369.7 (357.3 to 394.0) | 521.6 | 98.5 (93.5 to 101.3) | 0% | 373 |
| batching | 64 | 650.1 | 703.6 (673.8 to 749.8) | 718.8 | 97.7 (93.3 to 113.1) | 0% | 372 |
| cache | 1 | 31.6 | 43.2 (37.0 to 72.3) | 85.7 | 29.8 (26.3 to 31.2) | 0% | 370 |
| cache | 8 | 77.0 | 102.4 (100.6 to 102.5) | 114.8 | 100.3 (98.3 to 103.9) | 0% | 372 |
| cache | 32 | 321.7 | 359.8 (285.0 to 366.8) | 529.9 | 98.9 (96.8 to 122.5) | 0% | 373 |
| cache | 64 | 632.3 | 685.5 (683.3 to 715.6) | 724.5 | 103.6 (97.0 to 109.0) | 0% | 379 |
| parallel | 1 | 24.0 | 39.9 (27.6 to 42.6) | 46.7 | 40.0 (37.7 to 46.7) | 0% | 373 |
| parallel | 8 | 43.7 | 73.6 (71.0 to 75.1) | 87.7 | 177.3 (174.3 to 181.5) | 0% | 375 |
| parallel | 32 | 168.0 | 205.1 (200.5 to 223.8) | 223.8 | 187.9 (170.8 to 199.8) | 0% | 376 |
| parallel | 64 | 354.3 | 397.5 (371.6 to 419.0) | 420.9 | 178.9 (171.3 to 204.3) | 0% | 381 |

The run was paused for a few hours when the laptop slept and was unplugged. The interrupted measurement was discarded and repeated.

## Cache with repeated inputs

Date: 2026-12-26. 32 users. Repeats are drawn from 100 popular sentences. The rates are assumptions, not real traffic.

`uv run python -m bench.run --stage cache parallel --users 32 --repeat-rate 0.3` (and `0.6`)

| Repeated inputs | Stage | Measured hit rate | p50 ms | p95 ms | Requests/s |
|---|---|---|---|---|---|
| 0% | cache | 0.0% | 321.7 | 359.8 | 98.9 |
| 0% | parallel | 0.0% | 168.0 | 205.1 | 187.9 |
| 30% | cache | 28.1% | 318.9 | 367.9 | 132.7 |
| 30% | parallel | 29.2% | 161.6 | 204.7 | 258.1 |
| 60% | cache | 60.1% | 3.3 | 377.4 | 232.0 |
| 60% | parallel | 60.2% | 9.4 | 198.8 | 433.4 |

## Accuracy

Date: 2026-12-25. SST-2 validation set, 872 sentences.

`uv run python -m scripts.accuracy`

| Stage | Correct | Accuracy | Change in points | Labels changed from baseline |
|---|---|---|---|---|
| baseline | 794 / 872 | 91.06% | - | 0 |
| torch-tuned | 794 / 872 | 91.06% | - | 0 |
| onnx | 794 / 872 | 91.06% | - | 0 |
| onnx-int8 | 787 / 872 | 90.25% | -0.80 | 15 |
| batching | 790 / 872 | 90.60% | -0.46 | 12 |
| cache | 790 / 872 | 90.60% | -0.46 | 12 |
| parallel | 787 / 872 | 90.25% | -0.80 | 15 |

Batching scores slightly higher than plain INT8 because the batch a sentence lands in changes its rounding. Three sentences is too few to call it an improvement.

On the 200 fixed test sentences, INT8 stages disagree with the baseline on 4 (2%).

## Where the time goes

Date: 2026-12-25. Median per request over 300 single requests, called directly without the web server.

`uv run python -m scripts.profile_stage --stage baseline` (and `parallel`)

| Step | Baseline ms | Share | Final ms | Share |
|---|---|---|---|---|
| parse request | 0.026 | 0.1% | 0.024 | 0.1% |
| tokenize | 0.421 | 1.3% | 0.322 | 1.5% |
| model | 31.019 | 98.1% | 21.353 | 97.8% |
| postprocess | 0.096 | 0.3% | 0.086 | 0.4% |
| serialize response | 0.049 | 0.1% | 0.045 | 0.2% |

## Tuning sweeps

Date: 2026-12-25. Short runs used to pick settings, not to be quoted as results.

Median ms per request by thread count, `uv run python -m bench.tune threads`:

| Stage | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| torch-tuned | 61.12 | 62.34 | 39.2 | 30.81 |
| onnx | 41.78 | 29.43 | 21.22 | 15.32 |
| onnx-int8 | 22.43 | 18.11 | 13.07 | 9.4 |

Batch and worker settings: `uv run python -m bench.tune batching` and `parallel`, results in `results/tuning/`.
