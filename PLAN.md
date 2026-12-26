# Plan

Inference Speedrun takes a small sentiment model, serves it behind an API, and makes it faster one step at a time on a laptop CPU. Every step is benchmarked the same way, and every step gets an accuracy check, so the final chart shows both what was gained and what it cost.

Everything used here is free. No cloud, no paid API, no credit card.

## Model, data and machine

| Item | Choice |
|---|---|
| Model | `distilbert/distilbert-base-uncased-finetuned-sst-2-english`, pinned to revision `714eb0f` (Apache 2.0) |
| Accuracy data | `stanfordnlp/sst2` validation split, all 872 sentences, pinned to revision `8d51e7e` |
| Load test data | Sentences from the SST-2 train split, sampled to match the validation split's length distribution |
| Machine | AMD Ryzen 7 7435HS, 8 cores / 16 threads, 16 GB RAM, Windows 11 |

The train split is only used as traffic. Its accuracy is never reported, because the model was trained on it.

## Stages

One server, one codebase. The `STAGE` env var picks the configuration, and each stage keeps the changes from the one before it.

| Stage | Name | Change |
|---|---|---|
| 0 | `baseline` | PyTorch, one request at a time, default threads |
| 1 | `torch-tuned` | Inference mode, chosen thread count, warm-up at startup |
| 2 | `onnx` | ONNX Runtime with graph optimizations |
| 3 | `onnx-int8` | Dynamic INT8 quantization |
| 4 | `batching` | Request queue that runs grouped requests together |
| 5 | `cache` | LRU cache for repeated inputs |
| 6 | `workers` | Optional: several pinned worker processes. Kept only if it helps |

**Threads.** One inference can be split across cores, but the threads spend time coordinating. For a small model, too many threads can be slower than a few. I will sweep 1, 2, 4 and 8 and keep the best.

**Graph optimization.** ONNX describes the model as a fixed graph of operations. ONNX Runtime can then merge neighbouring operations into one and drop redundant ones, so the same maths needs fewer steps.

**Quantization.** Weights are stored as 8-bit integers instead of 32-bit floats. The model becomes about four times smaller and integer maths is cheaper, but rounding can flip a few borderline predictions. This CPU has AVX2 but not the newer VNNI instructions made for INT8, so the gain may be smaller than published numbers from server CPUs.

**Dynamic batching.** Requests wait up to N ms, or until M items are queued, and then run as one batch. This usually raises throughput under load, but a lone request pays the wait. On a CPU the gain is not guaranteed, because short sentences get padded to the longest one in the batch.

**Caching.** If the same text was seen recently, return the stored answer and skip the model. It only helps when inputs repeat, so its result is always reported next to a cache-off run.

If a stage makes things slower, that goes in the results too.

## Benchmark method

One command per stage: `python -m bench.run --stage onnx`

1. Start the server container with fixed limits: 2 GB of memory, pinned to 8 logical CPUs (4 physical cores).
2. Run Locust in a second container on different cores, so the load generator doesn't steal CPU from the server.
3. Wait for `/health`, then send warm-up traffic that isn't counted.
4. Run 1, 8, 32 and 64 users for 30 seconds each.
5. Restart the server and repeat, three times in total.
6. Save p50, p95, p99, throughput and error rate for every run to a CSV, plus the median and the min-max spread.
7. Save the CPU, cores, RAM, OS, package versions and git commit next to the results.

Stages 0 to 5 take about 36 minutes of measured load, plus startup time. Runs are never done in parallel, since they would compete for the CPU.

Rules that keep the comparison fair:

- Same container limits, sentences, random seed and user counts for every stage.
- CPUs are pinned instead of capped with a quota. A quota would let PyTorch start more threads than it can use, which would make the baseline look worse than it is.
- Laptop plugged in, same power mode, other apps closed.
- Locust users wait for a reply before sending the next request. Latency at 32 and 64 users therefore includes queueing, and the README will say so.
- The headline speedup compares the baseline to the best stage **without** the cache.
- The cache runs with 0%, 30% and 60% repeated inputs. These rates are assumptions, not real traffic, and are labelled that way.

Thread count and batch settings are tuned in separate short sweeps, then fixed before the final runs.

## Accuracy

Each model variant runs on all 872 validation sentences. I record accuracy, the change from the baseline, and how many labels flipped. One sentence is worth about 0.11 points, so very small differences will not be presented as meaningful.

INT8 is checked both one at a time and in batches. Dynamic quantization picks its scale from the values in each batch, so the batch a sentence lands in could slightly change its score.

## Profiling

The baseline and the final stage are both split into tokenization, model and serialization time. `torch.profiler` and ONNX Runtime's profiler give the breakdown inside the model.

## API

| Endpoint | Behaviour |
|---|---|
| `POST /predict` | Takes `{"text": "..."}` or `{"text": ["...", "..."]}`, returns a label and score for each |
| `GET /health` | Reports ready once warm-up is done, and which stage is running |
| `GET /metrics` | Prometheus counters and latency histograms |

Empty text, text over 2,000 characters and lists over 32 items get a 422 with a clear message.

## Tests

- Each stage gives the same label as the baseline on 200 fixed sentences. Float stages must match exactly. INT8 may differ on up to 3%, and the real rate is reported. (The first limit was 2%. INT8 changes about 1.7% of labels on the full validation set, but 2% of these 200.)
- Hundreds of concurrent requests through the batcher each get their own answer back.
- A failed batch returns errors to its callers and doesn't stop the queue.
- The cache evicts the oldest entry and never changes a result.
- Bad input is rejected with clear errors.

GitHub Actions runs the tests on every push. It does not run the benchmarks, because shared runners are too noisy to trust.

## Layout

```
app/
  main.py          API routes
  config.py        stage settings
  backends.py      PyTorch and ONNX Runtime models
  service.py       cache and queue in front of the model
  batcher.py       request queue
  cache.py         LRU cache
  metrics.py       Prometheus metrics
scripts/
  export_onnx.py   export and quantize
  accuracy.py      accuracy per stage
  profile_stage.py time breakdown
  charts.py        README and notebook charts
bench/
  run.py           benchmark command
  runners.py       native and Docker runners
  tune.py          settings sweeps
  locustfile.py    simulated users
  machine.py       machine details
tests/
results/           CSV files
notebooks/
  results.ipynb    Plotly charts
Dockerfile
.github/workflows/tests.yml
README.md  METRICS.md  INTERVIEW_NOTES.md
```

## Order of work

1. Project setup, API, tests, CI and the benchmark harness, together with stage 0
2. Baseline profile
3. Stages 1 to 5, one at a time: build, test, benchmark, update METRICS.md and INTERVIEW_NOTES.md, commit
4. Stage 6, if the profile suggests it would help
5. Final profile, results notebook and README

The README opens with a plain-English explanation for people who don't work in tech, followed by the results and the technical details.

## Changes made along the way

- **Native benchmarks.** Docker was not available on the laptop, so the published numbers come from `--runner native`: the server and Locust are plain Windows processes pinned to separate CPU cores, with no memory limit. `--runner docker` applies the 2 GB limit and is checked in CI.
- **Interleaved repeats.** Each round goes through every stage before the next round starts, so heat and background activity are spread across all stages.
- **Stage 6 became parallel workers inside one process.** Eight threads share one copy of the model, each running one request. This needs less memory than several processes and keeps one shared cache.
- **Stage 6 turns batching off.** In the tuning sweeps, batches of 8 made no real difference with one worker and lowered throughput with several, so batching is kept as a measured stage but not carried forward.
