# Inference Speedrun

**How much faster can a small AI model get on an ordinary laptop, without making it less accurate?**

This project takes a working AI model, puts it behind a web service, and speeds it up one step at a time. Every step is measured the same way, so each result shows what was gained and what it cost.

**The answer: about 7 times faster.** With 32 people using it at once, the service went from 27 to 188 answers per second, and the p95 wait fell from 1.24 seconds to 0.21 seconds. Accuracy went from 91.1% to 90.3%.

![Speed at each stage](results/speed.png)

## In plain English

**What does the model do?** You give it a sentence and it tells you whether the feeling is positive or negative.

| You send | It answers |
|---|---|
| "a warm, funny and touching film" | Positive |
| "a boring mess" | Negative |

**Why does speed matter?** Think of a coffee shop with one barista. One customer gets served quickly. When 60 people walk in together, the line grows and everyone waits. An AI service has the same problem. A faster one keeps people waiting less, and it needs fewer computers, so it costs less to run.

**What is being tried?** Each step is a different way to help the barista:

| Step | What changes | Coffee shop version |
|---|---|---|
| 0. Baseline | Nothing yet, this is the starting point | One barista, one order at a time |
| 1. Tuning | Use the right amount of the computer's power | Find how many helpers fit behind the counter before they get in each other's way |
| 2. ONNX | Run the model in a program built for speed | Rearrange the counter so there are fewer steps per drink |
| 3. INT8 | Store the model's numbers in a smaller, rounded form | Measure in whole scoops instead of exact grams |
| 4. Batching | Answer several requests together | Make four lattes at once |
| 5. Cache | Remember recent answers | Keep the most popular drink ready to hand over |
| 6. Parallel workers | Handle eight requests side by side | Eight baristas, each making one drink |

Rounding numbers can cause a few wrong answers, so accuracy is checked again whenever the model changes.

**What do the measurements mean?**

- **Latency** is how long one person waits for an answer. The "p95" value means 95 out of 100 requests were at least that fast.
- **Throughput** is how many requests are answered each second.
- **Accuracy** is how often the answer is right.

## Results

With 32 people using it at once, each sending a new sentence as soon as the last one is answered:

| Stage | Answers per second | p95 wait | Accuracy |
|---|---|---|---|
| 0. Baseline | 27 | 1,238 ms | 91.06% |
| 1. Tuned PyTorch | 30 | 1,123 ms | 91.06% |
| 2. ONNX Runtime | 58 | 593 ms | 91.06% |
| 3. INT8 | 93 | 369 ms | 90.25% |
| 4. Batching | 99 | 370 ms | 90.60% |
| 5. Cache, no repeated inputs | 99 | 360 ms | 90.60% |
| 6. Parallel workers | **188** | **205 ms** | 90.25% |

Each speed is the middle value of three 30-second runs. No request failed.

**What worked**

- **Moving to ONNX Runtime** roughly doubled the speed and changed no answers.
- **INT8** added about 60% more and made the model file four times smaller. It got 7 more of the 872 test sentences wrong.
- **Parallel workers** doubled the speed again. Eight small jobs side by side made better use of the processor than eight threads sharing one job.

**What didn't**

- **Tuning PyTorch** barely mattered, because its default thread count was already the best one.
- **Batching** gave no clear gain at 32 users, and it made a single user wait longer. The final version doesn't use it.
- **The final version is not the best for one person.** Alone, a typical request takes 24 ms, compared with 11 ms at the INT8 stage. It trades some speed for one person for much more speed for a crowd.

**The cache** is left out of the 7 times figure, because it only helps when people send the same text again. If 30% of inputs were repeats, the final version would reach 258 answers per second, and at 60% it would reach 433. Those repeat rates are examples, not real traffic.

More charts are in the [results notebook](notebooks/results.ipynb), and every number is in [METRICS.md](METRICS.md).

## How it works

```mermaid
flowchart LR
    A[Person or app] -->|sentence| B[Web service]
    B --> C[Check the input]
    C --> D{Answered recently?}
    D -->|yes| H[Answer]
    D -->|no| Q[Queue]
    Q --> G["Batcher (groups requests in stages 4 and 5)"]
    G --> W["Workers (1, or 8 in stage 6)"]
    W --> M[Split into tokens, run INT8 model]
    M --> H
    H -->|positive or negative| A
    B -.-> P[Usage and timing metrics]
```

The model is [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english), a small, free language model. It is tested on [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2), a public set of movie review sentences labelled by people. Everything runs on one laptop, with no paid services.

## Try it

You need [uv](https://docs.astral.sh/uv/), a free tool that installs Python and the packages.

```bash
git clone https://github.com/vrajSpatel/InferenceSpeedrun.git
cd InferenceSpeedrun
uv sync --group export
uv run python -m scripts.export_onnx
uv run --env-file stage.env uvicorn app.main:create_app --factory
```

On Windows, you can double-click `run.bat` instead of typing the last three commands. It opens the page for you.

Open http://localhost:8000/docs, choose `POST /predict`, click **Try it out** and send:

```json
{"text": "what a great day"}
```

The export step downloads the model, about 270 MB, and creates the faster versions. `stage.env` picks the final stage. Change it to `STAGE=baseline` to feel the difference.

## For developers

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Classify one text or a list of up to 32 |
| `GET /health` | Check that the server is ready |
| `GET /metrics` | Prometheus counters and latency histogram |

Reproduce one stage's benchmark, after cloning:

```bash
uv sync --group export
uv run python -m scripts.export_onnx
uv run python -m scripts.data
uv run python -m bench.run --stage onnx-int8
```

The default settings need 16 logical CPUs. On a smaller machine, set `--server-cpus` and `--load-cpus`. Add `--runner docker` to run inside containers with a 2 GB memory limit.

```bash
uv run pytest
uv run python -m scripts.accuracy
uv run python -m scripts.profile_stage --stage baseline
```

**How the measurements were kept fair**

- The server and the load generator run on separate CPU cores, and every stage gets the same cores.
- Each round goes through all the stages before the next round starts, so heat affects them equally.
- Runs interrupted by sleep or a disconnected charger are thrown away and repeated.
- INT8 settings were chosen on sentences outside the accuracy test.

**Limits:** these numbers come from one Windows laptop running the server directly, without a memory limit. The Docker setup is tested automatically on GitHub but was not used for these results. Users in the test never pause between requests, so waits at 32 and 64 users include time in the queue.

| Folder | Contents |
|---|---|
| `app/` | The web service and model code |
| `bench/` | Load testing |
| `scripts/` | Data, model export, accuracy, profiling and charts |
| `tests/` | Automated tests |
| `notebooks/` | Results with charts |
| `results/` | Raw measurements |

## What I'd try next

- Group sentences of similar length, so batching wastes less work on padding.
- Choose the number of threads based on how busy the server is, to get the best of the INT8 and parallel stages.
- Try a CPU with VNNI instructions, which are made for INT8.
- Move to a GPU with TensorRT and serve it with Triton, where large batches usually pay off.

## Credits

Built by [Vraj Patel](https://github.com/vrajSpatel) with the help of Claude, an AI assistant by Anthropic.
