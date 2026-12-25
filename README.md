# Inference Speedrun

**How much faster can a small AI model get on an ordinary laptop, without making it less accurate?**

This project takes a working AI model, puts it behind a web service, and speeds it up one step at a time. Every step is measured the same way, so each result shows what was gained and what it cost.

> **Status:** stage 0 (the starting point) is built and tested. Speed results will be added once the benchmarks have been run.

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

Rounding numbers can cause a few wrong answers, so accuracy is checked again whenever the model changes.

**What do the measurements mean?**

- **Latency** is how long one person waits for an answer. The "p95" value means 95 out of 100 requests were at least that fast.
- **Throughput** is how many requests are answered each second.
- **Accuracy** is how often the answer is right.

## Results so far

| Stage | Accuracy | Correct answers |
|---|---|---|
| Baseline | 91.06% | 794 of 872 |

Speed numbers are left out until they come from the full benchmark. Everything measured is recorded in [METRICS.md](METRICS.md).

## How it works

```mermaid
flowchart LR
    A[Person or app] -->|sentence| B[Web service]
    B --> C[Check the input]
    C --> D[Wait for a turn]
    D --> E[Split text into tokens]
    E --> F[AI model]
    F -->|positive or negative| A
    B -.-> G[Usage and timing metrics]
```

The model is [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english), a small, free language model. It is tested on [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2), a public set of movie review sentences labelled by people. Everything runs on one laptop, with no paid services.

## Try it

You need [uv](https://docs.astral.sh/uv/), a free tool that installs Python and the packages.

```bash
git clone https://github.com/vrajSpatel/InferenceSpeedrun.git
cd InferenceSpeedrun
uv sync
uv run uvicorn app.main:create_app --factory
```

Open http://localhost:8000/docs, choose `POST /predict`, click **Try it out** and send:

```json
{"text": "what a great day"}
```

The first start downloads the model, about 270 MB.

## For developers

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Classify one text or a list of up to 32 |
| `GET /health` | Check that the server is ready |
| `GET /metrics` | Prometheus counters and latency histogram |

Run the tests and the accuracy check:

```bash
uv run pytest
uv run python -m scripts.accuracy --stage baseline
```

Run the benchmark. This needs Docker running and a machine with at least 16 logical CPUs:

```bash
uv run python -m scripts.data
uv run python -m bench.run --stage baseline
```

The benchmark gives the server fixed CPU and memory limits, simulates 1, 8, 32 and 64 users, and repeats everything three times. The full method is in [PLAN.md](PLAN.md).

| Folder | Contents |
|---|---|
| `app/` | The web service and model code |
| `bench/` | Load testing |
| `scripts/` | Data, model download and accuracy check |
| `tests/` | Automated tests |
| `results/` | Raw measurements |

## Credits

Built by [Vraj Patel](https://github.com/vrajSpatel) with the help of Claude, an AI assistant by Anthropic.
