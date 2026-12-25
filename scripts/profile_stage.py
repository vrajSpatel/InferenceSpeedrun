import argparse
import json
import tempfile
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import median

from app.backends import OnnxBackend, load_backend, to_predictions
from app.config import STAGES, get_stage
from app.main import PredictionOut, PredictRequest, PredictResponse
from scripts.csv_files import write_csv
from scripts.data import TRAFFIC_FILE

RESULTS_DIR = Path("results/profile")
STEPS = ["parse_request", "tokenize", "model", "postprocess", "serialize_response"]


def time_steps(backend, texts: list[str]) -> list[float]:
    body = json.dumps({"text": texts}).encode()
    marks = [time.perf_counter()]
    request = PredictRequest.model_validate_json(body)
    marks.append(time.perf_counter())
    inputs = backend.tokenize(request.text)
    marks.append(time.perf_counter())
    logits = backend.run(inputs)
    marks.append(time.perf_counter())
    predictions = to_predictions(logits)
    marks.append(time.perf_counter())
    PredictResponse(
        results=[PredictionOut(label=p.label, score=p.score) for p in predictions]
    ).model_dump_json()
    marks.append(time.perf_counter())
    return [(end - start) * 1000 for start, end in zip(marks, marks[1:], strict=False)]


def torch_operations(backend, texts: list[str]) -> Counter:
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU]) as profiler:
        for text in texts:
            backend.run(backend.tokenize([text]))
    return Counter({e.key: e.self_cpu_time_total for e in profiler.key_averages()})


def onnx_operations(stage, texts: list[str]) -> Counter:
    totals = Counter()
    with tempfile.TemporaryDirectory() as folder:
        backend = OnnxBackend(stage, profile_prefix=str(Path(folder) / "ort"))
        for text in texts:
            backend.run(backend.tokenize([text]))
        events = json.loads(Path(backend.session.end_profiling()).read_text(encoding="utf-8"))
    for event in events:
        if event.get("cat") == "Node" and event["name"].endswith("_kernel_time"):
            totals[event["args"]["op_name"]] += event["dur"]
    return totals


def main():
    parser = argparse.ArgumentParser(description="Show where the time goes in one stage")
    parser.add_argument("--stage", choices=STAGES, default="baseline")
    parser.add_argument("--requests", type=int, default=300)
    args = parser.parse_args()

    stage = get_stage(args.stage)
    texts = TRAFFIC_FILE.read_text(encoding="utf-8").splitlines()[: args.requests]
    backend = load_backend(replace(stage, warmup=True))
    timings = [time_steps(backend, [text]) for text in texts]
    medians = [median(step) for step in zip(*timings, strict=True)]
    steps = [
        {"step": name, "ms": round(ms, 3), "share": round(ms / sum(medians), 4)}
        for name, ms in zip(STEPS, medians, strict=True)
    ]

    if stage.backend == "onnx":
        operations = onnx_operations(stage, texts[:50])
    else:
        operations = torch_operations(backend, texts[:50])
    total = sum(operations.values())
    top = [
        {"operation": name, "share": round(duration / total, 4)}
        for name, duration in operations.most_common(10)
    ]

    write_csv(RESULTS_DIR / f"{args.stage}_steps.csv", steps)
    write_csv(RESULTS_DIR / f"{args.stage}_operations.csv", top)
    for row in [*steps, *top]:
        print(row)


if __name__ == "__main__":
    main()
