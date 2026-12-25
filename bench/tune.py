import argparse
import os
import time
from pathlib import Path
from statistics import median

from app.backends import load_backend
from app.config import get_stage
from bench.runners import Benchmark, NativeRunner, pinned_to
from scripts.csv_files import write_csv
from scripts.data import TRAFFIC_FILE

RESULTS_DIR = Path("results/tuning")
SERVER_CPUS = "0-7"
LOAD_CPUS = "8-15"


def tune_threads(sentences: int = 150, rounds: int = 3) -> list[dict]:
    texts = TRAFFIC_FILE.read_text(encoding="utf-8").splitlines()[:sentences]
    timings = {}
    with pinned_to(SERVER_CPUS):
        for _ in range(rounds):
            for stage in ("torch-tuned", "onnx", "onnx-int8"):
                for threads in (1, 2, 4, 8):
                    os.environ["THREADS"] = str(threads)
                    backend = load_backend(get_stage(stage))
                    for text in texts:
                        start = time.perf_counter()
                        backend.predict([text])
                        elapsed = (time.perf_counter() - start) * 1000
                        timings.setdefault((stage, threads), []).append(elapsed)
    del os.environ["THREADS"]
    return [
        {"stage": stage, "threads": threads, "p50_ms": round(median(values), 2)}
        for (stage, threads), values in timings.items()
    ]


def tune_server(stage: str, options: list[dict], users: int, seconds: int, rounds: int):
    benchmark = Benchmark(NativeRunner(SERVER_CPUS, LOAD_CPUS))
    results = [[] for _ in options]
    for _ in range(rounds):
        for option, runs in zip(options, results, strict=True):
            settings = {key.upper(): str(value) for key, value in option.items()}
            with benchmark.server(stage, settings):
                benchmark.load(users=8, seconds=2)
                runs.append(benchmark.load(users, seconds))
    return [
        option
        | {
            "users": users,
            "p95_ms": median(run["p95_ms"] for run in runs),
            "throughput_rps": median(run["throughput_rps"] for run in runs),
        }
        for option, runs in zip(options, results, strict=True)
    ]


def batching_options() -> list[dict]:
    return [{"batch_items": 1, "batch_wait_ms": 0}] + [
        {"batch_items": items, "batch_wait_ms": wait} for items in (4, 8, 16) for wait in (0, 2, 10)
    ]


def parallel_options() -> list[dict]:
    return [
        {"batch_workers": workers, "threads": threads, "batch_items": items}
        for workers, threads in ((1, 8), (2, 4), (4, 2), (4, 1), (8, 1))
        for items in (1, 8)
    ]


def main():
    parser = argparse.ArgumentParser(description="Short sweeps used to choose stage settings")
    parser.add_argument("sweep", choices=["threads", "batching", "parallel"])
    parser.add_argument("--users", type=int, default=32)
    parser.add_argument("--seconds", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()

    if args.sweep == "threads":
        rows = tune_threads()
    else:
        options = batching_options() if args.sweep == "batching" else parallel_options()
        rows = tune_server(args.sweep, options, args.users, args.seconds, args.rounds)
    write_csv(RESULTS_DIR / f"{args.sweep}.csv", rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
