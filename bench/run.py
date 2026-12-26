import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from app.config import STAGES
from bench.machine import machine_details
from bench.power import keep_awake, wait_for_charger
from bench.runners import RUNNERS, Benchmark
from bench.summary import combine_runs
from scripts.csv_files import write_csv
from scripts.data import TRAFFIC_FILE

WARMUP_SECONDS = 5
RESULTS_DIR = Path("results/bench")


def save(output: Path, name: str, rows: list[dict], details: dict):
    write_csv(output / f"{name}_runs.csv", rows)
    write_csv(output / f"{name}_summary.csv", combine_runs(rows))
    details_file = output / f"{name}_machine.json"
    details_file.write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Load test one or more stages")
    parser.add_argument("--stage", choices=STAGES, nargs="+", required=True)
    parser.add_argument("--runner", choices=RUNNERS, default="native")
    parser.add_argument("--users", type=int, nargs="+", default=[1, 8, 32, 64])
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--repeat-rate", type=float, default=0, help="share of repeated inputs")
    parser.add_argument("--server-cpus", default="0-7")
    parser.add_argument("--load-cpus", default="8-15")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    if not TRAFFIC_FILE.exists():
        sys.exit("Traffic file is missing, run: uv run python -m scripts.data")

    wait_for_charger()
    runner = RUNNERS[args.runner](args.server_cpus, args.load_cpus)
    details = machine_details() | {
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": "uv run python -m bench.run " + " ".join(sys.argv[1:]),
        "runner": runner.name,
        "server_cpus": args.server_cpus,
        "load_cpus": args.load_cpus,
    } | runner.limits()  # fmt: skip
    runner.prepare()

    suffix = f"_repeat{args.repeat_rate * 100:.0f}" if args.repeat_rate else ""
    benchmark = Benchmark(runner)
    rows = {stage: [] for stage in args.stage}
    total = args.repeats * len(args.stage) * len(args.users)
    done = 0
    for repeat in range(1, args.repeats + 1):
        for stage in args.stage:
            with benchmark.server(stage):
                benchmark.load(users=8, seconds=WARMUP_SECONDS, repeat_rate=args.repeat_rate)
                for users in args.users:
                    result = benchmark.load(users, args.seconds, args.repeat_rate)
                    result["memory_mb"] = runner.memory_mb()
                    row = {"stage": stage, "repeat_rate": args.repeat_rate, "run": repeat}
                    rows[stage].append(row | {"users": users} | result)
                    save(args.output, stage + suffix, rows[stage], details)
                    done += 1
                    print(
                        f"{done}/{total} run {repeat} {stage:<12} {users:>2} users: "
                        f"p50 {result['p50_ms']} ms, p95 {result['p95_ms']} ms, "
                        f"{result['throughput_rps']} req/s, "
                        f"errors {result['error_rate']:.2%}",
                        flush=True,
                    )

    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    with keep_awake():
        main()
