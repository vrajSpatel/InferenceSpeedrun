import argparse
import csv
import json
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

from app.config import STAGES
from bench.machine import machine_details
from bench.summary import combine_runs
from scripts.data import TRAFFIC_FILE

IMAGE = "inference-speedrun"
LOCUST_IMAGE = "locustio/locust:2.48.0"
NETWORK = "speedrun"
SERVER = "speedrun-server"
PORT = 8000
SERVER_CPUS = "0-7"
LOCUST_CPUS = "8-15"
MEMORY = "2g"
WARMUP_SECONDS = 10
RESULTS_DIR = Path("results/bench")


def docker(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    result = subprocess.run(
        ["docker", *args], capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if check and result.returncode != 0:
        raise RuntimeError(f"docker {args[0]} failed:\n{result.stdout}{result.stderr}")
    return result


def wait_until_ready(timeout: int = 120):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2):
                return
        except (urllib.error.URLError, OSError):
            time.sleep(0.5)
    logs = docker("logs", SERVER, check=False)
    raise TimeoutError(f"Server was not ready after {timeout}s:\n{logs.stdout}{logs.stderr}")


def start_server(stage: str):
    docker("rm", "-f", SERVER, check=False)
    docker(
        "run", "-d",
        "--name", SERVER,
        "--network", NETWORK,
        "--cpuset-cpus", SERVER_CPUS,
        "--memory", MEMORY,
        "--memory-swap", MEMORY,
        "-e", f"STAGE={stage}",
        "-p", f"127.0.0.1:{PORT}:8000",
        IMAGE,
    )  # fmt: skip
    wait_until_ready()


def run_load(users: int, seconds: int, seed: int) -> dict:
    with tempfile.TemporaryDirectory() as output:
        docker(
            "run", "--rm",
            "--network", NETWORK,
            "--cpuset-cpus", LOCUST_CPUS,
            "--user", "root",
            "-v", f"{Path('bench').resolve()}:/bench:ro",
            "-v", f"{TRAFFIC_FILE.parent.resolve()}:/data:ro",
            "-v", f"{output}:/output",
            "-e", f"TRAFFIC_FILE=/data/{TRAFFIC_FILE.name}",
            "-e", f"TRAFFIC_SEED={seed}",
            "-e", f"MEASURE_SECONDS={seconds}",
            "-e", "RESULT_FILE=/output/result.json",
            LOCUST_IMAGE,
            "-f", "/bench/locustfile.py",
            "--headless", "--only-summary",
            "--host", f"http://{SERVER}:8000",
            "--users", str(users),
            "--spawn-rate", str(users),
            "--exit-code-on-error", "0",
        )  # fmt: skip
        result = json.loads((Path(output) / "result.json").read_text(encoding="utf-8"))
    if abs(result["seconds"] - seconds) > 0.02 * seconds:
        raise RuntimeError(f"Expected a {seconds}s run but measured {result['seconds']}s")
    return result


def write_csv(path: Path, rows: list[dict]):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Benchmark one stage in Docker")
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--users", type=int, nargs="+", default=[1, 8, 32, 64])
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    if not TRAFFIC_FILE.exists():
        sys.exit("Traffic file is missing, run: uv run python -m scripts.data")

    details = machine_details() | {
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": "python -m bench.run " + " ".join(sys.argv[1:]),
        "server_cpus": SERVER_CPUS,
        "locust_cpus": LOCUST_CPUS,
        "server_memory": MEMORY,
    }

    print("Building image")
    docker("build", "-t", IMAGE, ".")
    if docker("network", "inspect", NETWORK, check=False).returncode != 0:
        docker("network", "create", NETWORK)

    rows = []
    try:
        for repeat in range(1, args.repeats + 1):
            start_server(args.stage)
            run_load(users=8, seconds=WARMUP_SECONDS, seed=0)
            for users in args.users:
                result = run_load(users, args.seconds, seed=repeat)
                rows.append({"stage": args.stage, "run": repeat, "users": users} | result)
                print(
                    f"run {repeat}, {users:>2} users: p95 {result['p95_ms']} ms, "
                    f"{result['throughput_rps']} req/s, errors {result['error_rate']:.2%}"
                )
    finally:
        docker("rm", "-f", SERVER, check=False)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(RESULTS_DIR / f"{args.stage}_runs.csv", rows)
    write_csv(RESULTS_DIR / f"{args.stage}_summary.csv", combine_runs(rows))
    details_file = RESULTS_DIR / f"{args.stage}_machine.json"
    details_file.write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    print(f"Saved results to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
