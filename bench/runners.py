import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import psutil

from bench.power import on_battery, wait_for_charger
from scripts.data import TRAFFIC_FILE

PORT = 8000
IMAGE = "inference-speedrun"
LOCUST_IMAGE = "locustio/locust:2.48.0"
NETWORK = "speedrun"
CONTAINER = "speedrun-server"
MEMORY = "2g"


def parse_cpus(text: str) -> list[int]:
    first, _, last = text.partition("-")
    return list(range(int(first), int(last or first) + 1))


@contextmanager
def pinned_to(cpus: str):
    """Child processes started inside this block inherit the CPU affinity."""
    process = psutil.Process()
    previous = process.cpu_affinity()
    process.cpu_affinity(parse_cpus(cpus))
    try:
        yield
    finally:
        process.cpu_affinity(previous)


def locust_args(host: str, users: int) -> list[str]:
    return [
        "--headless", "--only-summary",
        "--host", host,
        "--users", str(users),
        "--spawn-rate", str(users),
        "--exit-code-on-error", "0",
    ]  # fmt: skip


class NativeRunner:
    name = "native"

    def __init__(self, server_cpus: str, load_cpus: str):
        self.server_cpus = server_cpus
        self.load_cpus = load_cpus
        self.server = None
        self.log = None

    def limits(self) -> dict:
        return {"server_memory": "not limited"}

    def prepare(self):
        pass

    def start(self, stage: str, settings: dict[str, str]):
        self.log = tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace")
        with pinned_to(self.server_cpus):
            self.server = psutil.Popen(
                [
                    sys.executable, "-m", "uvicorn", "app.main:create_app", "--factory",
                    "--port", str(PORT), "--no-access-log",
                ],
                env=os.environ | {"STAGE": stage, "HF_HUB_OFFLINE": "1"} | settings,
                stdout=self.log,
                stderr=subprocess.STDOUT,
            )  # fmt: skip

    def alive(self) -> bool:
        return self.server.poll() is None

    def logs(self) -> str:
        self.log.seek(0)
        return self.log.read()

    def memory_mb(self) -> float:
        processes = [self.server, *self.server.children(recursive=True)]
        return round(sum(p.memory_info().rss for p in processes) / 1024**2)

    def stop(self):
        if self.server is None:
            return
        try:
            processes = [*self.server.children(recursive=True), self.server]
        except psutil.NoSuchProcess:
            processes = []
        for process in processes:
            try:
                process.kill()
            except psutil.NoSuchProcess:
                pass
        psutil.wait_procs(processes, timeout=10)
        self.log.close()
        self.server = None

    def load(self, users: int, settings: dict[str, str]) -> dict:
        with tempfile.TemporaryDirectory() as output, pinned_to(self.load_cpus):
            result_file = Path(output) / "result.json"
            process = subprocess.run(
                [
                    sys.executable, "-m", "locust", "-f", "bench/locustfile.py",
                    *locust_args(f"http://127.0.0.1:{PORT}", users),
                ],
                env=os.environ
                | {"TRAFFIC_FILE": str(TRAFFIC_FILE), "RESULT_FILE": str(result_file)}
                | settings,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )  # fmt: skip
            if not result_file.exists():
                raise RuntimeError(f"Locust failed:\n{process.stderr}")
            return json.loads(result_file.read_text(encoding="utf-8"))


class DockerRunner:
    name = "docker"

    def __init__(self, server_cpus: str, load_cpus: str):
        self.server_cpus = server_cpus
        self.load_cpus = load_cpus

    def limits(self) -> dict:
        return {"server_memory": MEMORY}

    def docker(self, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        result = subprocess.run(
            ["docker", *args], capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        if check and result.returncode != 0:
            raise RuntimeError(f"docker {args[0]} failed:\n{result.stdout}{result.stderr}")
        return result

    def prepare(self):
        print("Building image")
        self.docker("build", "-t", IMAGE, ".")
        if self.docker("network", "inspect", NETWORK, check=False).returncode != 0:
            self.docker("network", "create", NETWORK)

    def start(self, stage: str, settings: dict[str, str]):
        self.stop()
        env = [part for key, value in settings.items() for part in ("-e", f"{key}={value}")]
        self.docker(
            "run", "-d",
            "--name", CONTAINER,
            "--network", NETWORK,
            "--cpuset-cpus", self.server_cpus,
            "--memory", MEMORY,
            "--memory-swap", MEMORY,
            "-e", f"STAGE={stage}",
            *env,
            "-p", f"127.0.0.1:{PORT}:8000",
            IMAGE,
        )  # fmt: skip

    def alive(self) -> bool:
        state = self.docker("inspect", "-f", "{{.State.Running}}", CONTAINER, check=False)
        return state.stdout.strip() == "true"

    def logs(self) -> str:
        result = self.docker("logs", CONTAINER, check=False)
        return result.stdout + result.stderr

    def memory_mb(self) -> float:
        usage = self.docker("stats", "--no-stream", "--format", "{{.MemUsage}}", CONTAINER)
        amount = usage.stdout.split("/")[0].strip()
        if amount.endswith("GiB"):
            return round(float(amount[:-3]) * 1024)
        return round(float(amount[:-3]))

    def stop(self):
        self.docker("rm", "-f", CONTAINER, check=False)

    def load(self, users: int, settings: dict[str, str]) -> dict:
        env = [part for key, value in settings.items() for part in ("-e", f"{key}={value}")]
        with tempfile.TemporaryDirectory() as output:
            self.docker(
                "run", "--rm",
                "--network", NETWORK,
                "--cpuset-cpus", self.load_cpus,
                "--user", "root",
                "-v", f"{Path('bench').resolve()}:/bench:ro",
                "-v", f"{TRAFFIC_FILE.parent.resolve()}:/data:ro",
                "-v", f"{output}:/output",
                "-e", f"TRAFFIC_FILE=/data/{TRAFFIC_FILE.name}",
                "-e", "RESULT_FILE=/output/result.json",
                *env,
                LOCUST_IMAGE,
                "-f", "/bench/locustfile.py",
                *locust_args(f"http://{CONTAINER}:8000", users),
            )  # fmt: skip
            return json.loads((Path(output) / "result.json").read_text(encoding="utf-8"))


RUNNERS = {runner.name: runner for runner in (NativeRunner, DockerRunner)}


class InterruptedRun(Exception):
    pass


class Benchmark:
    def __init__(self, runner):
        self.runner = runner
        self.offset = 0

    @contextmanager
    def server(self, stage: str, settings: dict[str, str] | None = None):
        if server_responds():
            raise RuntimeError(f"Port {PORT} is already in use")
        self.runner.start(stage, settings or {})
        try:
            self._wait_until_ready()
            yield
        finally:
            self.runner.stop()

    def _wait_until_ready(self, timeout: int = 120):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and self.runner.alive():
            if server_responds():
                return
            time.sleep(0.5)
        raise RuntimeError(f"Server did not become ready:\n{self.runner.logs()}")

    def load(self, users: int, seconds: float, repeat_rate: float = 0, attempts: int = 5) -> dict:
        for _ in range(attempts):
            wait_for_charger()
            try:
                return self._load_once(users, seconds, repeat_rate)
            except InterruptedRun as reason:
                print(f"Repeating this measurement: {reason}", flush=True)
        raise RuntimeError(f"Gave up after {attempts} interrupted measurements")

    def _load_once(self, users: int, seconds: float, repeat_rate: float) -> dict:
        hits, misses = cache_lookups()
        result = self.runner.load(
            users,
            {
                "MEASURE_SECONDS": str(seconds),
                "REPEAT_RATE": str(repeat_rate),
                "TRAFFIC_OFFSET": str(self.offset),
            },
        )
        self.offset = result.pop("next_offset") + users
        if abs(result["seconds"] - seconds) > 0.02 * seconds:
            raise InterruptedRun(f"expected {seconds}s but measured {result['seconds']}s")
        if on_battery():
            raise InterruptedRun("the charger was unplugged")
        new_hits, new_misses = cache_lookups()
        lookups = new_hits + new_misses - hits - misses
        result["cache_hit_rate"] = round((new_hits - hits) / lookups, 4) if lookups else 0
        return result


def fetch(path: str) -> str:
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=5) as response:
        return response.read().decode()


def server_responds() -> bool:
    try:
        fetch("/health")
        return True
    except (urllib.error.URLError, OSError):
        return False


def cache_lookups() -> tuple[float, float]:
    counts = {"hit": 0.0, "miss": 0.0}
    for line in fetch("/metrics").splitlines():
        if line.startswith("predict_cache_lookups_total"):
            result = "hit" if 'result="hit"' in line else "miss"
            counts[result] = float(line.split()[-1])
    return counts["hit"], counts["miss"]
