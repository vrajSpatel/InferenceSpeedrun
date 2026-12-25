import math
from statistics import median

METRICS = [
    "p50_ms",
    "p95_ms",
    "p99_ms",
    "throughput_rps",
    "error_rate",
    "cache_hit_rate",
    "memory_mb",
]


def percentile(values: list[float], percent: float) -> float:
    ordered = sorted(values)
    rank = math.ceil(percent / 100 * len(ordered))
    return ordered[max(rank, 1) - 1]


def summarize(latencies: list[float], errors: int, seconds: float) -> dict:
    if not latencies:
        raise ValueError("No successful requests to summarize")
    return {
        "p50_ms": round(percentile(latencies, 50), 2),
        "p95_ms": round(percentile(latencies, 95), 2),
        "p99_ms": round(percentile(latencies, 99), 2),
        "throughput_rps": round(len(latencies) / seconds, 2),
        "error_rate": round(errors / (len(latencies) + errors), 5),
        "requests": len(latencies) + errors,
        "seconds": round(seconds, 2),
    }


def combine_runs(rows: list[dict]) -> list[dict]:
    combined = []
    for users in sorted({row["users"] for row in rows}):
        runs = [row for row in rows if row["users"] == users]
        result = {"stage": runs[0]["stage"], "users": users, "runs": len(runs)}
        for metric in METRICS:
            values = [run[metric] for run in runs]
            result[metric] = median(values)
            result[f"{metric}_min"] = min(values)
            result[f"{metric}_max"] = max(values)
        combined.append(result)
    return combined
