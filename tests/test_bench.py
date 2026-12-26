import pytest

from bench import runners
from bench.runners import Benchmark, parse_cpus
from bench.summary import combine_runs, percentile, summarize
from scripts.data import match_lengths


def test_percentile():
    values = list(range(100, 0, -1))
    assert [percentile(values, p) for p in (50, 95, 99, 100)] == [50, 95, 99, 100]
    assert percentile([7], 50) == 7


def test_summarize():
    result = summarize([10.0] * 90, errors=10, seconds=30)
    assert result["throughput_rps"] == 3
    assert result["error_rate"] == 0.1
    assert result["requests"] == 100


def test_summarize_needs_successful_requests():
    with pytest.raises(ValueError):
        summarize([], errors=5, seconds=30)


def test_combine_runs_reports_median_and_spread():
    rows = [
        {
            "stage": "baseline",
            "users": 8,
            "p50_ms": 1,
            "p95_ms": p95,
            "p99_ms": 1,
            "throughput_rps": 1,
            "error_rate": 0,
            "cache_hit_rate": 0,
            "memory_mb": 500,
        }
        for p95 in (30, 10, 20)
    ]
    [result] = combine_runs(rows)
    assert (result["p95_ms"], result["p95_ms_min"], result["p95_ms_max"]) == (20, 10, 30)
    assert result["runs"] == 3


def test_match_lengths_is_repeatable_and_unique():
    pool = [f"{'word ' * n}{i}" for n in range(1, 6) for i in range(50)]
    reference = ["one two three", "one two three four"]
    picked = match_lengths(pool, reference, size=60, seed=1)
    assert picked == match_lengths(pool, reference, size=60, seed=1)
    assert len(set(picked)) == 60
    assert {len(sentence.split()) for sentence in picked} == {3, 4}


def test_parse_cpus():
    assert parse_cpus("0-3") == [0, 1, 2, 3]
    assert parse_cpus("5") == [5]


class FakeRunner:
    def __init__(self, measured):
        self.measured = iter(measured)

    def load(self, users, settings):
        return {"seconds": next(self.measured), "next_offset": 10}


@pytest.fixture
def plugged_in(monkeypatch):
    monkeypatch.setattr(runners, "on_battery", lambda: False)
    monkeypatch.setattr(runners, "wait_for_charger", lambda: None)
    monkeypatch.setattr(runners, "cache_lookups", lambda: (0, 0))


def test_measurement_is_repeated_after_sleep(plugged_in):
    result = Benchmark(FakeRunner([34557.5, 30.0])).load(users=1, seconds=30)
    assert result["seconds"] == 30.0


def test_gives_up_when_every_measurement_is_interrupted(plugged_in):
    with pytest.raises(RuntimeError, match="Gave up"):
        Benchmark(FakeRunner([99] * 5)).load(users=1, seconds=30)
