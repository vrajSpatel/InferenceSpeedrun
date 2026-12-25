import json
import os
import random
import time
from pathlib import Path

import gevent
from locust import FastHttpUser, constant, events, task

from summary import summarize

SENTENCES = Path(os.environ["TRAFFIC_FILE"]).read_text(encoding="utf-8").splitlines()
POPULAR, FRESH = SENTENCES[:100], SENTENCES[100:]

REPEAT_RATE = float(os.environ["REPEAT_RATE"])
SECONDS = float(os.environ["MEASURE_SECONDS"])

latencies = []
errors = 0
position = int(os.environ["TRAFFIC_OFFSET"])
rng = random.Random(position)
runner = None


@events.init.add_listener
def keep_runner(environment, **kwargs):
    global runner
    runner = environment.runner


@events.spawning_complete.add_listener
def start_measuring(user_count, **kwargs):
    gevent.spawn(measure)


def measure():
    global errors
    latencies.clear()
    errors = 0
    start = time.perf_counter()
    while (remaining := start + SECONDS - time.perf_counter()) > 0:
        gevent.sleep(remaining)
    result = summarize(latencies, errors, time.perf_counter() - start)
    result["next_offset"] = position
    Path(os.environ["RESULT_FILE"]).write_text(json.dumps(result), encoding="utf-8")
    runner.quit()


@events.request.add_listener
def record(response_time, exception, **kwargs):
    global errors
    if exception:
        errors += 1
    else:
        latencies.append(response_time)


def next_text() -> str:
    global position
    if rng.random() < REPEAT_RATE:
        return rng.choice(POPULAR)
    text = FRESH[position % len(FRESH)]
    position += 1
    return text


class Client(FastHttpUser):
    wait_time = constant(0)

    @task
    def predict(self):
        self.client.post("/predict", json={"text": next_text()})
