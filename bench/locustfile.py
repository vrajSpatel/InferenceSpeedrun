import json
import os
import random
import time
from pathlib import Path

import gevent
from locust import FastHttpUser, constant, events, task

from summary import summarize

SENTENCES = Path(os.environ["TRAFFIC_FILE"]).read_text(encoding="utf-8").splitlines()
random.Random(int(os.getenv("TRAFFIC_SEED", "7"))).shuffle(SENTENCES)

SECONDS = float(os.environ["MEASURE_SECONDS"])

latencies = []
errors = 0
position = 0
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
    Path(os.environ["RESULT_FILE"]).write_text(json.dumps(result), encoding="utf-8")
    runner.quit()


@events.request.add_listener
def record(response_time, exception, **kwargs):
    global errors
    if exception:
        errors += 1
    else:
        latencies.append(response_time)


class Client(FastHttpUser):
    wait_time = constant(0)

    @task
    def predict(self):
        global position
        text = SENTENCES[position % len(SENTENCES)]
        position += 1
        self.client.post("/predict", json={"text": text})
