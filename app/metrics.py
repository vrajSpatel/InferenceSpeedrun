import time

from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest

BUCKETS = (
    0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 1, 2.5, 5, 10,
)  # fmt: skip


class Metrics:
    def __init__(self, stage: str):
        self.stage = stage
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "predict_requests",
            "Requests to /predict",
            ["stage", "status"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "predict_latency_seconds",
            "Time to answer a /predict request",
            ["stage"],
            buckets=BUCKETS,
            registry=self.registry,
        )
        self.texts = Counter("predict_texts", "Texts classified", ["stage"], registry=self.registry)
        self.cache = Counter(
            "predict_cache_lookups", "Cache lookups", ["stage", "result"], registry=self.registry
        )
        self.batch_size = Histogram(
            "predict_batch_size",
            "Texts in each model batch",
            ["stage"],
            buckets=(1, 2, 4, 8, 16, 32),
            registry=self.registry,
        )

    def record_cache(self, hits: int, misses: int):
        self.cache.labels(self.stage, "hit").inc(hits)
        self.cache.labels(self.stage, "miss").inc(misses)

    def record_batch(self, size: int):
        self.batch_size.labels(self.stage).observe(size)

    def record_request(self, status: int, seconds: float):
        self.requests.labels(self.stage, str(status)).inc()
        self.latency.labels(self.stage).observe(seconds)

    def record_texts(self, count: int):
        self.texts.labels(self.stage).inc(count)

    def render(self) -> bytes:
        return generate_latest(self.registry)


class MetricsMiddleware:
    def __init__(self, app, metrics: Metrics):
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] != "/predict":
            await self.app(scope, receive, send)
            return

        status = 500
        start = time.perf_counter()

        async def send_and_keep_status(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_and_keep_status)
        finally:
            self.metrics.record_request(status, time.perf_counter() - start)
