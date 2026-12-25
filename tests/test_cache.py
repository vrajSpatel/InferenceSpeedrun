import asyncio

from app.backends import Prediction
from app.cache import LRUCache
from app.config import Stage
from app.metrics import Metrics
from app.service import PredictionService


class CountingBackend:
    def __init__(self):
        self.seen = []

    def predict(self, texts):
        self.seen += texts
        return [Prediction("POSITIVE", len(text) / 100) for text in texts]


def test_evicts_the_least_recently_used_entry():
    cache = LRUCache(2)
    a, b, c = (Prediction("POSITIVE", score) for score in (0.7, 0.8, 0.9))
    cache.put("a", a)
    cache.put("b", b)
    assert cache.get("a") == a
    cache.put("c", c)
    assert cache.get("b") is None
    assert (cache.get("a"), cache.get("c")) == (a, c)


def test_repeated_texts_reach_the_model_once_and_keep_their_order():
    backend = CountingBackend()
    stage = Stage(name="test", backend="fake", batch_items=4, cache_size=10)

    async def scenario():
        service = PredictionService(backend, stage, Metrics("test"))
        service.start()
        try:
            first = await service.predict(["a", "bbb", "a"])
            second = await service.predict(["cc", "bbb"])
        finally:
            await service.stop()
        return first, second

    first, second = asyncio.run(scenario())
    assert [p.score for p in first] == [0.01, 0.03, 0.01]
    assert [p.score for p in second] == [0.02, 0.03]
    assert sorted(backend.seen) == ["a", "bbb", "cc"]
