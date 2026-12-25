import asyncio
from concurrent.futures import ThreadPoolExecutor

from app.backends import Backend, Prediction
from app.batcher import Batcher
from app.cache import LRUCache
from app.config import Stage
from app.metrics import Metrics


class OneAtATime:
    def __init__(self, backend: Backend):
        self.backend = backend
        self.executor = ThreadPoolExecutor(1, thread_name_prefix="model")

    def start(self):
        pass

    async def stop(self):
        self.executor.shutdown()

    async def submit(self, texts: list[str]) -> list[Prediction]:
        return await asyncio.get_running_loop().run_in_executor(
            self.executor, self._predict_each, texts
        )

    def _predict_each(self, texts: list[str]) -> list[Prediction]:
        return [self.backend.predict([text])[0] for text in texts]


class PredictionService:
    def __init__(self, backend: Backend, stage: Stage, metrics: Metrics):
        self.metrics = metrics
        self.cache = LRUCache(stage.cache_size) if stage.cache_size else None
        if stage.batching:
            self.runner = Batcher(
                self._predict_batch, stage.batch_items, stage.batch_wait_ms, stage.batch_workers
            )
        else:
            self.runner = OneAtATime(backend)
        self.backend = backend

    def _predict_batch(self, texts: list[str]) -> list[Prediction]:
        self.metrics.record_batch(len(texts))
        return self.backend.predict(texts)

    def start(self):
        self.runner.start()

    async def stop(self):
        await self.runner.stop()

    async def predict(self, texts: list[str]) -> list[Prediction]:
        if self.cache is None:
            return await self.runner.submit(texts)

        found = {}
        for text in dict.fromkeys(texts):
            if (prediction := self.cache.get(text)) is not None:
                found[text] = prediction
        missing = [text for text in dict.fromkeys(texts) if text not in found]
        self.metrics.record_cache(hits=len(found), misses=len(missing))
        if missing:
            for text, prediction in zip(missing, await self.runner.submit(missing), strict=True):
                self.cache.put(text, prediction)
                found[text] = prediction
        return [found[text] for text in texts]
