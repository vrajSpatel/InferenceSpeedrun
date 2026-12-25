import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from app.backends import Prediction

PredictBatch = Callable[[list[str]], list[Prediction]]


class Batcher:
    def __init__(self, predict: PredictBatch, max_items: int, wait_ms: float, workers: int = 1):
        self.predict = predict
        self.max_items = max_items
        self.wait_seconds = wait_ms / 1000
        self.workers = workers
        self.queue: asyncio.Queue[tuple[str, asyncio.Future]] = asyncio.Queue()
        self.executor = ThreadPoolExecutor(workers, thread_name_prefix="model")
        self.tasks: list[asyncio.Task] = []

    def start(self):
        self.tasks = [asyncio.create_task(self._work()) for _ in range(self.workers)]

    async def stop(self):
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        while not self.queue.empty():
            _, future = self.queue.get_nowait()
            future.cancel()
        self.executor.shutdown()

    async def submit(self, texts: list[str]) -> list[Prediction]:
        loop = asyncio.get_running_loop()
        futures = [loop.create_future() for _ in texts]
        for item in zip(texts, futures, strict=True):
            self.queue.put_nowait(item)
        return await asyncio.gather(*futures)

    async def _collect(self) -> list[tuple[str, asyncio.Future]]:
        batch = [await self.queue.get()]
        deadline = asyncio.get_running_loop().time() + self.wait_seconds
        try:
            while len(batch) < self.max_items:
                if not self.queue.empty():
                    batch.append(self.queue.get_nowait())
                    continue
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    break
                try:
                    batch.append(await asyncio.wait_for(self.queue.get(), remaining))
                except TimeoutError:
                    break
        except asyncio.CancelledError:
            for _, future in batch:
                future.cancel()
            raise
        return [(text, future) for text, future in batch if not future.done()]

    async def _work(self):
        loop = asyncio.get_running_loop()
        while True:
            batch = await self._collect()
            if not batch:
                continue
            texts = [text for text, _ in batch]
            futures = [future for _, future in batch]
            try:
                predictions = await loop.run_in_executor(self.executor, self.predict, texts)
                pairs = list(zip(futures, predictions, strict=True))
            except asyncio.CancelledError:
                for future in futures:
                    future.cancel()
                raise
            except Exception as error:
                for future in futures:
                    if not future.done():
                        future.set_exception(error)
                continue
            for future, prediction in pairs:
                if not future.done():
                    future.set_result(prediction)
