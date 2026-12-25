import asyncio
import random
import time

import pytest

from app.batcher import Batcher


def run_with(batcher, scenario):
    async def main():
        batcher.start()
        try:
            return await scenario()
        finally:
            await batcher.stop()

    return asyncio.run(asyncio.wait_for(main(), 20))


@pytest.mark.parametrize(("wait_ms", "workers"), [(0, 1), (5, 1), (0, 4), (5, 4)])
def test_responses_are_never_mixed_up(wait_ms, workers):
    sizes = []

    def echo(texts):
        sizes.append(len(texts))
        time.sleep(random.uniform(0, 0.003))
        return [f"answer to {text}" for text in texts]

    batcher = Batcher(echo, max_items=8, wait_ms=wait_ms, workers=workers)

    async def request(i):
        await asyncio.sleep(random.uniform(0, 0.05))
        texts = [f"{i}-{j}" for j in range(random.randint(1, 12))]
        return texts, await batcher.submit(texts)

    async def scenario():
        return await asyncio.gather(*(request(i) for i in range(500)))

    for texts, answers in run_with(batcher, scenario):
        assert answers == [f"answer to {text}" for text in texts]
    assert max(sizes) == 8


def test_failed_batch_does_not_stop_the_queue():
    def predict(texts):
        if "bad" in texts:
            raise RuntimeError("model failed")
        return texts

    batcher = Batcher(predict, max_items=4, wait_ms=0)

    async def scenario():
        with pytest.raises(RuntimeError, match="model failed"):
            await batcher.submit(["bad"])
        return await batcher.submit(["good"])

    assert run_with(batcher, scenario) == ["good"]


def test_wait_groups_requests_that_arrive_close_together():
    sizes = []

    def predict(texts):
        sizes.append(len(texts))
        return texts

    batcher = Batcher(predict, max_items=8, wait_ms=300)

    async def scenario():
        first = asyncio.create_task(batcher.submit(["a"]))
        await asyncio.sleep(0.02)
        second = asyncio.create_task(batcher.submit(["b"]))
        return await asyncio.gather(first, second)

    assert run_with(batcher, scenario) == [["a"], ["b"]]
    assert sizes == [2]


def test_cancelled_request_does_not_affect_others():
    def predict(texts):
        time.sleep(0.02)
        return texts

    batcher = Batcher(predict, max_items=2, wait_ms=0)

    async def scenario():
        tasks = [asyncio.create_task(batcher.submit([str(i)])) for i in range(6)]
        await asyncio.sleep(0.01)
        tasks[3].cancel()
        return await asyncio.gather(*tasks, return_exceptions=True)

    results = run_with(batcher, scenario)
    assert isinstance(results.pop(3), asyncio.CancelledError)
    assert results == [["0"], ["1"], ["2"], ["4"], ["5"]]
