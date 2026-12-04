import asyncio

import pytest
import redis
import redis.asyncio as aioredis

from app.core.redis import REDIS_URL
from app.services import gpu_queue

TEST_PREFIX = "test:gpuq"


def _redis_up() -> bool:
    if not REDIS_URL:
        return False
    try:
        return bool(redis.from_url(REDIS_URL, socket_connect_timeout=1).ping())
    except Exception:
        return False


@pytest.fixture(params=["memory", pytest.param("redis", marks=pytest.mark.skipif(not _redis_up(), reason="Redis not reachable"))])
def make_queue(request):
    """Builds the queue inside the test's event loop; Redis keys are removed after."""
    clients = []

    def build():
        if request.param == "memory":
            return gpu_queue.MemoryQueue()
        client = aioredis.from_url(REDIS_URL, decode_responses=True)
        clients.append(client)
        return gpu_queue.RedisQueue(client, TEST_PREFIX)

    yield build
    if request.param == "redis":
        sync = redis.from_url(REDIS_URL)
        keys = list(sync.scan_iter(f"{TEST_PREFIX}:*"))
        if keys:
            sync.delete(*keys)


def _push(queue, job, priority):
    queue.push(job, priority, gpu_queue.next_score(), {"text": job})


def test_priority_first_then_first_come(make_queue) -> None:
    async def scenario():
        queue = make_queue()
        _push(queue, "active-a", 2)
        _push(queue, "prefetch", 1)
        _push(queue, "active-b", 2)
        _push(queue, "first", 0)
        taken = [await queue.take((0, 1, 2)) for _ in range(5)]
        assert taken == [("first", 0), ("prefetch", 1), ("active-a", 2), ("active-b", 2), None]

    asyncio.run(scenario())


def test_gpu_without_prefetch_skips_them(make_queue) -> None:
    async def scenario():
        queue = make_queue()
        _push(queue, "prefetch", 1)
        _push(queue, "active", 2)
        assert await queue.take((0, 2)) == ("active", 2)
        assert await queue.take((0, 2)) is None
        assert await queue.take((0, 1, 2)) == ("prefetch", 1)

    asyncio.run(scenario())


def test_removed_job_is_never_taken(make_queue) -> None:
    async def scenario():
        queue = make_queue()
        _push(queue, "a", 2)
        _push(queue, "b", 2)
        queue.remove("a", 2)
        assert await queue.take((0, 1, 2)) == ("b", 2)
        assert await queue.take((0, 1, 2)) is None

    asyncio.run(scenario())


def test_two_gpus_never_take_the_same_job(make_queue) -> None:
    async def scenario():
        queue = make_queue()
        for n in range(20):
            _push(queue, f"job-{n}", 2)
        taken = await asyncio.gather(*(queue.take((0, 1, 2)) for _ in range(25)))
        jobs = [entry[0] for entry in taken if entry]
        assert sorted(jobs) == sorted(f"job-{n}" for n in range(20))

    asyncio.run(scenario())


def test_clear_empties_the_queue(make_queue) -> None:
    async def scenario():
        queue = make_queue()
        _push(queue, "a", 0)
        await queue.take(())  # flushes the writes
        await queue.clear()
        assert await queue.take((0, 1, 2)) is None

    asyncio.run(scenario())


def test_split_job_id() -> None:
    assert gpu_queue.split_job_id(gpu_queue.job_id("ab12", 7)) == ("ab12", 7)
