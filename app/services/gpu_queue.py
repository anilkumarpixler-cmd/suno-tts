"""The GPU queue's waiting line: which chunk a free GPU makes next.

Two backends with the same calls, picked at startup (story_stream.use_redis_queue):
- MemoryQueue: in this process (no REDIS_URL, or Redis down).
- RedisQueue: in Redis, so it survives in one place every server can see. One sorted set per
  priority (`gpu:queue:0|1|2`), member = job id `<story key>:<chunk index>`, score = when it was
  queued (first come first served inside a priority). Each job's data is in `gpu:job:<id>`, so a
  separate GPU worker can make it later.

Only the line is here. Who waits on a chunk (its asyncio future) stays in story_stream: a popped
id is checked there, so a job cancelled or moved to another priority meanwhile is just skipped.

push/remove/started/done are sync (story_stream calls them without awaiting, so queue order never
depends on timing). The Redis backend sends them in order from one background task; `take` waits
until everything sent before it is in Redis.
"""

from __future__ import annotations

import asyncio
import bisect
import time
from collections.abc import Callable, Iterable
from typing import Any

import redis.asyncio as aioredis

_last_score = 0


def next_score() -> int:
    """Queue time in ns, strictly increasing in this process: the order inside a priority."""
    global _last_score
    _last_score = max(_last_score + 1, time.time_ns())
    return _last_score


def job_id(story_key: str, index: int) -> str:
    return f"{story_key}:{index}"


def split_job_id(value: str) -> tuple[str, int]:
    story_key, index = value.rsplit(":", 1)
    return story_key, int(index)


class MemoryQueue:
    shared = False

    def __init__(self) -> None:
        # (priority, score, job id), kept sorted.
        self._entries: list[tuple[int, int, str]] = []

    def push(self, job: str, priority: int, score: int, data: dict[str, Any] | None = None) -> None:
        bisect.insort(self._entries, (priority, score, job))

    def remove(self, job: str, priority: int) -> None:
        self._entries = [entry for entry in self._entries if not (entry[2] == job and entry[0] == priority)]

    def started(self, job: str) -> None:
        pass

    def done(self, job: str) -> None:
        pass

    async def take(self, priorities: Iterable[int]) -> tuple[str, int] | None:
        allowed = set(priorities)
        for position, (priority, _, job) in enumerate(self._entries):
            if priority in allowed:
                del self._entries[position]
                return job, priority
        return None

    async def clear(self) -> None:
        self._entries.clear()


class RedisQueue:
    shared = True

    def __init__(
        self,
        client: aioredis.Redis,
        prefix: str = "gpu",
        on_fail: Callable[[RedisQueue, Exception], None] | None = None,
    ) -> None:
        self._client = client
        self._prefix = prefix
        self._on_fail = on_fail
        self._ops: asyncio.Queue[tuple] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._writer: asyncio.Task[None] | None = None
        self.failed = False

    def _line(self, priority: int) -> str:
        return f"{self._prefix}:queue:{priority}"

    def _data(self, job: str) -> str:
        return f"{self._prefix}:job:{job}"

    def _send(self, *op: Any) -> None:
        if self.failed:
            return
        loop = asyncio.get_running_loop()
        if self._ops is None or self._loop is not loop:
            # First use, or a new event loop (tests): the queue and writer belong to one loop.
            self._ops = asyncio.Queue()
            self._loop = loop
            self._writer = None
        if self._writer is None or self._writer.done():
            self._writer = loop.create_task(self._write())
        self._ops.put_nowait(op)

    def _fail(self, error: Exception) -> None:
        if self.failed:
            return
        self.failed = True
        if self._on_fail is not None:
            self._on_fail(self, error)

    async def _write(self) -> None:
        assert self._ops is not None
        while True:
            op = await self._ops.get()
            try:
                if not self.failed:
                    await self._apply(op)
            except Exception as error:  # noqa: BLE001 — reported once, then the memory queue takes over
                self._fail(error)
            finally:
                self._ops.task_done()

    async def _apply(self, op: tuple) -> None:
        kind = op[0]
        if kind == "push":
            _, job, priority, score, data = op
            async with self._client.pipeline(transaction=True) as pipe:
                pipe.hset(self._data(job), mapping={**data, "priority": priority, "state": "queued"})
                pipe.zadd(self._line(priority), {job: score})
                await pipe.execute()
        elif kind == "remove":
            _, job, priority = op
            async with self._client.pipeline(transaction=True) as pipe:
                pipe.zrem(self._line(priority), job)
                pipe.delete(self._data(job))
                await pipe.execute()
        elif kind == "started":
            await self._client.hset(self._data(op[1]), "state", "started")
        elif kind == "done":
            await self._client.delete(self._data(op[1]))

    def push(self, job: str, priority: int, score: int, data: dict[str, Any] | None = None) -> None:
        self._send("push", job, priority, score, data or {})

    def remove(self, job: str, priority: int) -> None:
        self._send("remove", job, priority)

    def started(self, job: str) -> None:
        self._send("started", job)

    def done(self, job: str) -> None:
        self._send("done", job)

    async def take(self, priorities: Iterable[int]) -> tuple[str, int] | None:
        if self.failed:
            return None
        try:
            if self._ops is not None and self._loop is asyncio.get_running_loop():
                # Everything queued before this call is in Redis first.
                await self._ops.join()
            for priority in priorities:
                # Atomic: two GPU loops (or servers) never get the same job.
                popped = await self._client.zpopmin(self._line(priority))
                if popped:
                    member = popped[0][0]
                    return (member.decode() if isinstance(member, bytes) else member), priority
        except Exception as error:  # noqa: BLE001
            self._fail(error)
        return None

    async def clear(self) -> None:
        keys = [key async for key in self._client.scan_iter(f"{self._prefix}:*")]
        if keys:
            await self._client.delete(*keys)
