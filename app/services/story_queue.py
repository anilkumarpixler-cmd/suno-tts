"""Background pre-reading: one story at a time on the GPU, a tapped story jumps the queue."""

import asyncio
import itertools
import logging
import time
from dataclasses import dataclass

from fastapi import HTTPException

from app.services.gpu_client import TUNNEL_HEADERS, get_client, raise_for_gpu
from app.services.profiles import find_voice, run_on_gpu
from app.services.story_cache import cached_duration, record_rate, save_story, story_cache_id

logger = logging.getLogger("uvicorn.error")

# The app sends /read (tapped story) and /prepare (next story) in the same tick: a background
# read waits this long, and starts only if no live stream began meanwhile, so the GPU never
# runs a background piece while the tapped story waits for its first audio.
PREPARE_GRACE_SECONDS = 1.5


@dataclass
class Story:
    text: str
    language: str
    voice: dict
    cid: str

    @property
    def voice_id(self) -> str:
        return str(self.voice["id"])


@dataclass
class Job:
    story: Story
    future: asyncio.Future
    started: bool = False


_jobs: dict[str, Job] = {}
# cid -> set when a live stream of it ends; the worker waits instead of reading it twice.
streams_finished: dict[str, asyncio.Event] = {}
_queue: asyncio.PriorityQueue | None = None
_worker: asyncio.Task | None = None
_seq = itertools.count()


def make_story(text: str, language: str, voice_id: str) -> Story:
    story = text.strip()
    if not story:
        raise HTTPException(400, "Text is required")
    if not voice_id.strip():
        raise HTTPException(400, "voice_id is required")
    language = language or "English"
    return Story(story, language, find_voice(voice_id), story_cache_id(voice_id, language, story))


async def read_on_gpu(story: Story) -> float:
    """Whole story as one WAV from the GPU's /v1/story/read, saved to the PC cache."""
    started = time.perf_counter()

    async def call(base: str) -> tuple[bytes, float]:
        response = await get_client().post(
            f"{base}/v1/story/read",
            data={"voice_id": story.voice_id, "text": story.text, "language": story.language},
            headers=TUNNEL_HEADERS,
        )
        raise_for_gpu(response)
        if not response.content:
            raise HTTPException(502, "Story produced no audio")
        return response.content, float(response.headers.get("x-duration") or 0)

    audio, duration = await run_on_gpu(story.voice, call)
    duration = save_story(story.cid, story.voice_id, audio, duration)
    record_rate(story.voice_id, story.text, duration)
    logger.info(
        "[story] cid=%s voice=%s audio=%.1fs took=%.1fs",
        story.cid, story.voice_id, duration, time.perf_counter() - started,
    )
    return duration


def _pending_streams() -> list[asyncio.Event]:
    return [event for event in streams_finished.values() if not event.is_set()]


async def wait_streams_idle() -> None:
    """Background reads only run while no live story is generating, so a tapped story
    never shares the GPU with pre-reading. Idle means idle for PREPARE_GRACE_SECONDS: a
    story tapped together with /prepare, or right after a stream ends, still goes first."""
    while True:
        pending = _pending_streams()
        if pending:
            await pending[0].wait()
            continue
        await asyncio.sleep(PREPARE_GRACE_SECONDS)
        if not _pending_streams():
            return


def _get_queue() -> asyncio.PriorityQueue:
    global _queue
    if _queue is None:
        _queue = asyncio.PriorityQueue()
    return _queue


async def _work() -> None:
    queue = _get_queue()
    while True:
        _, _, cid = await queue.get()
        job = _jobs.get(cid)
        if job is None or job.started:
            continue
        job.started = True
        try:
            # Also covers a live stream of this same story: it is read once, not twice.
            await wait_streams_idle()
            duration = cached_duration(cid)
            if duration is None:
                logger.info("[story] cid=%s background read start (no live stream)", cid)
                duration = await read_on_gpu(job.story)
            job.future.set_result(duration)
        except HTTPException as error:
            logger.warning("[story] cid=%s failed: %s", cid, error.detail)
            job.future.set_exception(error)
        except Exception as error:
            logger.exception("[story] cid=%s failed", cid)
            job.future.set_exception(HTTPException(500, f"Story failed: {error}"))
        finally:
            _jobs.pop(cid, None)


def enqueue(story: Story, urgent: bool = False) -> Job:
    """Queues a story once per cid; `urgent` (the user is waiting) jumps to the front."""
    global _worker
    job = _jobs.get(story.cid)
    if job is None:
        future = asyncio.get_running_loop().create_future()
        # Nobody awaits most background jobs: read the error so asyncio doesn't log it.
        future.add_done_callback(lambda done: done.cancelled() or done.exception())
        job = Job(story, future)
        _jobs[story.cid] = job
    elif not urgent or job.started:
        return job
    _get_queue().put_nowait((0 if urgent else 1, next(_seq), story.cid))
    if _worker is None or _worker.done():
        _worker = asyncio.create_task(_work())
    return job
