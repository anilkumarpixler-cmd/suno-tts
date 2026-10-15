import asyncio
import logging
import struct
import time
from dataclasses import dataclass, field

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from app.services.audio import story_path, wav_file, wav_fmt_chunk
from app.services.gpu_client import TUNNEL_HEADERS, get_client, gpu_base, gpu_ready_base, raise_for_gpu
from app.services.profiles import has_profile, run_on_gpu, start_enroll, voice_not_ready
from app.services.story_cache import cached_duration, estimate_duration, record_rate, save_story
from app.services.story_queue import Story, enqueue, make_story, streams_finished

logger = logging.getLogger("uvicorn.error")

router = APIRouter(prefix="/story", tags=["story"])

# A finished stream stays in memory briefly; afterwards the saved file serves it.
STREAM_KEEP_SECONDS = 60.0
# A live story is one WAV (mono 16-bit PCM) whose length isn't known yet: the RIFF and data
# sizes are 0xFFFFFFFF, and the player reads PCM until the connection ends. The GPU sends raw
# PCM; the WAV header is made here.
# The app's player (ExoPlayer on OkHttp) drops a connection that sends nothing for its read
# timeout and opens /stream again; a live stream can't resume, so it would restart from 0:00.
# Until the first audio arrives (GPU queue, profile load, first chunk), the stream sends the
# zero bytes of a JUNK chunk (not sound; players skip it) a few at a time. Once PCM flows, every
# byte is a sample, so nothing is sent between chunks: the app's patched 120 s read timeout
# (patches/expo-audio+57.0.5.patch, applied on install) covers the wait for the next chunk.
UNKNOWN_SIZE = 0xFFFFFFFF
JUNK_PADDING_BYTES = 4096
KEEPALIVE_SECONDS = 3.0
KEEPALIVE_BYTES = 16
DEFAULT_SAMPLE_RATE = 24000
STOPPED_FOR_ANOTHER_STORY = "stopped: another story started"


def stream_head() -> bytes:
    """Start of a live WAV, up to the JUNK chunk's (dripped) zero bytes."""
    return struct.pack("<4sI4s4sI", b"RIFF", UNKNOWN_SIZE, b"WAVE", b"JUNK", JUNK_PADDING_BYTES)


def stream_format(sample_rate: int) -> bytes:
    """After the JUNK padding: the PCM format and a data chunk of unknown size."""
    return wav_fmt_chunk(sample_rate) + struct.pack("<4sI", b"data", UNKNOWN_SIZE)


class Timeline:
    """`[timing]` lines for one story: ms since prepare_start (t) and since the previous event (dt).
    The first time of each event is kept for the summary the app's report triggers."""

    def __init__(self, cid: str, voice_id: str = "") -> None:
        self.cid = cid
        self.voice_id = voice_id
        self.start = self.last = time.perf_counter()
        self.events: dict[str, int] = {}
        _timelines[cid] = self
        while len(_timelines) > TIMELINES_KEPT:
            _timelines.pop(next(iter(_timelines)))

    def mark(self, event: str, detail: str = "") -> None:
        now = time.perf_counter()
        self.events.setdefault(event, int((now - self.start) * 1000))
        logger.info(
            "[timing] cid=%s %s t=+%dms dt=+%dms%s",
            self.cid, event, (now - self.start) * 1000, (now - self.last) * 1000,
            f" {detail}" if detail else "",
        )
        self.last = now


# Recent stories' timelines (cached ones too), for the summary once the app reports first sound.
_timelines: dict[str, Timeline] = {}
TIMELINES_KEPT = 50


class StoryBody(BaseModel):
    voice_id: str
    text: str
    language: str = "English"


class PrepareBody(BaseModel):
    items: list[StoryBody]


class AppTiming(BaseModel):
    """The app's side of one story start, in ms since the tap (its own clock)."""

    read_response_ms: int
    player_start_ms: int
    first_sound_ms: int
    cached: bool = False


@dataclass
class StreamJob:
    story: Story
    estimated: float
    timeline: Timeline
    buf: bytearray = field(default_factory=lambda: bytearray(stream_head()))
    # JUNK padding not yet in `buf`: dripped while waiting, the rest goes in before the first audio.
    padding_left: int = JUNK_PADDING_BYTES
    audio_bytes: int = 0
    sample_rate: int = DEFAULT_SAMPLE_RATE
    # Where the PCM starts in `buf` (0 until the first audio).
    pcm_start: int = 0
    cond: asyncio.Condition = field(default_factory=asyncio.Condition)
    finished: asyncio.Event = field(default_factory=asyncio.Event)
    error: str = ""
    # Stopped because the user picked another story: expected, not a failure.
    cancelled: bool = False
    task: asyncio.Task | None = None
    # The newest /stream connection; older ones close (one live stream per story).
    listener_seq: int = 0
    listeners: int = 0


_streams: dict[str, StreamJob] = {}


def audio_url(request: Request, cid: str) -> str:
    return f"{str(request.base_url).rstrip('/')}/v1/story/{cid}"


def ready_result(request: Request, cid: str, duration: float) -> dict:
    return {"ready": True, "cached": True, "id": cid, "audio_url": audio_url(request, cid), "duration": duration}


async def keep_alive(job: StreamJob) -> None:
    """Drips JUNK padding until the first audio byte (see JUNK_PADDING_BYTES)."""
    while True:
        await asyncio.sleep(KEEPALIVE_SECONDS)
        async with job.cond:
            if job.audio_bytes or job.finished.is_set() or job.padding_left <= 0:
                return
            step = min(KEEPALIVE_BYTES, job.padding_left)
            job.buf += bytes(step)
            job.padding_left -= step
            job.cond.notify_all()
        job.timeline.mark("keep_alive", "no audio yet")


async def run_stream(job: StreamJob) -> None:
    """Follows the GPU's live PCM into a WAV in memory (for listeners), then into the story cache.
    One GPU connection per story: every chunk arrives on it, in order."""
    story = job.story
    timeline = job.timeline
    keeper = asyncio.create_task(keep_alive(job))

    async def call(base: str) -> None:
        timeline.mark("gpu_request_sent")
        async with get_client().stream(
            "POST",
            f"{base}/v1/story/stream",
            data={"voice_id": story.voice_id, "text": story.text, "language": story.language, "trace": story.cid},
            headers=TUNNEL_HEADERS,
        ) as response:
            if response.status_code >= 400:
                await response.aread()
            raise_for_gpu(response)
            timeline.mark("gpu_stream_open")
            sample_rate = int(response.headers.get("x-sample-rate") or DEFAULT_SAMPLE_RATE)
            # When the audio received so far runs out for a listener playing from the first block
            # in real time: a block arriving later means the GPU (or the tunnel) left a gap.
            runs_out = 0.0
            stalls = 0
            async for data in response.aiter_bytes():
                now = time.perf_counter()
                if runs_out and now > runs_out + 0.5:
                    stalls += 1
                    timeline.mark("gpu_block_late", f"gap={now - runs_out:.1f}s stalls={stalls}")
                runs_out = max(runs_out, now) + len(data) / 2 / sample_rate
                async with job.cond:
                    if not job.audio_bytes:
                        # The rest of the JUNK padding, the format, then the PCM.
                        job.buf += bytes(job.padding_left)
                        job.padding_left = 0
                        job.sample_rate = sample_rate
                        job.buf += stream_format(sample_rate)
                        job.pcm_start = len(job.buf)
                    job.buf += data
                    job.audio_bytes += len(data)
                    job.cond.notify_all()
                if job.audio_bytes == len(data):
                    timeline.mark("first_audio_received", f"bytes={len(data)}")

    try:
        await run_on_gpu(story.voice, call, on_ready=lambda: timeline.mark("prepare_complete"))
        if not job.audio_bytes:
            raise HTTPException(502, "Story produced no audio")
        # The saved file: the same PCM under a header with its exact sizes.
        pcm = bytes(job.buf[job.pcm_start:job.pcm_start + job.audio_bytes // 2 * 2])
        duration = save_story(story.cid, story.voice_id, wav_file(pcm, job.sample_rate), len(pcm) / 2 / job.sample_rate)
        record_rate(story.voice_id, story.text, duration)
        timeline.mark("generation_complete", f"audio={duration:.1f}s bytes={job.audio_bytes}")
    except asyncio.CancelledError:
        job.cancelled = True
        job.error = STOPPED_FOR_ANOTHER_STORY
        if job.audio_bytes:
            # The user heard part of it and may come back: it is read in the background once
            # the GPU is free, so "Continue listening" plays the saved file instead of waiting.
            enqueue(story)
        raise
    except HTTPException as error:
        job.error = str(error.detail)
    except Exception as error:
        logger.exception("[stream] cid=%s failed", story.cid)
        job.error = f"Story failed: {error}"
    finally:
        keeper.cancel()
        async with job.cond:
            job.finished.set()
            job.cond.notify_all()
        if job.cancelled:
            timeline.mark("stream_cancelled", "reason=another story started")
        elif job.error:
            logger.warning("[stream] cid=%s failed: %s", story.cid, job.error)
        streams_finished.pop(story.cid, None)
        keep = 5.0 if job.error else STREAM_KEEP_SECONDS
        asyncio.get_running_loop().call_later(keep, _streams.pop, story.cid, None)


def stop_other_streams(cid: str) -> None:
    """The newest story gets the GPU alone: a story the user left stops generating
    (the GPU finishes its current chunk, then drops it) instead of sharing the GPU."""
    for other in list(_streams.values()):
        if other.story.cid == cid or other.task is None or other.finished.is_set():
            continue
        logger.info("[stream] cid=%s stopping: another story started", other.story.cid)
        other.task.cancel()


@router.post("/read")
async def read_story(body: StoryBody, request: Request):
    """Cached story audio at once; otherwise a live stream that starts after the first sentence."""
    story = make_story(body.text, body.language, body.voice_id)
    timeline = Timeline(story.cid, story.voice_id)
    timeline.mark("prepare_start", f"voice_id={story.voice_id} chars={len(story.text)}")
    duration = cached_duration(story.cid)
    if duration is not None:
        timeline.mark("prepare_complete", "cached file")
        return ready_result(request, story.cid, duration)
    # Story playback only runs TTS on a saved profile: an unready narrator is not cloned here
    # (its enroll runs in the background), and a GPU known to be down fails at once.
    if not has_profile(story.voice_id):
        start_enroll(story.voice_id)
        raise voice_not_ready(story.voice)
    await gpu_ready_base()

    job = _streams.get(story.cid)
    if job is None or job.error:
        stop_other_streams(story.cid)
        job = StreamJob(story, estimate_duration(story.voice_id, story.text), timeline)
        _streams[story.cid] = job
        streams_finished[story.cid] = job.finished
        job.task = asyncio.create_task(run_stream(job))
    else:
        timeline.mark("prepare_complete", "live stream already running (reused)")

    return {
        "ready": False,
        "cached": False,
        "id": story.cid,
        "stream_url": f"{audio_url(request, story.cid)}/stream",
        "audio_url": audio_url(request, story.cid),
        "estimated_duration": job.estimated,
    }


@router.post("/prepare")
async def prepare_stories(body: PrepareBody):
    """Reads stories in the background (in order) so a later narrator pick is instant."""
    ready: list[str] = []
    if not gpu_base():
        return {"ready": ready}
    for item in body.items:
        try:
            story = make_story(item.text, item.language, item.voice_id)
        except HTTPException:
            continue
        if not has_profile(story.voice_id):
            continue
        if cached_duration(story.cid) is not None:
            ready.append(item.voice_id)
        elif story.cid not in _streams:
            enqueue(story)
    return {"ready": ready}


async def gpu_timing(cid: str) -> dict:
    base = gpu_base()
    if not base:
        return {}
    try:
        response = await get_client().get(f"{base}/v1/story/{cid}/timing", headers=TUNNEL_HEADERS, timeout=5.0)
        return response.json() if response.status_code == 200 else {}
    except Exception:
        return {}


def _row(label: str, ms: int | None, note: str = "") -> str:
    value = "     -" if ms is None else f"{ms:6d} ms"
    return f"\n  {label:<40}{value}{f'   {note}' if note else ''}"


@router.post("/{cid}/timing")
async def report_timing(cid: str, body: AppTiming):
    """The app reports when the first sound played; logs the whole tap -> first sound chain."""
    timeline = _timelines.get(cid)
    pc = timeline.events if timeline else {}
    gpu = {} if body.cached else await gpu_timing(cid)

    def between(start: str, end: str) -> int | None:
        return pc[end] - pc[start] if start in pc and end in pc else None

    text = f"[timing] SUMMARY cid={cid} voice={timeline.voice_id if timeline else '?'} cached={body.cached}"
    text += _row("tap -> /read response (app)", body.read_response_ms)
    if not body.cached:
        text += _row("request -> gpu_request_sent (PC)", pc.get("gpu_request_sent"))
        text += _row("gpu_request_sent -> gpu_stream_open", between("gpu_request_sent", "gpu_stream_open"), "tunnel + GPU setup")
        if gpu:
            text += _row("  GPU: request -> profile ready", gpu.get("profile_ready"))
            text += _row("  GPU: wait for GPU lock", gpu.get("lock_wait_ms"), "busy with other work")
            text += _row(
                "  GPU: chunk 1 TTS (model)", gpu.get("chunk1_model_ms"),
                f"{gpu.get('chunk1_chars', '?')} chars -> {gpu.get('chunk1_audio_s', '?')} s audio",
            )
            text += _row("  GPU: request -> first sound ready", gpu.get("first_sound_ready"))
            text += _row("  GPU: request -> first audio bytes", gpu.get("first_audio_bytes"))
        text += _row("gpu_stream_open -> first_audio_received", between("gpu_stream_open", "first_audio_received"))
        text += _row("request -> first_audio_received (PC)", pc.get("first_audio_received"))
        text += _row("first_audio_received -> first_audio_sent", between("first_audio_received", "first_audio_sent"), "PC -> phone")
    text += _row("/read response -> player started (app)", body.player_start_ms - body.read_response_ms)
    text += _row("player started -> first sound (app)", body.first_sound_ms - body.player_start_ms, "+/-250 ms")
    text += _row("TOTAL tap -> first sound", body.first_sound_ms)
    logger.info(text)
    return {"ok": True}


@router.get("/{cid}/stream")
async def stream_story(cid: str, request: Request):
    job = _streams.get(cid)
    if job is None:
        path = story_path(cid)
        if path is None:
            raise HTTPException(404, "Audio not found")
        logger.info("[stream] cid=%s stream_open saved file", cid)
        return FileResponse(path, media_type="audio/wav")

    client = f"range={request.headers.get('range', '-')} ua={request.headers.get('user-agent', '-')}"

    async def body():
        # Every listener replays from byte 0, then follows the live story. The app has one
        # player, so the newest connection is the live one: an older one (a player retry, a
        # re-opened track) is closed, and a story never has two live streams.
        async with job.cond:
            job.listener_seq += 1
            listener = job.listener_seq
            open_before = job.listeners
            job.listeners += 1
            job.cond.notify_all()
        job.timeline.mark("stream_open", f"listener={listener} open_before={open_before} {client}")
        pos = 0
        audio_sent = False
        reason = "client_disconnect"
        try:
            while True:
                async with job.cond:
                    while pos >= len(job.buf) and not job.finished.is_set() and job.listener_seq == listener:
                        await job.cond.wait()
                    if job.listener_seq != listener:
                        reason = "superseded"
                        break
                    data = bytes(job.buf[pos:])
                    done = job.finished.is_set()
                if data:
                    pos += len(data)
                    yield data
                    if not audio_sent and job.pcm_start and pos > job.pcm_start:
                        audio_sent = True
                        job.timeline.mark("first_audio_sent", f"listener={listener}")
                elif done:
                    reason = "cancelled" if job.cancelled else ("failed" if job.error else "done")
                    break
        finally:
            job.listeners -= 1
            job.timeline.mark("stream_closed", f"listener={listener} reason={reason} bytes={pos}")

    return StreamingResponse(body(), media_type="audio/wav", headers={"Cache-Control": "no-store"})


@router.get("/{cid}/status")
async def story_status(cid: str, request: Request):
    job = _streams.get(cid)
    if job is not None and not job.finished.is_set():
        return {"done": False, "error": None}
    if job is not None and job.error:
        return {"done": True, "error": job.error, "cancelled": job.cancelled}
    duration = cached_duration(cid)
    if duration is None:
        return {"done": True, "error": "Story audio not found"}
    return {"done": True, "error": None, "audio_url": audio_url(request, cid), "duration": duration}


@router.get("/{cid}")
def get_story_audio(cid: str):
    path = story_path(cid)
    if path is None:
        raise HTTPException(404, "Audio not found")
    return FileResponse(path, media_type="audio/wav", filename=path.name)
