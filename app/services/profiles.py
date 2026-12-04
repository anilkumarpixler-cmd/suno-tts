"""Narrator voice profiles: the recording is cloned once, then only the .pt is reused."""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TypeVar

import httpx
from fastapi import HTTPException

from app.services.gpu_client import (
    TUNNEL_HEADERS,
    VoiceNotLoaded,
    assert_gpu_worker,
    get_client,
    gpu_base,
    gpu_has_voice,
    gpu_ready_base,
    gpu_voice_ids,
    mark_gpu_down,
    monitor_sleep,
    note_gpu_voice,
    probe_gpu,
    raise_for_gpu,
    unreachable,
)
from app.services.audio import reference_clip
from app.services.story_cache import delete_voice_stories
from app.store import DATA_DIR, RECORDINGS_DIR, load_voices

logger = logging.getLogger("uvicorn.error")

PROFILES_DIR = DATA_DIR / "profiles"
# A narrator whose cloning failed (not just "GPU offline") is tried again at most this often.
ENROLL_RETRY_SECONDS = 300.0
WAITING_FOR_GPU = "Waiting for the GPU"

# Narrator lifecycle: cloning -> saving_profile -> loading_gpu -> ready, or error.
# Only a ready narrator (its .pt saved, loaded on the GPU) is used for stories.
CLONING = "cloning"
SAVING_PROFILE = "saving_profile"
LOADING_GPU = "loading_gpu"
READY = "ready"
ERROR = "error"

T = TypeVar("T")

_locks: dict[str, asyncio.Lock] = {}
# voice_id -> (stage, error) while enrolling or after it failed; a saved .pt alone means ready.
_enroll_state: dict[str, tuple[str, str]] = {}
_enroll_tasks: dict[str, asyncio.Task] = {}
_enroll_failed_at: dict[str, float] = {}


class GpuUnavailable(Exception):
    """Enroll could not start: the GPU is offline. The monitor enrolls once it is back."""


def find_voice(voice_id: str) -> dict:
    voice = next((item for item in load_voices() if item["id"] == voice_id), None)
    if not voice:
        raise HTTPException(404, "Voice not found")
    return voice


def resolve_prompt(voice: dict) -> Path:
    candidates: list[Path] = []
    file_path = voice.get("file_path")
    if file_path:
        stored = Path(file_path)
        candidates.append(stored)
        candidates.append(RECORDINGS_DIR / stored.name)
    voice_id = str(voice.get("id") or "")
    if voice_id:
        candidates.extend(RECORDINGS_DIR.glob(f"{voice_id}.*"))
    seen: set[str] = set()
    for path in candidates:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        if path.exists() and path.stat().st_size > 0:
            return path
    raise HTTPException(404, "Recording file missing")


def profile_path(voice_id: str) -> Path:
    return PROFILES_DIR / f"{voice_id}.pt"


def has_profile(voice_id: str) -> bool:
    path = profile_path(voice_id)
    return path.exists() and path.stat().st_size > 0


def delete_profile(voice_id: str) -> None:
    profile_path(voice_id).unlink(missing_ok=True)
    # Older versions kept a recording "rev" next to the profile.
    profile_path(voice_id).with_suffix(".json").unlink(missing_ok=True)
    _enroll_state.pop(voice_id, None)
    _enroll_failed_at.pop(voice_id, None)


def voice_state(voice_id: str) -> tuple[str, str]:
    """(stage, error) for the app: Preparing voice… until the profile is usable."""
    stage = _enroll_state.get(voice_id)
    if stage and stage[0] != READY:
        return stage
    if has_profile(voice_id):
        return READY, ""
    # Not enrolled yet: the monitor enrolls it as soon as the GPU is up.
    return CLONING, "" if gpu_base() else WAITING_FOR_GPU


def is_ready(voice_id: str) -> bool:
    return voice_state(voice_id)[0] == READY


def voice_not_ready(voice: dict) -> HTTPException:
    name = str(voice.get("name") or "This narrator")
    stage, error = voice_state(str(voice["id"]))
    if stage == ERROR:
        return HTTPException(409, f"{name}'s voice could not be prepared: {error}")
    return HTTPException(409, f"{name}'s voice is still being prepared. Try again in a moment.")


async def enroll(voice: dict) -> None:
    """The only time a recording goes to the GPU: once per narrator (or an explicit re-enroll)."""
    voice_id = voice["id"]
    started = time.perf_counter()
    _enroll_state[voice_id] = (CLONING, "")
    try:
        base = await assert_gpu_worker()
    except HTTPException as error:
        raise GpuUnavailable(error.detail) from error
    prompt = resolve_prompt(voice)
    name, clip = await asyncio.to_thread(reference_clip, prompt)
    clipped = time.perf_counter()
    logger.info("[voice] Creating profile voice_id=%s (%d KB sent)", voice_id, len(clip) // 1024)
    try:
        response = await get_client().post(
            f"{base}/v1/voices/enroll",
            data={"voice_id": voice_id},
            files={"audio": (name, clip, "application/octet-stream")},
            headers=TUNNEL_HEADERS,
        )
    except httpx.RequestError as error:
        mark_gpu_down()
        raise GpuUnavailable(unreachable().detail) from error
    raise_for_gpu(response)
    if not response.content:
        raise HTTPException(502, "Enroll returned no voice profile")
    cloned = time.perf_counter()

    _enroll_state[voice_id] = (SAVING_PROFILE, "")
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    tmp = profile_path(voice_id).with_suffix(".tmp")
    tmp.write_bytes(response.content)
    tmp.replace(profile_path(voice_id))
    delete_voice_stories(voice_id)
    saved = time.perf_counter()

    # The GPU keeps the narrator in memory after cloning; an older gpu_app doesn't say so.
    _enroll_state[voice_id] = (LOADING_GPU, "")
    if response.headers.get("x-voice-loaded") != "1":
        await push_profile(voice_id)
    note_gpu_voice(voice_id)
    loaded = time.perf_counter()

    _enroll_state[voice_id] = (READY, "")
    _enroll_failed_at.pop(voice_id, None)
    logger.info(
        "[timing] enroll voice_id=%s total=%dms (prepare clip=%dms, upload+clone=%dms [gpu clone=%ss], "
        "save profile=%dms, load on GPU=%dms) profile=%d KB",
        voice_id, (loaded - started) * 1000, (clipped - started) * 1000, (cloned - clipped) * 1000,
        response.headers.get("x-clone-seconds", "?"), (saved - cloned) * 1000, (loaded - saved) * 1000,
        len(response.content) // 1024,
    )


async def ensure_profile(voice: dict, force: bool = False) -> bool:
    """Clones only when the narrator has no saved profile (or `force`); True if it cloned.
    A saved .pt is never cloned again: every story reuses it."""
    lock = _locks.setdefault(voice["id"], asyncio.Lock())
    async with lock:
        if force or not has_profile(voice["id"]):
            await enroll(voice)
            return True
        return False


async def _enroll_task(voice_id: str, force: bool) -> None:
    try:
        await ensure_profile(find_voice(voice_id), force)
    except GpuUnavailable as error:
        _enroll_state[voice_id] = (CLONING, WAITING_FOR_GPU)
        logger.warning("[voice] enroll %s waits for the GPU: %s", voice_id, error)
    except Exception as error:
        detail = str(getattr(error, "detail", "") or error)
        _enroll_state[voice_id] = (ERROR, detail)
        _enroll_failed_at[voice_id] = time.monotonic()
        logger.warning("[voice] enroll %s failed: %s", voice_id, detail)
    finally:
        _enroll_tasks.pop(voice_id, None)


def start_enroll(voice_id: str, force: bool = False) -> None:
    """Enrolls in the background, one run per narrator at a time (a new upload, a re-enroll,
    or a narrator saved while the GPU was offline)."""
    running = _enroll_tasks.get(voice_id)
    if running is not None and not running.done():
        return
    if not force and has_profile(voice_id):
        return
    _enroll_state[voice_id] = (CLONING, "" if gpu_base() else WAITING_FOR_GPU)
    if not gpu_base():
        return
    _enroll_tasks[voice_id] = asyncio.create_task(_enroll_task(voice_id, force))


async def push_profile(voice_id: str) -> None:
    """Restores a narrator on a restarted GPU from the saved .pt (no recording upload)."""
    base = await assert_gpu_worker()
    path = profile_path(voice_id)
    started = time.perf_counter()
    response = await get_client().post(
        f"{base}/v1/voices/load",
        data={"voice_id": voice_id},
        files={"profile": (path.name, path.read_bytes(), "application/octet-stream")},
        headers=TUNNEL_HEADERS,
    )
    raise_for_gpu(response)
    note_gpu_voice(voice_id)
    logger.info(
        "[voice] pushed saved profile %s to GPU in %dms (no cloning)",
        voice_id, (time.perf_counter() - started) * 1000,
    )


async def sync_profiles() -> None:
    """GPU up: every saved narrator is loaded on it, and narrators without a profile get one.
    Runs from the monitor, never from a story tap."""
    loaded = gpu_voice_ids()
    if loaded is not None:
        for path in sorted(PROFILES_DIR.glob("*.pt")):
            if path.stem in loaded or path.stem in _enroll_tasks:
                continue
            try:
                await push_profile(path.stem)
            except Exception as error:
                logger.warning("[voice] could not push %s: %s", path.stem, getattr(error, "detail", error))
    for voice in load_voices():
        voice_id = voice["id"]
        if has_profile(voice_id):
            continue
        stage, _ = _enroll_state.get(voice_id, ("", ""))
        if stage == ERROR and time.monotonic() - _enroll_failed_at.get(voice_id, 0.0) < ENROLL_RETRY_SECONDS:
            continue
        start_enroll(voice_id)


async def gpu_monitor() -> None:
    """Background: keeps the GPU state current (stories read it instead of probing) and the
    narrators loaded on it, from startup and after a GPU restart."""
    if not gpu_base():
        return
    while True:
        try:
            await probe_gpu()
            await sync_profiles()
        except HTTPException:
            pass  # probe_gpu logged the state change; next probe in MONITOR_DOWN_SECONDS
        except Exception:
            logger.exception("[gpu] monitor error")
        await monitor_sleep()


async def run_on_gpu(
    voice: dict,
    call: Callable[[str], Awaitable[T]],
    on_ready: Callable[[], None] | None = None,
) -> T:
    """Runs `call(base)` on the GPU in this narrator's saved profile. Never clones and never
    waits on a health check: no profile -> 409 (enroll starts in the background), GPU known
    down -> 503 at once. A 409 from the GPU (it restarted) pushes the .pt and retries once.
    `on_ready` runs right before the story is sent (timing logs)."""
    voice_id = voice["id"]
    if not has_profile(voice_id):
        start_enroll(voice_id)
        raise voice_not_ready(voice)
    try:
        base = await gpu_ready_base()
        if gpu_has_voice(voice_id) is False:
            await push_profile(voice_id)
        if on_ready is not None:
            on_ready()
        try:
            return await call(base)
        except VoiceNotLoaded:
            await push_profile(voice_id)
            return await call(base)
    except VoiceNotLoaded as error:
        raise HTTPException(502, "The GPU could not load the narrator profile. Try again.") from error
    except httpx.RequestError as error:
        mark_gpu_down()
        raise unreachable() from error
