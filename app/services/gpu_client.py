import asyncio
import contextlib
import logging
import os

import httpx
from fastapi import HTTPException

logger = logging.getLogger("uvicorn.error")

TUNNEL_HEADERS = {"Bypass-Tunnel-Reminder": "1", "User-Agent": "suno-tts"}
# Read timeout applies per read: a whole story returns once, a stream sends per sentence.
GPU_TIMEOUT = httpx.Timeout(600.0, connect=30.0)
HEALTH_TIMEOUT = httpx.Timeout(20.0, connect=10.0)
# Only when nothing is known yet (the first seconds after start): a tap waits at most this.
FIRST_PROBE_TIMEOUT = httpx.Timeout(5.0, connect=5.0)
# Background monitor (profiles.gpu_monitor): /health every 30 s, every 10 s while the GPU is down.
MONITOR_UP_SECONDS = 30.0
MONITOR_DOWN_SECONDS = 10.0
GPU_REQUIRED = (
    "GPU is required for voice clone. Set GPU_URL to a CUDA gpu_app. "
    "Use System Voice until then."
)
OLD_GPU_APP = "The GPU is running an old gpu_app.py. Paste the new Kaggle cell and run it again."

_client: httpx.AsyncClient | None = None
# Kept by the background monitor, so a story never waits on a health check: up | down | unknown.
_state = "unknown"
_down_reason = ""
_wake: asyncio.Event | None = None
# Narrators loaded on the GPU (from /health, plus our own enroll/load since). None: unknown.
_gpu_voices: set[str] | None = None


class VoiceNotLoaded(Exception):
    """The GPU lost the narrator profile (restart): push the saved .pt, never the recording."""


def gpu_base() -> str:
    return os.getenv("GPU_URL", "").strip().rstrip("/")


def get_client() -> httpx.AsyncClient:
    """One client for every GPU call: reuses the tunnel connection instead of a new handshake.
    Kept open longer than MONITOR_UP_SECONDS, so the monitor's /health keeps it warm for a tap."""
    global _client
    if _client is None:
        _client = httpx.AsyncClient(
            timeout=GPU_TIMEOUT,
            follow_redirects=True,
            limits=httpx.Limits(keepalive_expiry=90.0),
        )
    return _client


def gpu_error_detail(response: httpx.Response) -> str:
    try:
        data = response.json()
        if isinstance(data, dict):
            detail = data.get("detail")
            if isinstance(detail, str) and detail.strip():
                return detail.strip()
    except Exception:
        pass
    text = bytes(response.content or b"")[:300].decode("utf-8", errors="replace").strip()
    if "<html" in text.lower():
        return "GPU tunnel blocked the request. Check GPU_URL in suno-tts/.env."
    return text or response.reason_phrase or f"GPU HTTP {response.status_code}"


def is_gpu_app(payload: dict) -> bool:
    if payload.get("ok") is False or payload.get("role") == "proxy":
        return False
    return payload.get("device") == "cuda"


def unreachable() -> HTTPException:
    return HTTPException(
        502,
        f"Cannot reach the GPU ({gpu_base()}). Check GPU_URL and that the notebook is running.",
    )


def _set_state(state: str, reason: str = "") -> None:
    global _state, _down_reason
    if state != _state:
        if state == "up":
            logger.info("[gpu] GPU ready (%s)", gpu_base())
        elif state == "down":
            logger.warning("[gpu] GPU unavailable: %s", reason)
    _state, _down_reason = state, reason


async def probe_gpu(timeout: httpx.Timeout = HEALTH_TIMEOUT) -> str:
    """One /health probe: updates the GPU state and its narrators. Returns GPU_URL."""
    global _gpu_voices
    base = gpu_base()
    if not base:
        raise HTTPException(503, GPU_REQUIRED)
    try:
        probe = await get_client().get(f"{base}/health", headers=TUNNEL_HEADERS, timeout=timeout)
    except httpx.RequestError as error:
        failure = unreachable()
        _set_state("down", failure.detail)
        raise failure from error
    payload: dict = {}
    try:
        data = probe.json()
        if isinstance(data, dict):
            payload = data
    except Exception:
        payload = {}
    if not is_gpu_app(payload):
        failure = HTTPException(
            502,
            "GPU_URL is not a CUDA gpu_app. Run the Kaggle cell and paste its GPU_URL into suno-tts/.env.",
        )
        _set_state("down", failure.detail)
        raise failure
    voice_ids = payload.get("voice_ids")
    _gpu_voices = {str(item) for item in voice_ids} if isinstance(voice_ids, list) else None
    _set_state("up")
    return base


async def assert_gpu_worker() -> str:
    """Enroll / profile push: GPU_URL when the monitor saw the GPU up, else probes it now."""
    base = gpu_base()
    if base and _state == "up":
        return base
    return await probe_gpu()


async def gpu_ready_base() -> str:
    """Story path: answers from the monitor's state, never a health round trip. A GPU known to
    be down fails at once with the reason; only before the first probe does it wait (5 s max)."""
    base = gpu_base()
    if not base:
        raise HTTPException(503, GPU_REQUIRED)
    if _state == "up":
        return base
    if _state == "down":
        raise HTTPException(503, f"GPU offline: {_down_reason}")
    return await probe_gpu(FIRST_PROBE_TIMEOUT)


def gpu_voice_ids() -> set[str] | None:
    """Narrators the GPU has in memory as of the last probe; None when it doesn't say."""
    return _gpu_voices


def gpu_has_voice(voice_id: str) -> bool | None:
    return None if _gpu_voices is None else voice_id in _gpu_voices


def note_gpu_voice(voice_id: str) -> None:
    if _gpu_voices is not None:
        _gpu_voices.add(voice_id)


def _wake_event() -> asyncio.Event:
    global _wake
    if _wake is None:
        _wake = asyncio.Event()
    return _wake


def mark_gpu_down() -> None:
    """A GPU call failed: stories fail fast and the monitor probes again right away."""
    _set_state("down", unreachable().detail)
    _wake_event().set()


async def monitor_sleep() -> None:
    """Waits until the next monitor probe (sooner after mark_gpu_down)."""
    event = _wake_event()
    seconds = MONITOR_UP_SECONDS if _state == "up" else MONITOR_DOWN_SECONDS
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(event.wait(), seconds)
    event.clear()


def raise_for_gpu(response: httpx.Response) -> None:
    """Call after reading the body (`aread`) on streamed error responses."""
    if response.status_code == 409:
        raise VoiceNotLoaded()
    if response.status_code == 404:
        raise HTTPException(502, OLD_GPU_APP)
    if response.status_code >= 400:
        raise HTTPException(502, gpu_error_detail(response))
    if response.headers.get("content-type", "").startswith("text/html"):
        raise HTTPException(502, "GPU tunnel returned a web page instead of audio")
