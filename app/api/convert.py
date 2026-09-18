import asyncio
import os
import wave
from pathlib import Path

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.services.clone import clone_to_wav, detect_device
from app.store import RECORDINGS_DIR, TTS_DIR, ensure_dirs, load_voices

router = APIRouter(prefix="/convert", tags=["convert"])

TUNNEL_HEADERS = {"Bypass-Tunnel-Reminder": "1", "User-Agent": "suno-tts"}
CONVERT_TIMEOUT = httpx.Timeout(180.0, connect=30.0)
GPU_REQUIRED = (
    "GPU is required for voice clone. Set GPU_URL to a CUDA gpu_app. "
    "Use System Voice until then."
)


class ConvertBody(BaseModel):
    text: str
    language: str = "English"
    voice_id: str


def gpu_base() -> str:
    return os.getenv("GPU_URL", "").strip().rstrip("/")


def wav_duration(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as handle:
            rate = handle.getframerate() or 1
            return max(1.0, handle.getnframes() / float(rate))
    except Exception:
        return 1.0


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


def safe_body_text(response: httpx.Response, limit: int = 300) -> str:
    raw = bytes(response.content or b"")[:limit]
    text = raw.decode("utf-8", errors="replace").strip()
    if raw[:4] == b"RIFF" or "audio/" in (response.headers.get("content-type") or ""):
        return "Colab returned audio instead of JSON. Check GPU_URL points at gpu_app (port 8000)."
    return text


def gpu_error_detail(response: httpx.Response) -> str:
    try:
        data = response.json()
        if isinstance(data, dict):
            detail = data.get("detail")
            if isinstance(detail, str) and detail.strip():
                return detail.strip()
    except Exception:
        pass
    text = safe_body_text(response)
    if "<html" in text.lower():
        return "Colab tunnel blocked the request. Check GPU_URL in suno-tts/.env and the loca.lt health page."
    return text or response.reason_phrase or f"GPU HTTP {response.status_code}"


def is_gpu_app(payload: dict) -> bool:
    if payload.get("ok") is False or payload.get("role") == "proxy":
        return False
    return payload.get("device") == "cuda"


async def assert_gpu_worker(client: httpx.AsyncClient, base: str) -> None:
    try:
        probe = await client.get(f"{base}/health", headers=TUNNEL_HEADERS)
    except httpx.RequestError as error:
        raise HTTPException(
            502,
            f"Cannot reach Colab GPU ({base}). Check GPU_URL and that the notebook is running.",
        ) from error
    payload: dict = {}
    try:
        data = probe.json()
        if isinstance(data, dict):
            payload = data
    except Exception:
        payload = {}
    if not is_gpu_app(payload):
        raise HTTPException(
            502,
            "GPU_URL is not a CUDA gpu_app. Tunnel port 8000 in the notebook and paste that URL into suno-tts/.env.",
        )


def convert_result(request: Request, job_id: str, path: Path, duration: float) -> dict:
    origin = str(request.base_url).rstrip("/")
    return {
        "id": job_id,
        "audio_url": f"{origin}/v1/convert/{job_id}",
        "duration": duration,
    }


@router.post("")
async def create_convert(body: ConvertBody, request: Request):
    text = body.text.strip()
    if not text:
        raise HTTPException(400, "Text is required")
    if not body.voice_id.strip():
        raise HTTPException(400, "voice_id is required")

    voice = next((item for item in load_voices() if item["id"] == body.voice_id), None)
    if not voice:
        raise HTTPException(404, "Voice not found")
    prompt = resolve_prompt(voice)

    if detect_device() == "cuda":
        job_id, path, duration = await asyncio.to_thread(
            clone_to_wav, text, prompt, body.language or "English"
        )
        return convert_result(request, job_id, path, duration)

    base = gpu_base()
    if not base:
        raise HTTPException(503, GPU_REQUIRED)

    filename = prompt.name or "recording.m4a"
    files = {"audio": (filename, prompt.read_bytes(), "application/octet-stream")}
    data = {"text": text, "language": body.language or "English"}

    try:
        async with httpx.AsyncClient(timeout=CONVERT_TIMEOUT, follow_redirects=True) as client:
            await assert_gpu_worker(client, base)
            gpu_response = await client.post(
                f"{base}/v1/convert",
                data=data,
                files=files,
                headers=TUNNEL_HEADERS,
            )
            if gpu_response.status_code >= 400:
                raise HTTPException(502, gpu_error_detail(gpu_response))
            try:
                payload = gpu_response.json()
            except Exception as error:
                raise HTTPException(502, gpu_error_detail(gpu_response)) from error
            job_id = str(payload.get("id") or "")
            remote_url = str(payload.get("audio_url") or "")
            if not job_id:
                raise HTTPException(502, "Clone did not return an id")
            if not remote_url.startswith("http"):
                remote_url = f"{base}/v1/convert/{job_id}"

            wav_response = await client.get(remote_url, headers=TUNNEL_HEADERS)
            if wav_response.status_code >= 400 or not wav_response.content:
                raise HTTPException(502, "Could not download cloned audio from Colab")
            if wav_response.headers.get("content-type", "").startswith("text/html"):
                raise HTTPException(502, "Colab tunnel returned a web page instead of audio")
    except HTTPException:
        raise
    except httpx.RequestError as error:
        raise HTTPException(
            502,
            f"Cannot reach Colab GPU ({base}). Check GPU_URL and that the notebook is running.",
        ) from error

    ensure_dirs()
    dest = TTS_DIR / f"{job_id}.wav"
    dest.write_bytes(wav_response.content)
    duration = float(payload.get("duration") or 0) or wav_duration(dest)
    return convert_result(request, job_id, dest, duration)


@router.get("/{job_id}")
def get_convert_audio(job_id: str):
    path = TTS_DIR / f"{job_id}.wav"
    if not path.exists():
        raise HTTPException(404, "Audio not found")
    return FileResponse(path, media_type="audio/wav", filename=f"{job_id}.wav")
