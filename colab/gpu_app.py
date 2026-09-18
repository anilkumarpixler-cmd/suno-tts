import asyncio
import os
import subprocess
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import torch
import torchaudio
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

TTL_SECONDS = 600
CONVERT_DIR = Path(tempfile.mkdtemp(prefix="suno-convert-"))
_model = None
_device = "cpu"


def resolve_device() -> str:
    wanted = os.getenv("CHATTERBOX_DEVICE", "cuda").strip().lower()
    if wanted == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def get_model():
    global _model, _device
    if _model is not None:
        return _model
    from chatterbox.tts import ChatterboxTTS

    _device = resolve_device()
    _model = ChatterboxTTS.from_pretrained(device=_device)
    return _model


def wav_duration(path: Path) -> float:
    info = torchaudio.info(str(path))
    rate = info.sample_rate or 1
    return max(1.0, float(info.num_frames) / float(rate))


def prompt_to_wav(src: Path) -> Path:
    if src.suffix.lower() == ".wav":
        return src
    dest = src.with_suffix(".wav")
    result = subprocess.run(
        ["ffmpeg", "-y", "-i", str(src), "-ac", "1", "-ar", "24000", str(dest)],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0 or not dest.exists() or dest.stat().st_size == 0:
        raise HTTPException(400, "Could not convert narrator recording to WAV")
    return dest


def generate_clone(text: str, prompt_wav: Path, out_wav: Path) -> None:
    model = get_model()
    wav = model.generate(text, audio_prompt_path=str(prompt_wav))
    sr = getattr(model, "sr", 24000)
    torchaudio.save(str(out_wav), wav, sr)


def cleanup_old_files() -> None:
    now = time.time()
    for path in CONVERT_DIR.glob("*"):
        try:
            if now - path.stat().st_mtime > TTL_SECONDS:
                path.unlink()
        except OSError:
            pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    CONVERT_DIR.mkdir(parents=True, exist_ok=True)
    get_model()
    yield


app = FastAPI(title="Suno Colab GPU", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"ok": True, "device": _device if _model is not None else resolve_device()}


@app.post("/v1/convert")
async def convert(
    request: Request,
    text: str = Form(...),
    language: str = Form("English"),
    audio: UploadFile = File(...),
):
    del language
    story = text.strip()
    if not story:
        raise HTTPException(400, "Text is required")

    cleanup_old_files()
    job_id = uuid.uuid4().hex[:16]
    suffix = Path(audio.filename or "prompt.m4a").suffix or ".m4a"
    prompt_src = CONVERT_DIR / f"{job_id}-prompt{suffix}"
    prompt_src.write_bytes(await audio.read())
    if prompt_src.stat().st_size == 0:
        raise HTTPException(400, "Audio file is required")

    prompt_wav = prompt_to_wav(prompt_src)
    out_wav = CONVERT_DIR / f"{job_id}.wav"
    try:
        await asyncio.to_thread(generate_clone, story, prompt_wav, out_wav)
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(500, f"Chatterbox failed: {error}") from error

    if not out_wav.exists() or out_wav.stat().st_size == 0:
        raise HTTPException(500, "Conversion produced no audio")

    base = str(request.base_url).rstrip("/")
    return {
        "id": job_id,
        "audio_url": f"{base}/v1/convert/{job_id}",
        "duration": wav_duration(out_wav),
    }


@app.get("/v1/convert/{job_id}")
def get_convert_audio(job_id: str):
    path = CONVERT_DIR / f"{job_id}.wav"
    if not path.exists():
        raise HTTPException(404, "Audio not found")
    return FileResponse(path, media_type="audio/wav", filename=f"{job_id}.wav")
