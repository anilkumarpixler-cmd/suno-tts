import inspect
import logging
import os
import shutil
import subprocess
import uuid
from pathlib import Path

from fastapi import HTTPException

from app.services.language import split_story_chunks, to_language_id
from app.store import TTS_DIR, ensure_dirs

logger = logging.getLogger("uvicorn.error")

_model = None
_device = "none"

NO_GPU = "GPU is required for voice clone. Chatterbox does not run on CPU."


def detect_device() -> str:
    forced = os.getenv("CHATTERBOX_DEVICE", "").strip().lower()
    cuda_ok = False
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
    except ImportError:
        cuda_ok = False
    if forced == "cpu" or not cuda_ok:
        return "none"
    return "cuda"


def find_ffmpeg() -> str | None:
    for name in ("ffmpeg.exe", "ffmpeg"):
        found = shutil.which(name)
        if found:
            return found
    for candidate in (
        Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
        Path(r"C:\Program Files\ffmpeg\bin\ffmpeg.exe"),
        Path(r"C:\Program Files (x86)\ffmpeg\bin\ffmpeg.exe"),
        Path("/usr/bin/ffmpeg"),
        Path("/usr/local/bin/ffmpeg"),
    ):
        if candidate.exists():
            return str(candidate)
    return None


def prompt_to_wav(src: Path) -> Path:
    dest = src.with_suffix(".wav") if src.suffix.lower() != ".wav" else src
    if src.suffix.lower() != ".wav":
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            raise HTTPException(400, "ffmpeg not found. Install ffmpeg and restart uvicorn.")
        result = subprocess.run(
            [ffmpeg, "-y", "-i", str(src), "-ac", "1", "-ar", "24000", str(dest)],
            capture_output=True,
            check=False,
        )
        if result.returncode != 0 or not dest.exists() or dest.stat().st_size == 0:
            raise HTTPException(400, "Could not convert narrator recording to WAV")
    return dest


def _load_chatterbox(device: str):
    try:
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS

        try:
            return ChatterboxMultilingualTTS.from_pretrained(device=device, t3_model="v3")
        except TypeError:
            return ChatterboxMultilingualTTS.from_pretrained(device=device)
    except ImportError:
        from chatterbox.tts import ChatterboxTTS

        return ChatterboxTTS.from_pretrained(device=device)


def get_model():
    global _model, _device
    if _model is not None:
        return _model
    wanted = detect_device()
    if wanted != "cuda":
        raise HTTPException(503, NO_GPU)
    try:
        logger.info("Loading Chatterbox multilingual on cuda")
        _model = _load_chatterbox("cuda")
        _device = "cuda"
    except ImportError as error:
        raise HTTPException(
            503,
            "Chatterbox is not installed on this backend. pip install chatterbox-tts",
        ) from error
    except Exception as error:
        raise HTTPException(503, f"Chatterbox failed to load on CUDA: {error}") from error
    logger.info("Chatterbox ready on cuda (%s)", type(_model).__name__)
    return _model


def generate_clone_wav(model, text: str, prompt_wav: Path, language: str):
    import torch

    language_id = to_language_id(language, text)
    params = inspect.signature(model.generate).parameters
    if "language_id" not in params and language_id != "en":
        raise HTTPException(
            503,
            "This Chatterbox build is English-only. Use Chatterbox multilingual for Hindi.",
        )
    pieces = []
    for chunk in split_story_chunks(text):
        kwargs = {"audio_prompt_path": str(prompt_wav)}
        if "language_id" in params:
            kwargs["language_id"] = language_id
        if "exaggeration" in params:
            kwargs["exaggeration"] = 0.5
        if "cfg_weight" in params:
            kwargs["cfg_weight"] = 0.5
        pieces.append(model.generate(chunk, **kwargs))
    if len(pieces) == 1:
        return pieces[0]
    return torch.cat(pieces, dim=-1)


def clone_to_wav(text: str, prompt_path: Path, language: str = "English") -> tuple[str, Path, float]:
    ensure_dirs()
    job_id = uuid.uuid4().hex[:16]
    work = TTS_DIR / f"{job_id}-prompt{prompt_path.suffix or '.m4a'}"
    work.write_bytes(prompt_path.read_bytes())
    prompt_wav = prompt_to_wav(work)
    out_wav = TTS_DIR / f"{job_id}.wav"
    model = get_model()
    try:
        wav = generate_clone_wav(model, text, prompt_wav, language)
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(500, f"Chatterbox failed: {error}") from error
    sr = getattr(model, "sr", 24000)
    import torchaudio

    torchaudio.save(str(out_wav), wav, sr)
    if not out_wav.exists() or out_wav.stat().st_size == 0:
        raise HTTPException(500, "Conversion produced no audio")
    info = torchaudio.info(str(out_wav))
    rate = info.sample_rate or 1
    duration = max(1.0, float(info.num_frames) / float(rate))
    return job_id, out_wav, duration
