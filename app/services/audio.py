from io import BytesIO
import logging
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import wave

from fastapi import UploadFile
from mutagen.mp3 import MP3
from mutagen.wave import WAVE

from app.store import RECORDINGS_DIR, ROOT, TTS_DIR, ensure_dirs

logger = logging.getLogger("uvicorn.error")

WAV_EXTENSIONS = {".wav"}
# Seconds of a narrator recording sent for cloning (Chatterbox conditions on the first 10 s).
REFERENCE_SECONDS = 15
# RNNoise model (ffmpeg arnndn) that cleans a narrator recording as it arrives: Chatterbox copies
# room noise (fan, traffic) from the recording into every story. "conjoined-burgers" from
# GregorR/rnnoise-models: recorded speech, general noise (breaths are kept). RNNOISE_MODEL overrides.
DEFAULT_RNNOISE_MODEL = ROOT / "models" / "rnnoise" / "cb.rnnn"


def _extension(filename: str | None) -> str:
    if not filename or "." not in filename:
        return "m4a"
    return filename.rsplit(".", 1)[-1].lower()[:8]


def save_bytes(voice_id: str, data: bytes, filename: str | None) -> Path:
    ensure_dirs()
    dest = RECORDINGS_DIR / f"{voice_id}.{_extension(filename)}"
    dest.write_bytes(data)
    if dest.suffix.lower() in WAV_EXTENSIONS:
        clean = dest.with_suffix(".clean.wav")
        if denoise_to_wav(dest, clean):
            clean.replace(dest)
        return dest
    # The wav is the narrator's recording from now on (cloning, preview); the original stays as is.
    wav = dest.with_suffix(".wav")
    wav.unlink(missing_ok=True)
    if denoise_to_wav(dest, wav):
        return wav
    wav = ensure_wav(dest)
    return wav if wav.suffix.lower() == ".wav" else dest


async def save_recording(voice_id: str, upload: UploadFile) -> Path:
    return save_bytes(voice_id, await upload.read(), upload.filename)


def delete_file(path: str | None) -> None:
    if not path:
        return
    file = Path(path)
    if file.exists():
        file.unlink()


def tts_path(tts_id: str, ext: str = "mp3") -> Path:
    ensure_dirs()
    suffix = ext if ext.startswith(".") else f".{ext}"
    return TTS_DIR / f"{tts_id}{suffix}"


def find_tts_path(tts_id: str) -> Path | None:
    ensure_dirs()
    for suffix in (".wav", ".mp3"):
        path = TTS_DIR / f"{tts_id}{suffix}"
        if path.exists() and path.stat().st_size > 0:
            return path
    return None


def story_path(cid: str) -> Path | None:
    """A finished story's WAV (stories saved as MP3 before the switch don't count)."""
    ensure_dirs()
    path = TTS_DIR / f"{cid}.wav"
    if path.exists() and path.stat().st_size > 0:
        return path
    return None


def wav_fmt_chunk(sample_rate: int) -> bytes:
    """`fmt ` chunk of mono 16-bit PCM."""
    return struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16)


def wav_file(pcm: bytes, sample_rate: int) -> bytes:
    """Mono 16-bit PCM as a WAV file with exact sizes (so its duration is exact)."""
    return (
        struct.pack("<4sI4s", b"RIFF", 36 + len(pcm), b"WAVE")
        + wav_fmt_chunk(sample_rate)
        + struct.pack("<4sI", b"data", len(pcm))
        + pcm
    )


def find_cloned_tts_path(tts_id: str) -> Path | None:
    ensure_dirs()
    path = TTS_DIR / f"{tts_id}.wav"
    if path.exists() and path.stat().st_size > 0:
        return path
    return None


def concat_wav_bytes(parts: list[bytes], dest: Path) -> Path:
    if not parts:
        raise RuntimeError("No wav chunks to stitch")
    frames: list[bytes] = []
    params = None
    for data in parts:
        with wave.open(BytesIO(data), "rb") as src:
            next_params = src.getparams()
            if params is None:
                params = next_params
            elif (src.getnchannels(), src.getsampwidth(), src.getframerate()) != (
                params.nchannels,
                params.sampwidth,
                params.framerate,
            ):
                raise RuntimeError("Colab wav chunks have mismatched format")
            frames.append(src.readframes(src.getnframes()))
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp.wav")
    with wave.open(str(tmp), "wb") as out:
        assert params is not None
        out.setparams(params)
        for chunk in frames:
            out.writeframes(chunk)
    tmp.replace(dest)
    return dest


def media_type_for(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".wav":
        return "audio/wav"
    if suffix in {".m4a", ".mp4"}:
        return "audio/mp4"
    return "audio/mpeg"


def audio_duration(path: Path) -> float:
    try:
        if path.suffix.lower() == ".wav":
            return max(1.0, float(WAVE(path).info.length))
        return max(1.0, float(MP3(path).info.length))
    except Exception:
        return 1.0


def _ffmpeg_bin() -> str | None:
    for name in ("ffmpeg", "ffmpeg.exe"):
        found = shutil.which(name)
        if found:
            return found
    return None


def denoise_to_wav(src: Path, dest: Path) -> bool:
    """`src` with background noise removed (RNNoise) as 24 kHz mono wav at `dest`. False, with
    one log line, when the model or ffmpeg is missing or ffmpeg fails (the caller converts plainly)."""
    model = Path(os.getenv("RNNOISE_MODEL") or DEFAULT_RNNOISE_MODEL).resolve()
    ffmpeg = _ffmpeg_bin()
    if not ffmpeg or not model.is_file():
        logger.warning("[denoise] skipped for %s: %s missing", src.name, "ffmpeg" if not ffmpeg else model)
        return False
    # Run from the model's folder with its bare name: a Windows path ("D:\...") would break
    # ffmpeg's filter options at the ":". arnndn resamples to its 48 kHz internally.
    result = subprocess.run(
        [ffmpeg, "-y", "-i", str(src.resolve()), "-af", f"arnndn=m={model.name}", "-ac", "1", "-ar", "24000", str(dest.resolve())],
        cwd=model.parent,
        capture_output=True,
        check=False,
    )
    if result.returncode == 0 and dest.exists() and dest.stat().st_size > 0:
        logger.info("[denoise] %s cleaned with RNNoise (%s)", src.name, model.name)
        return True
    dest.unlink(missing_ok=True)
    error = result.stderr.decode(errors="replace").strip().splitlines()
    logger.warning("[denoise] failed for %s: %s", src.name, error[-1] if error else f"exit {result.returncode}")
    return False


def reference_clip(path: Path) -> tuple[str, bytes]:
    """The part of a recording Chatterbox uses for cloning: leading silence cut, first
    REFERENCE_SECONDS kept (it reads only the first 10 s). Smaller upload, faster enroll.
    Falls back to the whole file when ffmpeg is missing or fails."""
    ffmpeg = _ffmpeg_bin()
    if ffmpeg:
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / f"{path.stem}.wav"
            result = subprocess.run(
                [
                    ffmpeg, "-y", "-i", str(path),
                    "-af", "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.1",
                    "-t", str(REFERENCE_SECONDS), "-ac", "1", "-ar", "24000", str(clip),
                ],
                capture_output=True,
                check=False,
            )
            if result.returncode == 0 and clip.exists() and clip.stat().st_size > 0:
                return clip.name, clip.read_bytes()
    return path.name, path.read_bytes()


def ensure_wav(path: Path) -> Path:
    if not path.exists():
        return path
    if path.suffix.lower() in WAV_EXTENSIONS:
        return path

    wav = path.with_suffix(".wav")
    if wav.exists() and wav.stat().st_size > 0:
        return wav

    ffmpeg = _ffmpeg_bin()
    if not ffmpeg:
        return path

    try:
        subprocess.run(
            [ffmpeg, "-y", "-i", str(path), "-ac", "1", "-ar", "24000", str(wav)],
            check=True,
            capture_output=True,
        )
        if wav.exists() and wav.stat().st_size > 0:
            return wav
    except Exception:
        wav.unlink(missing_ok=True)
    return path
