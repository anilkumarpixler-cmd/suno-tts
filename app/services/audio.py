import audioop
from array import array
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

# Bump when prompt/chunk processing changes so cached story audio is regenerated.
AUDIO_PIPELINE_VERSION = "5"

# Chatterbox clones the prompt's room noise along with the voice. Removing rumble and the
# ~100 Hz mains hum (and trimming the ends) cut the noisy lead-in at the start of each
# generated chunk from 90-200 ms to ~20 ms in A/B tests on Colab. No afftdn: RNNoise already
# cleaned the recording on arrival, and afftdn on top of it dropped the speech ~40 dB, so the
# -45 dB trims left an empty prompt and the GPU enroll failed.
PROMPT_FILTER = (
    "highpass=f=70,"
    "bandreject=f=100:width_type=h:w=12,"
    "silenceremove=start_periods=1:start_threshold=-45dB,areverse,"
    "silenceremove=start_periods=1:start_threshold=-45dB,areverse"
)
# A shorter cleaned prompt means the filter cut the speech: the recording is used instead.
MIN_PROMPT_SECONDS = 3.0

# The longest any ffmpeg run may take. Past it, ffmpeg is killed and the call fails like any
# other ffmpeg error, so one broken file never holds a story (or a thread) forever.
FFMPEG_TIMEOUT_S = 300

# Silence appended to every chunk except the last, so a chunk change sounds like a full stop.
CHUNK_PAUSE_MS = 10
_FRAME_MS = 10
_SPEECH_DROP = 10 ** (17 / 20)  # start cut level = 90th-percentile frame RMS - 17 dB (tuned on real chunks)
_ONSET_FRAMES = 6  # speech must hold for most of 120 ms, so a single noise blip is skipped
# The end is looser: last consonants (s, t, th, f) are quiet and short and were being cut.
# End cut level = 90th-percentile frame RMS - 22 dB. Not lower: Chatterbox's tail noise sits about
# 24 dB under speech, and a lower cut keeps the whole noisy tail.
_END_DROP = 10 ** (22 / 20)
_END_FRAMES = 3  # 2 of 3 frames (40 of 60 ms) above the end cut still count as speech
_PRE_ROLL_MS = 40
_POST_ROLL_MS = 100
_FADE_IN_MS = 40  # spans the pre-roll, so what is left of the lead-in ramps up from silence
_FADE_OUT_MS = 40
_MIN_CLEAN_S = 0.3


def _extension(filename: str | None) -> str:
    if not filename or "." not in filename:
        return "m4a"
    return filename.rsplit(".", 1)[-1].lower()[:8]


def save_bytes(voice_id: str, data: bytes, filename: str | None) -> Path:
    # Kept as the phone sent it: the original. prepare_prompt_wav makes the WAV the GPU needs.
    ensure_dirs()
    dest = RECORDINGS_DIR / f"{voice_id}.{_extension(filename)}"
    dest.write_bytes(data)
    return dest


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


def _speech_bounds(levels: list[int], start_cut: float, end_cut: float) -> tuple[int, int] | None:
    """First frame where speech holds above `start_cut` for most of _ONSET_FRAMES, and last frame
    where it holds above the lower `end_cut` for most of _END_FRAMES."""
    count = len(levels)
    start = next(
        (i for i in range(count - _ONSET_FRAMES + 1)
         if sum(v > start_cut for v in levels[i:i + _ONSET_FRAMES]) >= _ONSET_FRAMES - 1),
        None,
    )
    end = next(
        (i for i in range(count - 1, _END_FRAMES - 2, -1)
         if sum(v > end_cut for v in levels[i - _END_FRAMES + 1:i + 1]) >= _END_FRAMES - 1),
        None,
    )
    if start is None or end is None or end < start:
        return None
    return start, end


def clean_chunk_wav(data: bytes, pad_end_ms: int = 0) -> bytes:
    """Cut the noise Chatterbox leaves before and after speech, fade both ends to zero so chunk
    changes don't click, and append `pad_end_ms` of silence as the pause before the next chunk."""
    try:
        with wave.open(BytesIO(data), "rb") as src:
            params = src.getparams()
            raw = src.readframes(src.getnframes())
    except (wave.Error, EOFError):
        return data
    if params.sampwidth != 2 or params.nchannels != 1 or not raw:
        return data

    samples = array("h", raw)
    rate = params.framerate
    frame = rate * _FRAME_MS // 1000
    levels = [audioop.rms(raw[offset:offset + frame * 2], 2) for offset in range(0, len(raw), frame * 2)]
    speech_level = sorted(levels)[int(len(levels) * 0.9)]
    bounds = _speech_bounds(levels, speech_level / _SPEECH_DROP, speech_level / _END_DROP)
    if bounds is None:
        return data

    start = max(0, bounds[0] * frame - rate * _PRE_ROLL_MS // 1000)
    end = min(len(samples), (bounds[1] + 1) * frame + rate * _POST_ROLL_MS // 1000)
    if end - start < rate * _MIN_CLEAN_S:
        return data

    trimmed = samples[start:end]
    fade_in = min(len(trimmed), rate * _FADE_IN_MS // 1000)
    for i in range(fade_in):
        trimmed[i] = int(trimmed[i] * i / fade_in)
    fade_out = min(len(trimmed), rate * _FADE_OUT_MS // 1000)
    for i in range(fade_out):
        trimmed[-1 - i] = int(trimmed[-1 - i] * i / fade_out)
    trimmed.extend([0] * (rate * pad_end_ms // 1000))

    out = BytesIO()
    with wave.open(out, "wb") as dst:
        dst.setparams(params)
        dst.writeframes(trimmed.tobytes())
    return out.getvalue()


def concat_wav_bytes(parts: list[bytes], dest: Path) -> Path:
    """Join chunks that clean_chunk_wav already trimmed and padded with their pause."""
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
    if suffix == ".flac":
        return "audio/flac"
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


# Finished stories are stored as AAC: speech at 24 kHz mono sounds the same at 64 kbps and the
# file is ~6x smaller than the WAV. Encoded once, from the merged WAV, so quality never drops.
STORY_AAC_ARGS = ["-c:a", "aac", "-b:a", "64k", "-ac", "1", "-movflags", "+faststart"]
# Lossless fallback when AAC encoding fails: about half the WAV size.
STORY_FLAC_ARGS = ["-c:a", "flac", "-compression_level", "8"]


def _ffmpeg_encode(source: Path, dest: Path, codec_args: list[str]) -> Path | None:
    ffmpeg = _ffmpeg_bin()
    if not ffmpeg:
        return None
    # Same extension as dest, so ffmpeg picks the right container.
    tmp = dest.with_name(f"{dest.stem}.tmp{dest.suffix}")
    try:
        subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-i", str(source), *codec_args, str(tmp)],
            check=True,
            capture_output=True,
            timeout=FFMPEG_TIMEOUT_S,
        )
        if tmp.exists() and tmp.stat().st_size > 0:
            tmp.replace(dest)
            return dest
    except Exception as error:
        print(f"[audio] {dest.suffix} encode failed: {error}", flush=True)
    tmp.unlink(missing_ok=True)
    return None


def compress_story_wav(wav: Path) -> Path:
    """The file to store for a finished story: final.m4a, else final.flac, else the WAV itself
    (ffmpeg missing or both encodes failed)."""
    return (
        _ffmpeg_encode(wav, wav.with_suffix(".m4a"), STORY_AAC_ARGS)
        or _ffmpeg_encode(wav, wav.with_suffix(".flac"), STORY_FLAC_ARGS)
        or wav
    )


def _long_enough(path: Path) -> bool:
    # A header-only wav (0 samples) still has a size, so its length is checked.
    try:
        return float(WAVE(path).info.length) >= MIN_PROMPT_SECONDS
    except Exception:
        return False


def prepare_prompt_wav(source: Path) -> Path:
    """Cleaned 24 kHz mono WAV of a voice recording (any format ffmpeg reads) for cloning
    (`<name>.prompt.wav`), rebuilt when the recording changes. Falls back to the original file if
    ffmpeg is missing or fails."""
    dest = source.with_name(f"{source.stem}.prompt.wav")
    if dest.exists() and dest.stat().st_size > 0 and dest.stat().st_mtime >= source.stat().st_mtime:
        return dest

    ffmpeg = _ffmpeg_bin()
    if not ffmpeg:
        return source

    tmp = dest.with_suffix(".tmp.wav")
    try:
        subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-i", str(source), "-af", PROMPT_FILTER,
             "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(tmp)],
            check=True,
            capture_output=True,
            timeout=FFMPEG_TIMEOUT_S,
        )
        if tmp.exists() and _long_enough(tmp):
            tmp.replace(dest)
            return dest
        print(f"[audio] cleaned prompt too short, using original: {source.name}", flush=True)
    except Exception as error:
        print(f"[audio] prompt cleanup failed, using original: {error}", flush=True)
    tmp.unlink(missing_ok=True)
    return source
