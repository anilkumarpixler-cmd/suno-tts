"""Finished story audio: data/tts/{cache_id}.wav (mono 16-bit PCM) + .json {duration, voice_id}."""

import hashlib
import json

from app.services.audio import audio_duration, story_path
from app.services.tts import normalize_language
from app.store import DATA_DIR, TTS_DIR, ensure_dirs

DEFAULT_WORDS_PER_SECOND = 1.5
RATES_PATH = DATA_DIR / "voice_rates.json"


def story_cache_id(voice_id: str, language: str, text: str) -> str:
    key = f"{voice_id}|{normalize_language(language)}|{text.strip()}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def cached_duration(cid: str) -> float | None:
    path = story_path(cid)
    if path is None:
        return None
    try:
        return float(json.loads((TTS_DIR / f"{cid}.json").read_text(encoding="utf-8"))["duration"])
    except Exception:
        return audio_duration(path)


def save_story(cid: str, voice_id: str, wav: bytes, duration: float) -> float:
    ensure_dirs()
    dest = TTS_DIR / f"{cid}.wav"
    tmp = dest.with_suffix(".tmp")
    tmp.write_bytes(wav)
    tmp.replace(dest)
    dest.with_suffix(".mp3").unlink(missing_ok=True)
    duration = duration or audio_duration(dest)
    (TTS_DIR / f"{cid}.json").write_text(
        json.dumps({"duration": duration, "voice_id": voice_id}), encoding="utf-8"
    )
    return duration


def delete_voice_stories(voice_id: str) -> None:
    """A re-enrolled (re-recorded) voice sounds different: drop its old stories."""
    ensure_dirs()
    for meta in TTS_DIR.glob("*.json"):
        try:
            if json.loads(meta.read_text(encoding="utf-8")).get("voice_id") != voice_id:
                continue
        except Exception:
            continue
        meta.with_suffix(".wav").unlink(missing_ok=True)
        meta.with_suffix(".mp3").unlink(missing_ok=True)
        meta.unlink(missing_ok=True)


def purge_mp3_stories() -> None:
    """Stories saved before the switch to WAV are read again (as WAV) on their next play."""
    ensure_dirs()
    for meta in TTS_DIR.glob("*.json"):
        meta.with_suffix(".mp3").unlink(missing_ok=True)


def _load_rates() -> dict[str, float]:
    try:
        data = json.loads(RATES_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def estimate_duration(voice_id: str, text: str) -> float:
    rate = float(_load_rates().get(voice_id) or DEFAULT_WORDS_PER_SECOND)
    return max(1.0, len(text.split()) / rate)


def record_rate(voice_id: str, text: str, duration: float) -> None:
    """Running words-per-second per narrator: stream estimates improve with every story."""
    words = len(text.split())
    if words < 5 or duration < 2:
        return
    rates = _load_rates()
    sample = words / duration
    old = rates.get(voice_id)
    rates[voice_id] = round(sample if not old else old * 0.7 + sample * 0.3, 3)
    try:
        RATES_PATH.write_text(json.dumps(rates, indent=2), encoding="utf-8")
    except OSError:
        pass
