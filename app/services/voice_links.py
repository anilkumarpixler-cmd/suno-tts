"""Signed links for a voice recording.

The app's audio player loads the URL directly and cannot send a login header, so the
owner gets a link with `exp` and `sig` (from the logged-in voice list). Without a valid,
unexpired signature the recording is not served.
"""
import hashlib
import hmac
import os
import time

from app.core.security import JWT_SECRET_KEY

LINK_HOURS = int(os.getenv("VOICE_AUDIO_LINK_HOURS", "24"))


def _sign(voice_id: str, exp: int) -> str:
    message = f"voice-audio:{voice_id}:{exp}".encode()
    return hmac.new(JWT_SECRET_KEY.encode(), message, hashlib.sha256).hexdigest()


def signed_query(voice_id: str) -> str:
    """`exp=...&sig=...` for the voice's audio URL."""
    exp = int(time.time()) + LINK_HOURS * 3600
    return f"exp={exp}&sig={_sign(voice_id, exp)}"


def is_valid(voice_id: str, exp: int | None, sig: str | None) -> bool:
    if exp is None or not sig or exp < time.time():
        return False
    return hmac.compare_digest(_sign(voice_id, exp), sig)
