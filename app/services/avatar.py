"""Profile pictures. Each upload is checked as a real image, shrunk to at most AVATAR_SIZE px,
re-saved as JPEG (which also drops EXIF data such as GPS position) and stored in the bucket under
avatars/<user id>/<random>.jpg. A new name per upload, so the app never shows a cached old picture."""

import asyncio
import uuid
from io import BytesIO

from fastapi import HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

from app.services import storage

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
AVATAR_SIZE = 512
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
# A bigger picture is refused before decoding, so a tiny file can't unpack into gigabytes.
MAX_PIXELS = 40_000_000
_READ_CHUNK = 64 * 1024
# Deleting a stored picture: tries, and the wait before the next one grows (2 s, 4 s).
REMOVE_ATTEMPTS = 3
REMOVE_RETRY_SECONDS = 2


async def _read_limited(upload: UploadFile) -> bytes:
    data = bytearray()
    while chunk := await upload.read(_READ_CHUNK):
        data.extend(chunk)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"Picture must be at most {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    if not data:
        raise HTTPException(400, "The picture is empty")
    return bytes(data)


def _to_jpeg(data: bytes) -> bytes:
    """The picture as a square-ish JPEG of at most AVATAR_SIZE px. HTTPException if not an image."""
    try:
        with Image.open(BytesIO(data)) as probe:
            if probe.format not in ALLOWED_FORMATS:
                raise HTTPException(415, "Use a JPEG, PNG or WebP picture")
            if probe.width * probe.height > MAX_PIXELS:
                raise HTTPException(413, "The picture is too large")
            probe.verify()
        # verify() leaves the image unusable: open it again to decode.
        with Image.open(BytesIO(data)) as image:
            image = ImageOps.exif_transpose(image)  # phone photos: apply the rotation, then drop EXIF
            image = image.convert("RGB")  # JPEG has no transparency
            image.thumbnail((AVATAR_SIZE, AVATAR_SIZE))
            out = BytesIO()
            image.save(out, "JPEG", quality=85, optimize=True)
            return out.getvalue()
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as error:
        raise HTTPException(400, "The file is not a valid picture") from error


async def save(user_id: int, upload: UploadFile) -> str:
    """Checks and stores the upload. Returns its bucket key."""
    if not storage.storage_configured():
        raise HTTPException(503, "Picture storage is not set up")
    data = await _read_limited(upload)
    jpeg = await asyncio.to_thread(_to_jpeg, data)
    key = f"{storage.AVATAR_PREFIX}{user_id}/{uuid.uuid4().hex}.jpg"
    try:
        await asyncio.to_thread(storage.upload_bytes, jpeg, key, "image/jpeg")
    except Exception as error:
        raise HTTPException(502, "Could not store the picture") from error
    return key


async def remove(key: str | None) -> None:
    """Deletes a stored picture, retrying with a growing wait. If every try fails it is logged as an
    error (the file is left behind; it harms no one, it only takes space)."""
    if not key or not storage.storage_configured():
        return
    for attempt in range(1, REMOVE_ATTEMPTS + 1):
        try:
            await asyncio.to_thread(storage.delete_file, key)
            return
        except Exception as error:
            if attempt == REMOVE_ATTEMPTS:
                print(
                    f"[avatar] ERROR: could not delete {key} after {REMOVE_ATTEMPTS} tries: {error}",
                    flush=True,
                )
                return
            await asyncio.sleep(REMOVE_RETRY_SECONDS * attempt)


def url_for(key: str | None) -> str | None:
    # Signing is local (no network call), so it is fine outside a thread.
    if not key or not storage.storage_configured():
        return None
    return storage.signed_url(key)
