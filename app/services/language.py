import re

SUPPORTED_LANGUAGE_IDS = {
    "ar",
    "da",
    "de",
    "el",
    "en",
    "es",
    "fi",
    "fr",
    "he",
    "hi",
    "it",
    "ja",
    "ko",
    "ms",
    "nl",
    "no",
    "pl",
    "pt",
    "ru",
    "sv",
    "sw",
    "tr",
    "zh",
}

_NAME_TO_ID = {
    "hindi": "hi",
    "hi": "hi",
    "hi-in": "hi",
    "english": "en",
    "en": "en",
    "en-in": "en",
    "punjabi": "hi",
    "pa": "hi",
    "gujarati": "hi",
    "gu": "hi",
}

MAX_CHUNK_CHARS = 280


def _has_indic_script(text: str) -> bool:
    return any("\u0900" <= char <= "\u0aff" for char in text)


def to_language_id(language: str | None, text: str = "") -> str:
    value = (language or "english").strip().lower()
    if value in SUPPORTED_LANGUAGE_IDS:
        return value
    if "hindi" in value and "english" not in value:
        return "hi"
    if value in {"hinglish", "hindi + english", "hindi+english"}:
        return "hi" if _has_indic_script(text) else "en"
    mapped = _NAME_TO_ID.get(value)
    if mapped:
        return mapped
    if _has_indic_script(text):
        return "hi"
    return "en"


def split_story_chunks(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    story = " ".join(text.split())
    if len(story) <= max_chars:
        return [story]
    parts = re.split(r"(?<=[।.!?])\s+", story)
    chunks: list[str] = []
    buf = ""
    for part in parts:
        piece = part.strip()
        if not piece:
            continue
        if buf and len(buf) + 1 + len(piece) > max_chars:
            chunks.append(buf)
            buf = piece
        else:
            buf = f"{buf} {piece}".strip()
    if buf:
        chunks.append(buf)
    out: list[str] = []
    for chunk in chunks:
        if len(chunk) <= max_chars:
            out.append(chunk)
            continue
        for index in range(0, len(chunk), max_chars):
            out.append(chunk[index : index + max_chars].strip())
    return [item for item in out if item] or [story]
