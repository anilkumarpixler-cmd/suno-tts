# Kaggle GPU cell for Suno: paste this whole file into one notebook cell and run it.
# Generated from suno-tts/colab/gpu_app.py; edit that file, not the code string below.
import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

# 0. Install Cloudflare Tunnel binary if not already present
if not shutil.which("cloudflared"):
    print("Installing Cloudflare Tunnel (cloudflared)...")
    os.system("wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb")
    os.system("dpkg -i cloudflared-linux-amd64.deb > /dev/null 2>&1")

# Kill any lingering process on port 8000 or old cloudflared processes
os.system("fuser -k 8000/tcp")
os.system("pkill -f cloudflared")
time.sleep(1)

gpu_app_code = r'''import os
import sys
import types

# Chatterbox draws a tqdm bar for every generated token: pure overhead on a server.
os.environ.setdefault("TQDM_DISABLE", "1")

# 1. Bypass torchaudio circular import / extension failure
try:
    import torchaudio._extension.utils as _ta_utils
    _ta_utils._check_cuda_version = lambda: None
except Exception:
    pass

# 2. Complete mock for perth watermarker (Python 3.12 fix)
dummy_perth = types.ModuleType("perth")


class DummyWatermarker:
    def __init__(self, *args, **kwargs): pass
    def embed(self, audio, *args, **kwargs): return audio
    def watermark(self, audio, *args, **kwargs): return audio
    def apply_watermark(self, audio, *args, **kwargs): return audio


dummy_perth.PerthImplicitWatermarker = DummyWatermarker
sys.modules["perth"] = dummy_perth

import chatterbox.tts
if hasattr(chatterbox.tts, "DummyWatermarker"):
    if not hasattr(chatterbox.tts.DummyWatermarker, "apply_watermark"):
        chatterbox.tts.DummyWatermarker.apply_watermark = lambda self, wav, sample_rate=None: wav

import asyncio
import contextlib
import hashlib
import inspect
import json
import os
import queue
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import traceback
import uuid
import wave
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse

TTL_SECONDS = 600
CONVERT_DIR = Path(tempfile.mkdtemp(prefix="suno-convert-"))
# Voice profiles and finished stories. /kaggle/working survives a kernel restart; a new Kaggle
# session starts empty and the PC pushes its saved profiles back through /v1/voices/load.
_KAGGLE_DIR = Path("/kaggle/working")
DATA_DIR = Path(os.getenv("SUNO_DATA_DIR") or (_KAGGLE_DIR / "suno-data" if _KAGGLE_DIR.is_dir() else "data"))
PROFILES_DIR = DATA_DIR / "profiles"
TTS_DIR = DATA_DIR / "tts"
MAX_CHUNK_CHARS = 280
# Live stream chunks are sized while the story is read (ChunkPlanner): each next chunk must be
# generated before the audio already waiting to be played runs out, so there is no gap.
# Smallest chunk after the first: the least text Chatterbox needs to settle on the narrator's
# voice (shorter pieces clip words or wobble); a shorter tail is merged.
MIN_PIECE_CHARS = 60
# First chunk: small, so the first sound waits for as little model time as possible. The
# earliest natural break between these two (with no punctuation before FIRST_MAX_CHARS, a phrase
# break inside it: see run_on_piece). 40 chars is ~2.5 s of speech, about what the
# app's player (ExoPlayer) buffers before it starts, so sound starts after this one chunk.
# Larger values: later first sound, but more audio waiting while chunk 2 is generated (a slow
# GPU or a short story can otherwise pause briefly before chunk 2).
FIRST_MIN_CHARS = int(os.getenv("CHATTERBOX_FIRST_MIN", "40"))
FIRST_MAX_CHARS = int(os.getenv("CHATTERBOX_FIRST_MAX", "80"))
# Chunks grow step by step: each at most this many times the one before (~40, 60, 90, 135,
# 200, 280), and only as fast as the waiting audio allows. A jump from a small chunk to a large
# one would leave too little audio waiting to generate it in (a gap).
CHUNK_GROWTH = 1.5
# Hard cap on a live chunk: the model's limit (several sentences: fewer seams, fewer calls).
LIVE_MAX_CHUNK_CHARS = MAX_CHUNK_CHARS
# Background pre-reading uses short chunks: a chunk can't be interrupted, so a story the user
# just tapped waits at most for one short chunk before it gets the GPU.
READ_PIECE_CHARS = 140
# A chunk may take at most this share of the audio still waiting (margin for a slow piece).
WAIT_SAFETY = 0.8
# Until measured: narrator speech rate, GPU seconds per audio second (rtf), fixed cost per call.
# Devanagari is read slower per character than English.
DEFAULT_CHARS_PER_SECOND = 16.0
LANGUAGE_CHARS_PER_SECOND = {"hi": 12.0}
MIN_CHARS_PER_SECOND = 8.0
MAX_CHARS_PER_SECOND = 30.0
DEFAULT_RTF = 0.7
CALL_OVERHEAD_SECONDS = 0.3
# Pause between chunks: longer after a full sentence, short after a clause cut, none after a
# cut between two words (it is one phrase). Added on top of each chunk's kept natural tail
# (TAIL_MARGIN_SECONDS) and the next chunk's lead-in (HEAD_MARGIN_SECONDS): silence at a join
# is ~0.2 s after a sentence, ~0.14 s after a comma, like one person reading.
SENTENCE_PAUSE_SECONDS = float(os.getenv("CHATTERBOX_SENTENCE_PAUSE", "0.05"))
CLAUSE_PAUSE_SECONDS = float(os.getenv("CHATTERBOX_CLAUSE_PAUSE", "0.04"))
# Every chunk of every story is sampled the same way, so the narrator sounds like one person
# reading, not separate takes. Lower temperature = steadier pitch/tone between chunks.
VOICE_TEMPERATURE = float(os.getenv("CHATTERBOX_TEMPERATURE", "0.7"))
VOICE_SEED = int(os.getenv("CHATTERBOX_SEED", "1234"))
# Chunk polish: the edges are trimmed below the voice's edge level (the louder of ~-55 dBFS and
# ~30 dB under the chunk's loudest 10 ms), so breath and hiss after the last word don't
# lengthen the join; loudness evened to ~-20 dBFS RMS. The tail margin and fade-out keep soft
# word endings (s, th).
SILENCE_LEVEL = 0.0018
EDGE_RELATIVE = 0.03
TARGET_RMS = 0.1
HEAD_MARGIN_SECONDS = 0.04
TAIL_MARGIN_SECONDS = 0.06
# Longest pause kept inside a chunk. The model sometimes stops 0.5-1.3 s after a comma or a
# sentence; such a pause is shortened to this, so the reading keeps one even pace.
MAX_PAUSE_SECONDS = float(os.getenv("CHATTERBOX_MAX_PAUSE", "0.35"))
# Fade at each shortened pause (inside silence already, so no click).
PAUSE_CUT_FADE_SECONDS = 0.005
# Every chunk starts and ends at zero: no click where chunks join.
FADE_IN_SECONDS = 0.01
FADE_OUT_SECONDS = 0.03
SENTENCE_ENDS = ("।", ".", "!", "?")
CLAUSE_ENDS = (",", ";", ":")
CLOSING_MARKS = " \"'”’)"

# Sampling strength. cfg_weight > 0 makes Chatterbox run every token twice (cond + uncond), so
# the default 0 is up to ~2x faster. CHATTERBOX_CFG=0.2 brings back the stronger sampling.
VOICE_CFG = float(os.getenv("CHATTERBOX_CFG", "0"))
VOICE_EXAGGERATION = float(os.getenv("CHATTERBOX_EXAGGERATION", "0.2"))
# GPUs used (Kaggle "GPU T4 x2" has 2): one model per GPU, so a live story generates its next
# chunks on all of them at once. CHATTERBOX_GPUS=1 keeps one.
MAX_WORKERS = int(os.getenv("CHATTERBOX_GPUS", "0") or 0)
# On by default: a live story never pauses between chunks. Its first sound waits until the
# audio ready covers the next chunk's generation plus PLAYBACK_RESERVE_SECONDS and, while
# generation is slower than speech (effective rtf >= 1), enough audio to play the whole story
# without a gap (gapless_hold_seconds). A fast GPU starts after chunk 1 or 2 as before.
# CHATTERBOX_GAPLESS=0: start after the next chunk is covered only (may pause on a slow GPU).
GAPLESS = os.getenv("CHATTERBOX_GAPLESS", "1").strip() == "1"
GAPLESS_MARGIN_SECONDS = 1.0
# Audio always kept queued beyond what the next chunk needs: a slower chunk, GPU jitter or the
# tunnel never empties the player (an empty player waits for 1 s of new audio: a gap).
PLAYBACK_RESERVE_SECONDS = 2.0

_model = None
_device = "cpu"
# Half precision is faster on GPU; CHATTERBOX_FP16=0 turns it off if a voice sounds wrong.
_fp16 = os.getenv("CHATTERBOX_FP16", "1").strip() == "1"


class Worker:
    """One model on one GPU, with its own lock, enrolled narrators and stop check."""

    def __init__(self, index: int, device: str, model) -> None:
        self.index = index
        self.device = device
        self.model = model
        self.lock = threading.Lock()
        # Checked on every T3 token of the chunk being generated (see install_preempt_hook).
        self.should_stop = None

    @property
    def cuda(self) -> bool:
        return self.device.startswith("cuda")

    def context(self):
        """Makes this worker's GPU the current one, so "cuda" inside Chatterbox means it."""
        return torch.cuda.device(self.device) if self.cuda else contextlib.nullcontext()


_workers: list[Worker] = []
# Enrolled narrators: voice_id -> conditionals, one per worker (index = Worker.index).
# A story never re-clones a voice.
VOICES_VRAM: dict[str, list] = {}
# Streams waiting for the GPU; /v1/story/read pauses between pieces while this is > 0.
_priority = threading.Condition()
_priority_waiting = 0
# GPU speed: seconds of generation per second of speech, measured at warm-up and on every chunk.
_speed = {"rtf": DEFAULT_RTF}
# (voice_id, language_id) -> characters per second of speech, measured on every live chunk.
_voice_cps: dict[tuple[str, str], float] = {}
# language_id -> GPU wall seconds per character of one chunk on one worker (beyond
# CALL_OVERHEAD_SECONDS), measured at warm-up and on every live chunk: what chunks are sized by.
_cost: dict[str, float] = {}
# Per thread: model time of the last generate_piece (without waiting for the GPU lock) and
# how long it waited for the lock.
_timing = threading.local()
# Live stream stages per story (ms since the request arrived), read by the PC's timing summary.
_timings: dict[str, dict] = {}
TIMINGS_KEPT = 50


class Preempted(Exception):
    """A chunk stopped mid-generation: a listener needs the GPU, or its listener left."""


def resolve_device() -> str:
    wanted = os.getenv("CHATTERBOX_DEVICE", "cuda").strip().lower()
    if wanted == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def detect_language_id(text: str, user_language: str = "") -> str:
    """Detects Hindi or English language automatically from text characters or payload"""
    val = (user_language or "").strip().lower()
    if val in {"hi", "hindi", "hi-in"}:
        return "hi"
    # Detect Devanagari script (Hindi characters) in text
    if any("ऀ" <= char <= "૿" for char in text):
        return "hi"
    return "en"


def load_multilingual_model(device: str):
    # Load Multilingual model for clear Hindi + English narration
    try:
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        try:
            return ChatterboxMultilingualTTS.from_pretrained(device=device, t3_model="v3")
        except TypeError:
            return ChatterboxMultilingualTTS.from_pretrained(device=device)
    except Exception as e:
        print("Multilingual fallback to standard ChatterboxTTS:", e)
        from chatterbox.tts import ChatterboxTTS
        return ChatterboxTTS.from_pretrained(device=device)


def get_workers() -> list[Worker]:
    """One model per GPU (worker 0 on the default "cuda" device, as before); loaded once."""
    global _model, _device
    if _workers:
        return _workers

    wanted = resolve_device()
    try:
        _model = load_multilingual_model(device=wanted)
        _device = wanted
    except Exception:
        if wanted == "cpu":
            raise
        _model = load_multilingual_model(device="cpu")
        _device = "cpu"
    _workers.append(Worker(0, _device, _model))
    print("Chatterbox device loaded:", _device, "Model type:", type(_model).__name__, "fp16:", _fp16)
    if _device == "cuda":
        count = torch.cuda.device_count()
        if MAX_WORKERS > 0:
            count = min(count, MAX_WORKERS)
        for index in range(1, count):
            device = f"cuda:{index}"
            try:
                with torch.cuda.device(index):
                    model = load_multilingual_model(device=device)
            except Exception as error:
                print(f"[model] could not load a second model on {device}: {error}")
                break
            _workers.append(Worker(index, device, model))
            print("Chatterbox device loaded:", device, "Model type:", type(model).__name__)
    print(f"[model] workers: {len(_workers)} ({', '.join(worker.device for worker in _workers)})")
    return _workers


def get_model():
    """Worker 0's model: enrolling, profile classes and the sample rate."""
    return get_workers()[0].model


def background_worker() -> Worker:
    """Background reads run on the last GPU (they pause anyway while a live story runs)."""
    return get_workers()[-1]


def accepted_kwargs(fn, **kwargs) -> dict:
    params = inspect.signature(fn).parameters
    return {key: value for key, value in kwargs.items() if key in params}


def attention_modules(model) -> list:
    """The T3 transformer's attention layers (empty if the model layout is different)."""
    layers = getattr(getattr(getattr(model, "t3", None), "tfmr", None), "layers", None)
    return [layer.self_attn for layer in layers or [] if hasattr(layer, "self_attn")]


def attention_hook_count() -> int:
    return sum(
        len(attn._forward_hooks) for worker in _workers for attn in attention_modules(worker.model)
    )


@contextlib.contextmanager
def no_leaked_hooks(model):
    """Chatterbox's AlignmentStreamAnalyzer adds forward hooks on every generate() and never
    removes them; each hook copies attention to the CPU on every token, so without this every
    chunk is slower than the last. Hooks added during the call are removed when it ends."""
    modules = attention_modules(model)
    before = [set(attn._forward_hooks) for attn in modules]
    try:
        yield
    finally:
        for attn, kept in zip(modules, before):
            for key in [key for key in attn._forward_hooks if key not in kept]:
                attn._forward_hooks.pop(key, None)
                getattr(attn, "_forward_hooks_with_kwargs", {}).pop(key, None)
                getattr(attn, "_forward_hooks_always_called", {}).pop(key, None)


def install_preempt_hook(worker: Worker) -> None:
    """A chunk can't be cut short by Chatterbox itself, so a waiting listener would sit through
    a whole background chunk (or one of a story the user left). This hook runs before every T3
    token and aborts the chunk within one token when its `should_stop` says so. Installed once
    per worker, on the transformer itself: no_leaked_hooks only cleans the attention layers."""
    tfmr = getattr(getattr(worker.model, "t3", None), "tfmr", None)
    if tfmr is None:
        print("[model] no T3 transformer found; chunks can't be preempted")
        return

    def check(_module, _args):
        stop = worker.should_stop
        if stop is not None and stop():
            raise Preempted()

    tfmr.register_forward_pre_hook(check)


def conds_class(model):
    current = getattr(model, "conds", None)
    if current is not None:
        return type(current)
    try:
        from chatterbox.mtl_tts import Conditionals
    except ImportError:
        from chatterbox.tts import Conditionals
    return Conditionals


def find_ffmpeg() -> str | None:
    for name in ("ffmpeg.exe", "ffmpeg"):
        found = shutil.which(name)
        if found:
            return found
    for candidate in (
        Path("/usr/bin/ffmpeg"),
        Path("/usr/local/bin/ffmpeg"),
    ):
        if candidate.exists():
            return str(candidate)
    return None


def require_ffmpeg() -> str:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise HTTPException(500, "ffmpeg not found.")
    return ffmpeg


def prompt_to_wav(src: Path) -> Path:
    dest = src.with_suffix(".wav")
    if src.suffix.lower() == ".wav" and src.exists():
        return src
    result = subprocess.run(
        [require_ffmpeg(), "-y", "-i", str(src), "-ac", "1", "-ar", "24000", str(dest)],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0 or not dest.exists() or dest.stat().st_size == 0:
        raise HTTPException(400, "Could not convert audio prompt to WAV")
    return dest


def save_upload(job_id: str, filename: str | None, data: bytes, default_suffix: str) -> Path:
    suffix = Path(filename or f"upload{default_suffix}").suffix or default_suffix
    path = CONVERT_DIR / f"{job_id}-upload{suffix}"
    path.write_bytes(data)
    if path.stat().st_size == 0:
        raise HTTPException(400, "Uploaded file is empty")
    return path


def as_mono(wav) -> torch.Tensor:
    tensor = wav.detach().float().cpu() if isinstance(wav, torch.Tensor) else torch.tensor(wav).float()
    return tensor.reshape(1, -1)


# --- voice profiles ------------------------------------------------------------------


def profile_path(voice_id: str) -> Path:
    return PROFILES_DIR / f"{voice_id}.pt"


def load_profile_file(voice_id: str, path: Path, keep: object | None = None) -> list:
    """The narrator on every worker: its own copy on each GPU (`keep`: worker 0's, if in memory)."""
    copies = []
    for worker in get_workers():
        if worker.index == 0 and keep is not None:
            copies.append(keep)
            continue
        copies.append(conds_class(worker.model).load(path, map_location=worker.device).to(worker.device))
    VOICES_VRAM[voice_id] = copies
    return copies


def get_profile(voice_id: str) -> list:
    """Warm profile from VRAM (one per worker), else from disk. 409 tells the PC to push its
    saved copy."""
    conds = VOICES_VRAM.get(voice_id)
    if conds is not None:
        return conds
    path = profile_path(voice_id)
    if path.exists():
        return load_profile_file(voice_id, path)
    raise HTTPException(409, "voice_not_loaded")


def load_saved_profiles() -> None:
    """Startup: every narrator saved on this disk goes to VRAM before the first story."""
    for path in sorted(PROFILES_DIR.glob("*.pt")):
        try:
            load_profile_file(path.stem, path)
            print(f"[voice] loaded saved profile {path.stem}")
        except Exception as error:
            print(f"[voice] could not load {path.name}: {error}")


# --- story cache ---------------------------------------------------------------------


def story_cache_id(voice_id: str, language: str, text: str) -> str:
    key = f"{voice_id}|{(language or 'English').strip().lower()}|{text.strip()}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def cached_story(cid: str) -> tuple[Path, float] | None:
    path = TTS_DIR / f"{cid}.wav"
    if not path.exists():
        return None
    try:
        duration = float(json.loads((TTS_DIR / f"{cid}.json").read_text())["duration"])
    except Exception:
        duration = 0.0
    return path, duration


def save_story(cid: str, voice_id: str, wav: bytes, duration: float) -> None:
    TTS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = TTS_DIR / f"{cid}.tmp"
    tmp.write_bytes(wav)
    tmp.replace(TTS_DIR / f"{cid}.wav")
    (TTS_DIR / f"{cid}.mp3").unlink(missing_ok=True)
    (TTS_DIR / f"{cid}.json").write_text(json.dumps({"duration": duration, "voice_id": voice_id}))


def cached_pcm(path: Path) -> bytes:
    """A saved story's PCM samples (the WAV without its header)."""
    with wave.open(str(path), "rb") as src:
        return src.readframes(src.getnframes())


def purge_mp3_stories() -> None:
    """Stories saved before the switch to WAV are read again (as WAV) on their next play."""
    for meta in TTS_DIR.glob("*.json"):
        meta.with_suffix(".mp3").unlink(missing_ok=True)


def delete_voice_stories(voice_id: str) -> None:
    """A re-enrolled voice sounds different: its old stories must not be served again."""
    for meta in TTS_DIR.glob("*.json"):
        try:
            if json.loads(meta.read_text()).get("voice_id") != voice_id:
                continue
        except Exception:
            continue
        meta.with_suffix(".wav").unlink(missing_ok=True)
        meta.with_suffix(".mp3").unlink(missing_ok=True)
        meta.unlink(missing_ok=True)


# --- generation ----------------------------------------------------------------------


def leading_piece(text: str, limit: int) -> str:
    """Start of `text` up to `limit` chars: cut at a sentence end, else a clause break, else a space."""
    if len(text) <= limit:
        return text
    head = text[: limit + 1]
    for pattern in (r"[।.!?](?=\s)", r"[,;:](?=\s)"):
        ends = [match.end() for match in re.finditer(pattern, head)]
        # Not a tiny fragment: very short pieces make Chatterbox sound clipped.
        if ends and ends[-1] >= limit // 3:
            return text[: ends[-1]]
    space = head.rfind(" ")
    return text[:space] if space > 0 else text[:limit]


def split_story_chunks(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Sentence groups up to `max_chars`; an overlong sentence is cut at clauses/words, never mid-word."""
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
        while chunk:
            piece = leading_piece(chunk, max_chars)
            out.append(piece.strip())
            chunk = chunk[len(piece) :].strip()
    return [item for item in out if item] or [story]


def plan_pieces(text: str) -> list[str]:
    """Background read: sentence groups (one generate() call on a long story would cut off)."""
    return split_story_chunks(" ".join(text.split()), READ_PIECE_CHARS)


# A sentence or clause end, with any closing quote/bracket after it.
SENTENCE_END_RE = re.compile("[।.!?][" + re.escape(CLOSING_MARKS.strip()) + r"]*(?=\s|$)")
CLAUSE_END_RE = re.compile("[,;:][" + re.escape(CLOSING_MARKS.strip()) + r"]*(?=\s)")


# A phrase starts at a joining word: a chunk without punctuation in its budget ends just before
# one, so both halves are whole phrases (no pause is added there; `speakable` gives the model a
# comma, so the tone carries on into the next chunk).
PHRASE_BREAK_RE = re.compile(
    r"\s(?=(?:and|but|or|so|because|when|while|where|which|who|whose|that|then|as|after|before"
    r"|until|though|although|if|with|without|through|into|across|under|over|at|by|for|from|in"
    r"|on|near|behind|beside|between|along|around|toward|towards|past|inside|outside"
    r"|और|लेकिन|मगर|क्योंकि|जब|तब|तो|कि|जो|जहाँ|जहां|फिर|या|ताकि|जबकि)(?:\s|[,;:]|$))",
    re.IGNORECASE,
)
# A plain word break never ends a chunk on a word that leads into the next one ("the", "of"),
# nor starts one with a word that belongs to the one before (Hindi postpositions, "है").
LEADING_WORDS = {"a", "an", "the", "of", "to", "my", "his", "her", "their", "its", "our", "your", "this", "these", "those", "very"}
CLINGING_WORDS = {"में", "से", "को", "का", "की", "के", "ने", "पर", "तक", "है", "हैं", "था", "थी", "थे", "भी", "ही", "नहीं"}


def word_break(rest: str, min_chars: int, max_chars: int, leaves_full_tail) -> int | None:
    """Last space inside the budget that doesn't split a phrase's lead-in from its word."""
    spaces = [
        index for index in range(min_chars, min(max_chars, len(rest) - 1) + 1)
        if rest[index] == " " and leaves_full_tail(index)
    ]
    for space in reversed(spaces):
        before = rest[:space].rsplit(" ", 1)[-1].strip(CLOSING_MARKS).lower()
        after = rest[space + 1 :].split(" ", 1)[0].strip(CLOSING_MARKS + ",;:।.!?")
        if before not in LEADING_WORDS and after not in CLINGING_WORDS:
            return space
    return spaces[-1] if spaces else None


def run_on_piece(rest: str, min_chars: int, max_chars: int) -> str:
    """No sentence or clause end inside the budget (`max_chars`). A chunk never runs far past its
    budget: a much longer one can't be generated before the waiting audio runs out (a pause).
    Preferred cuts, in order: a sentence or clause end inside the safety margin (WAIT_SAFETY);
    the last phrase break (before a joining word) inside the budget; the last word break inside
    it. Never inside a word. The rest keeps at least MIN_PIECE_CHARS."""
    max_chars = max(min_chars, min(max_chars, LIVE_MAX_CHUNK_CHARS))
    over = min(int(max_chars / WAIT_SAFETY), LIVE_MAX_CHUNK_CHARS)

    def leaves_full_tail(end: int) -> bool:
        return end >= len(rest) or len(rest) - end >= MIN_PIECE_CHARS

    ends = sorted(
        match.end()
        for pattern in (SENTENCE_END_RE, CLAUSE_END_RE)
        for match in pattern.finditer(rest[: over + 1])
        if match.end() >= min_chars and leaves_full_tail(match.end())
    )
    if ends:
        return rest[: ends[0]]
    if len(rest) <= over:
        return rest
    head = rest[: max_chars + 1]
    phrases = [match.start() for match in PHRASE_BREAK_RE.finditer(head) if match.start() >= min_chars and leaves_full_tail(match.start())]
    if phrases:
        return rest[: phrases[-1]]
    space = word_break(rest, min_chars, max_chars, leaves_full_tail)
    if space is not None:
        return rest[:space]
    # No word break between min and the budget: end at the next one (never inside a word).
    after = rest.find(" ", max_chars)
    return rest if after < 0 else rest[:after]


def next_piece(rest: str, max_chars: int, min_chars: int = MIN_PIECE_CHARS) -> str:
    """Start of `rest` for the next live chunk, at most `max_chars` (the size that can be generated
    before the waiting audio runs out) and at least `min_chars`. Preferred cuts, in order:
    1. whole sentences up to `max_chars`;
    2. one whole sentence a little longer, still inside the safety margin (WAIT_SAFETY);
    3. a clause break up to `max_chars`; 4. a phrase or word break inside it (`run_on_piece`).
    Never far past `max_chars`: that is what made a pause after a small chunk.
    Never leaves a tail shorter than MIN_PIECE_CHARS (it would clip): such a tail joins this chunk
    when that still fits the margin, otherwise this chunk ends early enough to leave a full one."""
    if len(rest) <= max_chars:
        return rest
    if len(rest) - max_chars < MIN_PIECE_CHARS:
        if len(rest) <= min(max_chars / WAIT_SAFETY, LIVE_MAX_CHUNK_CHARS):
            return rest
        max_chars = len(rest) - MIN_PIECE_CHARS
        if max_chars < min_chars:
            return rest
    over = min(int(max_chars / WAIT_SAFETY), LIVE_MAX_CHUNK_CHARS)
    sentence_ends = [match.end() for match in SENTENCE_END_RE.finditer(rest[: over + 1])]
    fits = [end for end in sentence_ends if min_chars <= end <= max_chars]
    if fits:
        return rest[: fits[-1]]
    near = [end for end in sentence_ends if max(min_chars, max_chars) < end <= over]
    if near:
        return rest[: near[0]]
    head = rest[: max_chars + 1]
    clauses = [match.end() for match in CLAUSE_END_RE.finditer(head) if match.end() >= min_chars]
    if clauses:
        return rest[: clauses[-1]]
    return run_on_piece(rest, min_chars, max_chars)


def first_piece(rest: str) -> str:
    """The story's first live chunk, small for a quick first sound: the earliest natural break
    between FIRST_MIN_CHARS and FIRST_MAX_CHARS. Preferred cuts: a sentence end, then a clause
    break; with neither, a phrase or word break inside FIRST_MAX_CHARS (`run_on_piece`).
    The rest keeps at least MIN_PIECE_CHARS; a story too short to leave that is one chunk."""
    limit = min(FIRST_MAX_CHARS, len(rest) - MIN_PIECE_CHARS)
    if len(rest) <= FIRST_MAX_CHARS or limit < FIRST_MIN_CHARS:
        return rest
    head = rest[: limit + 1]
    for pattern in (SENTENCE_END_RE, CLAUSE_END_RE):
        ends = [match.end() for match in pattern.finditer(head) if FIRST_MIN_CHARS <= match.end() <= limit]
        if ends:
            return rest[: ends[0]]
    return run_on_piece(rest, FIRST_MIN_CHARS, limit)


def note_speed(model_seconds: float, speech_seconds: float, weight: float = 0.5) -> None:
    """Running GPU speed (rtf) from one generated piece; the fixed call cost is left out."""
    if speech_seconds < 0.5:
        return
    sample = max(0.05, (model_seconds - CALL_OVERHEAD_SECONDS) / speech_seconds)
    _speed["rtf"] = round((1 - weight) * _speed["rtf"] + weight * sample, 3)


def default_cps(language_id: str) -> float:
    return LANGUAGE_CHARS_PER_SECOND.get(language_id, DEFAULT_CHARS_PER_SECOND)


def seconds_per_char(language_id: str) -> float:
    """GPU wall seconds per character for this language (until measured: English, else the
    default rtf at the language's speech rate)."""
    return _cost.get(language_id) or _cost.get("en") or DEFAULT_RTF / default_cps(language_id)


def chunk_cost(chars: int, language_id: str) -> float:
    """Expected GPU wall seconds for one chunk of `chars` characters on one worker."""
    return CALL_OVERHEAD_SECONDS + chars * seconds_per_char(language_id)


def note_cost(language_id: str, wall_seconds: float, chars: int, weight: float = 0.5) -> None:
    """Running wall cost per character from one generated chunk (lock wait, model and call
    overhead included). Never below the latest sample: a slow chunk shrinks the next one at
    once instead of after several gaps; a fast one lowers it gradually."""
    if chars < 10:
        return
    sample = max(0.002, (wall_seconds - CALL_OVERHEAD_SECONDS) / chars)
    old = _cost.get(language_id)
    average = sample if old is None else (1 - weight) * old + weight * sample
    _cost[language_id] = round(max(average, sample), 5)


class ChunkPlanner:
    """Live-stream chunks sized from the story's length and the audio already waiting: each next
    chunk must be generated before the audio still to be played runs out (no gap). The first
    chunk is small (`first_piece`); chunks then grow step by step, at most CHUNK_GROWTH times
    the one before and only as the waiting audio allows, up to LIVE_MAX_CHUNK_CHARS.
    Chunk generation is planned from its measured wall cost (`chunk_cost`), not a guessed rate."""

    def __init__(self, text: str, voice_id: str, language_id: str) -> None:
        self.rest = " ".join(text.split())
        self.total = len(self.rest)
        self.voice_id = voice_id
        self.language_id = language_id
        self.cps = _voice_cps.get((voice_id, language_id), default_cps(language_id))
        # Seconds of audio generated but not yet played, as of `updated`. It only drains once
        # the listener plays (`start`); while the first chunks are held back it only grows.
        self.waiting = 0.0
        self.playing = False
        self.updated = time.perf_counter()
        # Chunks written to the listener (count) and chunks planned (planned >= count: the next
        # chunk is planned while earlier ones are still generating or being written).
        self.count = 0
        self.planned = 0
        # Expected wall cost of each planned chunk not yet done, in story order.
        self.pending: deque[float] = deque()
        # Length of the chunk before: the next one grows from it (CHUNK_GROWTH).
        self.last_chars = 0
        # Listener-side gaps so far (should stay 0).
        self.stalls = 0
        self.gap_seconds = 0.0

    def start(self) -> None:
        """The held audio went out: from now on the waiting audio drains in real time."""
        self.playing = True
        self.updated = time.perf_counter()

    def waiting_now(self) -> float:
        if not self.playing:
            return self.waiting
        return max(0.0, self.waiting - (time.perf_counter() - self.updated))

    def limits(self, ahead_seconds: float = 0.0) -> tuple[int, int]:
        """(max, min) characters for a chunk after the first. `ahead_seconds`: audio of chunks
        generated or generating but not yet recorded (`done`) that plays before this one."""
        budget = WAIT_SAFETY * (self.waiting_now() + ahead_seconds - PLAYBACK_RESERVE_SECONDS) - CALL_OVERHEAD_SECONDS
        chars = min(int(budget / seconds_per_char(self.language_id)), int(self.last_chars * CHUNK_GROWTH))
        return max(MIN_PIECE_CHARS, min(LIVE_MAX_CHUNK_CHARS, chars)), MIN_PIECE_CHARS

    def next(self, ahead_seconds: float = 0.0) -> str:
        """The next chunk ('' when the story is done)."""
        if not self.rest:
            return ""
        if self.planned == 0:
            piece = first_piece(self.rest)
        else:
            piece = next_piece(self.rest, *self.limits(ahead_seconds))
        self.rest = self.rest[len(piece) :].strip()
        piece = piece.strip()
        self.last_chars = len(piece)
        self.planned += 1
        self.pending.append(chunk_cost(len(piece), self.language_id))
        return piece

    def next_cost(self) -> float:
        """Expected wall cost of the next chunk still to arrive (0 when none is planned)."""
        return self.pending[0] if self.pending else 0.0

    def seconds_of(self, piece: str) -> float:
        """Expected speech length of a piece at this narrator's measured rate."""
        return len(piece) / max(self.cps, MIN_CHARS_PER_SECOND)

    @property
    def final(self) -> bool:
        return not self.rest

    def done(self, piece: str, wall_cost: float, model_seconds: float, speech_seconds: float, chunk_seconds: float) -> float:
        """Records a generated chunk (`chunk_seconds` includes the pause before it; `wall_cost`
        its GPU wall time). Returns the gap it caused for the listener: 0 when it was ready
        before the waiting audio ran out."""
        now = time.perf_counter()
        gap = 0.0
        if self.playing:
            elapsed = now - self.updated
            gap = max(0.0, elapsed - self.waiting)
            self.waiting = max(0.0, self.waiting - elapsed)
        self.waiting += chunk_seconds
        self.updated = now
        if gap > 0:
            self.stalls += 1
            self.gap_seconds += gap
        if self.pending:
            self.pending.popleft()
        if speech_seconds >= 0.5:
            # Weights sum to 1; clamped so one odd chunk (long breath, clipped word) can't drag
            # the rate off and shrink every later chunk (more calls = slower = gaps).
            sample = len(piece) / speech_seconds
            self.cps = min(MAX_CHARS_PER_SECOND, max(MIN_CHARS_PER_SECOND, 0.7 * self.cps + 0.3 * sample))
            _voice_cps[(self.voice_id, self.language_id)] = round(self.cps, 2)
        note_speed(model_seconds, speech_seconds)
        note_cost(self.language_id, wall_cost, len(piece))
        self.count += 1
        return gap


def speakable(piece: str, final: bool, language_id: str) -> str:
    """Text as sent to the model: a piece without closing punctuation gets some, so Chatterbox
    finishes the last word instead of trailing off. The story text (cache id) is unchanged."""
    if piece.rstrip(CLOSING_MARKS).endswith(SENTENCE_ENDS + CLAUSE_ENDS):
        return piece
    # Mid-story a comma keeps the tone going into the next chunk; the story's end gets a stop.
    mark = ("।" if language_id == "hi" else ".") if final else ","
    return piece.rstrip() + mark


def generate_piece(
    text: str,
    conds,
    language_id: str,
    final: bool = True,
    should_stop=None,
    worker: Worker | None = None,
) -> torch.Tensor:
    """One chunk in an enrolled voice (no recording, no re-cloning) -> (1, n) CPU.
    Same profile, language, sampling settings and seed for every chunk of a story.
    `conds`: the narrator's profile on `worker`'s GPU (worker 0 when not given).
    `final`: the story's last chunk (decides the closing mark `speakable` adds).
    `should_stop`: checked on every token; True aborts the chunk with Preempted."""
    global _fp16
    worker = worker or get_workers()[0]
    text = speakable(text, final, language_id)
    model = worker.model
    kwargs = accepted_kwargs(
        model.generate,
        language_id=language_id,
        exaggeration=VOICE_EXAGGERATION,
        cfg_weight=VOICE_CFG,
        temperature=VOICE_TEMPERATURE,
    )
    asked = time.perf_counter()
    with worker.lock:
        waited = time.perf_counter() - asked
        _timing.waited = waited
        if waited > 0.2:
            print(f"[gpu] worker {worker.index} waited {waited:.1f}s for GPU (busy)")
        if should_stop is not None and should_stop():
            raise Preempted()
        model.conds = conds
        started = time.perf_counter()
        worker.should_stop = should_stop
        try:
            with worker.context(), no_leaked_hooks(model), torch.inference_mode():
                if len(_workers) > 1 and worker.cuda:
                    # This GPU's generator only: workers running at once don't reseed each other.
                    torch.cuda.manual_seed(VOICE_SEED)
                else:
                    torch.manual_seed(VOICE_SEED)
                if _fp16 and worker.cuda:
                    try:
                        with torch.autocast("cuda", dtype=torch.float16):
                            return as_mono(model.generate(text, **kwargs))
                    except Preempted:
                        raise
                    except Exception as error:
                        _fp16 = False
                        print(f"[model] fp16 failed ({error}); using fp32 from now on")
                return as_mono(model.generate(text, **kwargs))
        finally:
            worker.should_stop = None
            # Model time only (not the wait for the GPU above): the logged rtf. ChunkPlanner plans
            # with the chunk's whole wall time (note_cost).
            _timing.seconds = time.perf_counter() - started


def cap_pauses(samples: torch.Tensor, sr: int, edge: float) -> torch.Tensor:
    """Shortens every pause inside a chunk that is longer than MAX_PAUSE_SECONDS (the middle of
    it is cut out, with a short fade on both sides), so long model pauses don't break the pace."""
    frame = max(1, int(sr * 0.01))
    keep = max(1, int(MAX_PAUSE_SECONDS * sr / frame))
    usable = samples[: samples.numel() // frame * frame]
    if usable.numel() == 0:
        return samples
    quiet = (usable.reshape(-1, frame).pow(2).mean(dim=1).sqrt() <= edge).tolist()
    cuts: list[tuple[int, int]] = []
    run = None
    for index, is_quiet in enumerate(quiet):
        if is_quiet:
            if run is None:
                run = index
            continue
        if run is not None and index - run > keep:
            # Half the kept pause stays on each side of the cut.
            cuts.append(((run + keep // 2) * frame, (index - (keep - keep // 2)) * frame))
        run = None
    if not cuts:
        return samples
    fade = max(1, int(sr * PAUSE_CUT_FADE_SECONDS))
    parts: list[torch.Tensor] = []
    pos = 0
    for cut_from, cut_to in cuts + [(samples.numel(), samples.numel())]:
        part = samples[pos:cut_from].clone()
        n = min(fade, part.numel() // 2)
        if n and pos > 0:
            part[:n] *= torch.linspace(0.0, 1.0, n)
        if n and cut_from < samples.numel():
            part[-n:] *= torch.linspace(1.0, 0.0, n)
        parts.append(part)
        pos = cut_to
    return torch.cat(parts)


def polish_chunk(wav: torch.Tensor, sr: int, gain: float | None = None) -> tuple[torch.Tensor, float | None]:
    """Trims silence at the edges, shortens long pauses inside (`cap_pauses`) and sets the
    loudness, so chunks join like one reading.
    `gain`: the story's gain, measured on its first chunk and passed for every later one. A gain
    per chunk lifted soft chunks and pushed loud ones down, so neighbours sounded like separate
    takes. Returns (samples, gain to pass for the next chunk)."""
    samples = wav.reshape(-1)
    frame = max(1, int(sr * 0.01))
    usable = samples[: samples.numel() // frame * frame]
    if usable.numel() == 0:
        return wav, gain
    levels = usable.reshape(-1, frame).pow(2).mean(dim=1).sqrt()
    # Relative to this chunk: breath and hiss after the last word count as silence.
    edge = max(SILENCE_LEVEL, EDGE_RELATIVE * float(levels.max()))
    voiced = (levels > edge).nonzero().flatten()
    if voiced.numel() == 0:
        return wav, gain
    start = max(0, int(voiced[0]) * frame - int(sr * HEAD_MARGIN_SECONDS))
    end = min(samples.numel(), (int(voiced[-1]) + 1) * frame + int(sr * TAIL_MARGIN_SECONDS))
    samples = cap_pauses(samples[start:end], sr, edge)
    rms = float(samples.pow(2).mean().sqrt())
    peak = float(samples.abs().max())
    if gain is None and rms > 0:
        # Limited gain: a quiet story is lifted, never distorted.
        gain = min(2.0, max(0.2, TARGET_RMS / rms))
    if gain is not None and peak > 0:
        # No clipping: only a chunk that would clip is turned down below the story's gain.
        samples = samples * min(gain, 0.98 / peak)
    samples = samples.clamp(-1.0, 1.0)
    fade_in = min(samples.numel() // 2, int(sr * FADE_IN_SECONDS))
    fade_out = min(samples.numel() // 2, int(sr * FADE_OUT_SECONDS))
    if fade_in:
        samples[:fade_in] *= torch.linspace(0.0, 1.0, fade_in)
    if fade_out:
        samples[-fade_out:] *= torch.linspace(1.0, 0.0, fade_out)
    return samples.reshape(1, -1), gain


def pause_after(piece: str, sr: int) -> bytes:
    """Silence (PCM16) between a chunk and the next one."""
    ending = piece.rstrip(CLOSING_MARKS)
    if ending.endswith(SENTENCE_ENDS):
        seconds = SENTENCE_PAUSE_SECONDS
    elif ending.endswith(CLAUSE_ENDS):
        seconds = CLAUSE_PAUSE_SECONDS
    else:
        return b""
    return bytes(int(sr * seconds) * 2)


def log_story_start(voice_id: str, language_id: str, chunks: int | str) -> None:
    print(
        f"[story] voice_id={voice_id} using saved profile, no cloning required "
        f"(lang={language_id}, chunks={chunks}, temp={VOICE_TEMPERATURE}, seed={VOICE_SEED}, fp16={_fp16})"
    )


def gapless_hold_seconds(left_chars: int, left_seconds: float, language_id: str) -> float:
    """Audio to have ready before a live story's first sound so the rest can't run dry. With
    generation slower than speech, generating the rest takes longer than playing it: the
    difference must be waiting before the start, plus enough to generate the smallest chunk at
    the end (the planner never plans smaller). 0 when generation is clearly faster than speech:
    then the planner alone keeps the next chunk ready."""
    if not GAPLESS or left_chars <= 0:
        return 0.0
    workers = max(1, len(_workers))
    chunks_left = left_chars / ((MIN_PIECE_CHARS + LIVE_MAX_CHUNK_CHARS) / 2) + 1
    generate_s = (left_chars * seconds_per_char(language_id) + chunks_left * CALL_OVERHEAD_SECONDS) / workers
    # With the planner's margin: a GPU only just faster than speech still runs dry when a few
    # chunks come out slower than measured.
    deficit = generate_s / WAIT_SAFETY - left_seconds
    if deficit <= 0:
        return 0.0
    return deficit + chunk_cost(MIN_PIECE_CHARS, language_id) / WAIT_SAFETY + GAPLESS_MARGIN_SECONDS


def live_chunks(planner: "ChunkPlanner", conds: list, language_id: str, cancelled: threading.Event, generate=None):
    """A live story's chunks generated on every worker at once, yielded in story order as
    (piece, wav, model_seconds, lock_wait_seconds, wall_seconds). One chunk per worker is in
    flight; each is planned with the audio of the chunks before it not yet recorded by the
    planner (`ahead_seconds`). A finished chunk's worker gets its next chunk before the finished
    one is yielded, so the GPU never idles while the caller polishes and writes it.
    Stopping (`cancelled`, or the caller leaving) aborts the running chunks within one token."""
    generate = generate or generate_piece
    workers = get_workers()
    sr = float(getattr(workers[0].model, "sr", 24000))
    free: queue.Queue = queue.Queue()
    for worker in workers:
        free.put(worker)
    stop = threading.Event()

    def should_stop() -> bool:
        return cancelled.is_set() or stop.is_set()

    def job(piece: str, final: bool):
        worker = free.get()
        started = time.perf_counter()
        try:
            wav = generate(piece, conds[worker.index], language_id, final, should_stop=should_stop, worker=worker)
            return wav, _timing.seconds, _timing.waited, time.perf_counter() - started
        finally:
            free.put(worker)

    in_flight: deque = deque()

    def refill(pool, finished_seconds: float = 0.0) -> None:
        while len(in_flight) < len(workers) and not should_stop():
            ahead = finished_seconds + sum(planner.seconds_of(item[0]) for item in in_flight)
            piece = planner.next(ahead)
            if not piece:
                break
            in_flight.append((piece, pool.submit(job, piece, planner.final)))

    with ThreadPoolExecutor(max_workers=len(workers), thread_name_prefix="live") as pool:
        try:
            refill(pool)
            while in_flight:
                piece, future = in_flight.popleft()
                result = future.result()
                # Its audio isn't in planner.waiting until the caller records it (`done`).
                refill(pool, result[0].shape[-1] / sr)
                yield (piece, *result)
        finally:
            stop.set()
            for _, future in in_flight:
                future.cancel()


def wait_for_streams() -> None:
    with _priority:
        while _priority_waiting > 0:
            _priority.wait()


def claim_priority() -> None:
    global _priority_waiting
    with _priority:
        _priority_waiting += 1


def release_priority() -> None:
    global _priority_waiting
    with _priority:
        _priority_waiting -= 1
        _priority.notify_all()


def streams_waiting() -> bool:
    """A background chunk stops for this: a listener (or an enroll) needs the GPU."""
    return _priority_waiting > 0


def note_timing(key: str, stage: str, value) -> None:
    timings = _timings.setdefault(key, {})
    timings[stage] = value
    while len(_timings) > TIMINGS_KEPT:
        _timings.pop(next(iter(_timings)))


def to_pcm16(wav: torch.Tensor) -> bytes:
    samples = wav.reshape(-1).clamp(-1.0, 1.0)
    return (samples * 32767.0).to(torch.int16).numpy().tobytes()


def wav_file(pcm: bytes, sample_rate: int) -> bytes:
    """One story as a WAV file: mono 16-bit PCM at the model's rate, no lossy encoding."""
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + len(pcm), b"WAVE",
        b"fmt ", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16,
        b"data", len(pcm),
    ) + pcm


def effective_rtf() -> float:
    """GPU seconds per second of speech for a live story: chunks run on every worker at once."""
    return _speed["rtf"] / max(1, len(_workers))


def warm_up(worker: Worker) -> None:
    """Short generate() at startup with the model's built-in voice, so the first story
    doesn't pay the CUDA warm-up."""
    model = worker.model
    conds = getattr(model, "conds", None)
    if conds is None:
        print(f"[model] worker {worker.index}: no built-in voice; warm-up skipped")
        return
    started = time.perf_counter()
    try:
        # Also settles fp16 vs fp32 before any story, so a story never switches mid-way.
        generate_piece("Hello, this is a short warm up.", conds, "en", worker=worker)
        if "Multilingual" in type(model).__name__:
            generate_piece("नमस्ते, यह एक छोटा परीक्षण है।", conds, "hi", worker=worker)
        # Measured once CUDA is warm: the GPU speed and per-language cost live chunks are first
        # sized with (a chunk-sized sentence each, about MIN_PIECE_CHARS long).
        samples = [("en", "Once upon a time, a little rabbit hopped through the quiet forest.")]
        if "Multilingual" in type(model).__name__:
            samples.append(("hi", "एक बार की बात है, एक छोटा खरगोश शांत जंगल में उछलता हुआ जा रहा था।"))
        for language_id, text in samples:
            wav = generate_piece(text, conds, language_id, worker=worker)
            if language_id == "en":
                note_speed(_timing.seconds, wav.shape[-1] / float(getattr(model, "sr", 24000)), weight=1.0)
            note_cost(language_id, _timing.waited + _timing.seconds, len(text))
    except Exception as error:
        print(f"[model] worker {worker.index}: warm-up failed: {error}")
        return
    print(
        f"[model] worker {worker.index} ({worker.device}) warm-up done in {time.perf_counter() - started:.1f}s "
        f"(fp16={_fp16}, cfg={VOICE_CFG}, rtf={_speed['rtf']}, s/char={_cost})"
    )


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
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    TTS_DIR.mkdir(parents=True, exist_ok=True)
    purge_mp3_stories()
    for worker in get_workers():
        install_preempt_hook(worker)
        warm_up(worker)
    load_saved_profiles()
    print(
        f"[model] ready: device={_device} workers={len(_workers)} voices={len(VOICES_VRAM)} "
        f"rtf={_speed['rtf']} effective_rtf={effective_rtf():.3f} data={DATA_DIR}"
    )
    if effective_rtf() >= 1.0:
        effect = (
            "a new story's first sound waits a little longer so it plays without gaps"
            if GAPLESS
            else "stories may pause between chunks (CHATTERBOX_GAPLESS=0)"
        )
        print(
            f"[model] WARNING: generation is slower than speech (effective rtf >= 1): {effect}. "
            f"Use GPU T4 x2{' or CHATTERBOX_CFG=0' if VOICE_CFG > 0 else ''}."
        )
    yield


app = FastAPI(title="Suno Colab GPU", version="2.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "role": "gpu_app",
        "ok": True,
        "device": _device if _model is not None else resolve_device(),
        "multilingual": _model is not None and "Multilingual" in type(_model).__name__,
        "ffmpeg": find_ffmpeg() is not None,
        "fp16": _fp16,
        # Seconds of generation per second of speech (one GPU), and for a live story on all GPUs:
        # effective_rtf must stay below 1 for gap-free stories without a start wait.
        "rtf": _speed["rtf"],
        "workers": len(_workers),
        "effective_rtf": round(effective_rtf(), 3),
        # GPU wall seconds per character of a live chunk, per language: what chunks are sized by.
        "seconds_per_char": _cost,
        "gapless": GAPLESS,
        "cfg": VOICE_CFG,
        "voices": len(VOICES_VRAM),
        "voice_ids": sorted(VOICES_VRAM),
        # Forward hooks on the attention layers; must stay the same between stories (no leak).
        "attn_hooks": attention_hook_count(),
    }


@app.get("/")
def root():
    return health()


@app.post("/v1/voices/enroll")
async def enroll_voice(voice_id: str = Form(...), audio: UploadFile = File(...)):
    """Clones a narrator once from its recording; returns the profile (.pt) the PC keeps."""
    cleanup_old_files()
    prompt_wav = prompt_to_wav(save_upload(uuid.uuid4().hex[:16], audio.filename, await audio.read(), ".m4a"))

    def run() -> float:
        worker = get_workers()[0]
        model = worker.model
        started = time.perf_counter()
        # Someone is waiting for this voice: background reads pause, cloning waits at most one chunk.
        claim_priority()
        try:
            with worker.lock, worker.context(), no_leaked_hooks(model):
                model.prepare_conditionals(
                    str(prompt_wav), **accepted_kwargs(model.prepare_conditionals, exaggeration=0.5)
                )
                conds = model.conds
        finally:
            release_priority()
        PROFILES_DIR.mkdir(parents=True, exist_ok=True)
        conds.save(profile_path(voice_id))
        # Worker 0 keeps the clone in memory; every other GPU loads its own copy of the profile.
        load_profile_file(voice_id, profile_path(voice_id), keep=conds)
        delete_voice_stories(voice_id)
        return time.perf_counter() - started

    try:
        took = await asyncio.to_thread(run)
    except Exception as error:
        traceback.print_exc()
        raise HTTPException(500, f"Enroll failed: {error}") from error
    print(f"[voice] enrolled {voice_id} in {took:.1f}s")
    # X-Voice-Loaded: the narrator is in VRAM now, so the PC can mark it ready for stories.
    return Response(
        content=profile_path(voice_id).read_bytes(),
        media_type="application/octet-stream",
        headers={"X-Voice-Loaded": "1" if voice_id in VOICES_VRAM else "0", "X-Clone-Seconds": f"{took:.2f}"},
    )


@app.post("/v1/voices/load")
async def load_voice(voice_id: str = Form(...), profile: UploadFile = File(...)):
    """Restores an enrolled narrator after a restart from its saved .pt (no recording)."""
    data = await profile.read()
    if not data:
        raise HTTPException(400, "Profile file is empty")
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    path = profile_path(voice_id)
    path.write_bytes(data)
    try:
        await asyncio.to_thread(load_profile_file, voice_id, path)
    except Exception as error:
        path.unlink(missing_ok=True)
        traceback.print_exc()
        raise HTTPException(400, f"Could not load voice profile: {error}") from error
    print(f"[voice] loaded profile {voice_id}")
    return {"status": "loaded", "voice_id": voice_id}


@app.post("/v1/story/read")
async def read_story(
    voice_id: str = Form(...),
    text: str = Form(...),
    language: str = Form("English"),
):
    """Whole story in an enrolled voice -> one continuous WAV (cached after the first time)."""
    story = text.strip()
    if not story:
        raise HTTPException(400, "Text is required")
    cid = story_cache_id(voice_id, language, story)
    cached = cached_story(cid)
    if cached is not None:
        path, duration = cached
        return Response(content=path.read_bytes(), media_type="audio/wav",
                        headers={"X-Duration": f"{duration:.3f}", "X-Cached": "1"})
    conds = await asyncio.to_thread(get_profile, voice_id)
    # One language for the whole story: every chunk keeps the same accent.
    language_id = detect_language_id(story, language)
    pieces = plan_pieces(story)
    log_story_start(voice_id, language_id, len(pieces))

    worker = background_worker()

    def run() -> tuple[bytes, float, float] | None:
        sr = getattr(get_model(), "sr", 24000)
        started = time.perf_counter()
        pcm = bytearray()
        gain = None
        for index, piece in enumerate(pieces):
            final = index == len(pieces) - 1
            while True:
                # A stream (someone is waiting to listen) takes the GPU between our pieces.
                wait_for_streams()
                # That stream may have been this same story: it is saved now, don't read it twice.
                if cached_story(cid) is not None:
                    print(f"[story] {cid} finished by a live stream; background read stopped at chunk {index + 1}/{len(pieces)}")
                    return None
                print(f"[story] generating chunk {index + 1}/{len(pieces)} ({len(piece)} chars)")
                try:
                    # A listener arriving mid-chunk stops it at once; the chunk is redone afterwards
                    # (same seed, same audio) instead of making the listener wait for it.
                    wav = generate_piece(
                        piece, conds[worker.index], language_id, final, should_stop=streams_waiting, worker=worker
                    )
                    break
                except Preempted:
                    print(f"[story] {cid} chunk {index + 1}/{len(pieces)} preempted: a listener needs the GPU")
            if index:
                pcm += pause_after(pieces[index - 1], sr)
            polished, gain = polish_chunk(wav, sr, gain)
            pcm += to_pcm16(polished)
        if not pcm:
            return b"", 0.0, time.perf_counter() - started
        return wav_file(bytes(pcm), sr), len(pcm) / 2 / float(sr), time.perf_counter() - started

    try:
        result = await asyncio.to_thread(run)
    except HTTPException:
        raise
    except Exception as error:
        traceback.print_exc()
        raise HTTPException(500, f"Chatterbox failed: {error}") from error
    if result is None:
        path, duration = cached_story(cid)
        return Response(content=path.read_bytes(), media_type="audio/wav",
                        headers={"X-Duration": f"{duration:.3f}", "X-Cached": "1"})
    audio, duration, took = result
    if not audio:
        raise HTTPException(500, "Story produced no audio")
    save_story(cid, voice_id, audio, duration)
    print(f"[story] {voice_id} chars={len(story)} audio={duration:.1f}s took={took:.1f}s rtf={took / max(duration, 0.1):.2f}")
    return Response(content=audio, media_type="audio/wav", headers={"X-Duration": f"{duration:.3f}"})


@app.post("/v1/story/stream")
async def stream_story(
    voice_id: str = Form(...),
    text: str = Form(...),
    language: str = Form("English"),
    trace: str = Form(""),
):
    """Story in an enrolled voice as one uninterrupted stream of raw PCM (mono s16le at the
    X-Sample-Rate header; the PC wraps it in a WAV); sound after the first chunk.
    Chunks are generated on every GPU at once (`live_chunks`) and all go out, in story order, on
    this one response. While generation is slower than speech, the first sound waits until the
    story can play to the end without a gap (`gapless_hold_seconds`).
    `trace`: the PC's story id; this request's stage timings are kept under it (GET .../timing)."""
    story = text.strip()
    if not story:
        raise HTTPException(400, "Text is required")
    cid = story_cache_id(voice_id, language, story)
    key = trace or cid
    started = time.perf_counter()

    def ms() -> int:
        return int((time.perf_counter() - started) * 1000)

    _timings.pop(key, None)
    note_timing(key, "request_received", 0)
    cached = cached_story(cid)
    if cached is not None:
        note_timing(key, "cached", True)
        with wave.open(str(cached[0]), "rb") as src:
            cached_sr = src.getframerate()
        return Response(content=cached_pcm(cached[0]), media_type="application/octet-stream",
                        headers={"X-Sample-Rate": str(cached_sr)})
    # Claimed before the profile lookup: a background chunk stops at its next token right away.
    claim_priority()
    handed_off = False
    # Set when the PC drops this stream (the user picked another story or narrator): the chunk
    # being generated stops at once and the GPU is free for the new one.
    cancelled = threading.Event()
    try:
        conds = await asyncio.to_thread(get_profile, voice_id)
        note_timing(key, "profile_ready", ms())
        # One language for the whole story: every chunk keeps the same accent.
        language_id = detect_language_id(story, language)
        # Chunks are sized while reading, from the story's length and the audio already waiting.
        planner = ChunkPlanner(story, voice_id, language_id)
        log_story_start(voice_id, language_id, "auto")
        print(
            f"[timing] cid={cid} plan total={planner.total} chars rtf={_speed['rtf']} "
            f"cps={planner.cps:.1f} s/char={seconds_per_char(language_id):.4f} "
            f"first={FIRST_MIN_CHARS}-{FIRST_MAX_CHARS} growth={CHUNK_GROWTH} max={LIVE_MAX_CHUNK_CHARS}"
        )
        if effective_rtf() >= 1.0:
            print(
                f"[timing] cid={cid} effective rtf={effective_rtf():.2f} >= 1 (workers={len(_workers)}): "
                f"{'first sound waits a little longer so the story plays without gaps' if GAPLESS else 'gaps are unavoidable'}"
            )

        sr = getattr(get_model(), "sr", 24000)
        # PCM goes out as it is made: one continuous stream with no seams between sentences.
        # None marks the end.
        out: queue.Queue[bytes | None] = queue.Queue()
        state = {"samples": 0, "complete": False}

        def write(data: bytes) -> None:
            out.put(data)
            state["samples"] += len(data) // 2

        def feed() -> None:
            try:
                previous = ""
                # One loudness for the whole story (set by its first chunk).
                gain = None
                # Gap-free start: chunks are kept back until the audio ready covers the next
                # chunk's generation plus PLAYBACK_RESERVE_SECONDS and, with CHATTERBOX_GAPLESS=1
                # (default), the rest of the story on a GPU slower than speech (gapless_hold_seconds).
                held = bytearray()
                holding = True
                written_chars = 0
                for index, (piece, wav, model_s, waited_s, wall_s) in enumerate(
                    live_chunks(planner, conds, language_id, cancelled)
                ):
                    polished, gain = polish_chunk(wav, sr, gain)
                    audio = to_pcm16(polished)
                    chunk = (pause_after(previous, sr) if index else b"") + audio
                    speech_s = len(audio) / 2 / sr
                    written_chars += len(piece)
                    if index == 0:
                        note_timing(key, "lock_wait_ms", int(waited_s * 1000))
                        note_timing(key, "chunk1_model_ms", int(model_s * 1000))
                        note_timing(key, "chunk1_chars", len(piece))
                        note_timing(key, "chunk1_audio_s", round(speech_s, 2))
                    if holding:
                        # Nothing plays yet: the waiting audio only grows.
                        held += chunk
                        gap = planner.done(piece, wall_s, model_s, speech_s, len(chunk) / 2 / sr)
                        ready_s = len(held) / 2 / sr
                        left_chars = max(0, planner.total - written_chars)
                        need_s = max(
                            planner.next_cost() + PLAYBACK_RESERVE_SECONDS,
                            gapless_hold_seconds(
                                left_chars, left_chars / max(planner.cps, MIN_CHARS_PER_SECOND), language_id
                            ),
                        )
                        if ready_s >= need_s or (planner.final and not planner.pending):
                            write(bytes(held))
                            held.clear()
                            holding = False
                            planner.start()
                            note_timing(key, "first_sound_ready", ms())
                            note_timing(key, "hold_s", round(ready_s, 1))
                            print(f"[timing] cid={cid} gap-free start after chunk {index + 1}: held {ready_s:.1f}s of audio (needed {need_s:.1f}s)")
                    else:
                        write(chunk)
                        gap = planner.done(piece, wall_s, model_s, speech_s, len(chunk) / 2 / sr)
                    print(
                        f"[timing] cid={cid} chunk {index + 1} chars={len(piece)} audio={speech_s:.1f}s "
                        f"gen={model_s * 1000:.0f}ms wall={wall_s * 1000:.0f}ms lock_wait={waited_s * 1000:.0f}ms "
                        f"waiting={planner.waiting:.1f}s next_cost={planner.next_cost():.1f}s "
                        f"s/char={seconds_per_char(language_id):.4f} rtf={_speed['rtf']}{' HOLD' if holding else ''}"
                        f"{f' GAP={gap:.1f}s' if gap > 0 else ''} t=+{ms()}ms"
                    )
                    previous = piece
                state["complete"] = True
                print(
                    f"[timing] cid={cid} done chunks={planner.count} stalls={planner.stalls} "
                    f"gap_total={planner.gap_seconds:.1f}s"
                )
            except Preempted:
                print(f"[stream] cid={cid} stopped mid-chunk: the listener left (GPU freed at once)")
            except Exception as error:
                print(f"[stream] cid={cid} stopped: {error}")
            finally:
                release_priority()
                out.put(None)

        threading.Thread(target=feed, daemon=True).start()
        handed_off = True
    finally:
        if not handed_off:
            release_priority()

    async def body():
        pcm = bytearray()
        try:
            while True:
                data = await asyncio.to_thread(out.get)
                if data is None:
                    break
                if not pcm:
                    note_timing(key, "first_audio_bytes", ms())
                    print(f"[timing] cid={cid} first_audio t=+{ms()}ms bytes={len(data)}")
                pcm += data
                yield data
            if state["complete"] and pcm:
                save_story(cid, voice_id, wav_file(bytes(pcm), sr), state["samples"] / float(sr))
        finally:
            cancelled.set()
            took = time.perf_counter() - started
            audio = state["samples"] / float(sr)
            print(f"[stream] {voice_id} chars={len(story)} audio={audio:.1f}s took={took:.1f}s rtf={took / max(audio, 0.1):.2f}")

    return StreamingResponse(body(), media_type="application/octet-stream", headers={"X-Sample-Rate": str(sr)})


@app.get("/v1/story/{key}/timing")
def story_timing(key: str):
    """Stage timings (ms since the request arrived) of one live stream, for the PC's summary."""
    timings = _timings.get(key)
    if timings is None:
        raise HTTPException(404, "No timing for this story")
    return timings
'''

with open("/kaggle/working/gpu_app.py", "w") as f:
    f.write(gpu_app_code)

print("Saved gpu_app.py: voice profiles cloned once, live chunks sized from story length and GPU speed (no gaps).")

import uvicorn

PORT = 8000


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def local_health() -> dict:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as resp:
            data = json.loads(resp.read().decode())
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def is_gpu_app(payload: dict) -> bool:
    return "device" in payload and payload.get("role") != "proxy"


def run_api():
    uvicorn.run("gpu_app:app", host="0.0.0.0", port=PORT, log_level="info")


health = local_health()
if not port_in_use(PORT):
    threading.Thread(target=run_api, daemon=True).start()
    # Model download, warm-up and saved profiles all finish before /health answers.
    for _ in range(600):
        time.sleep(1)
        health = local_health()
        if is_gpu_app(health):
            print("Local health check passed:", health)
            break
    else:
        raise SystemExit("gpu_app did not report device on /health.")
else:
    print(f"Already serving gpu_app on port {PORT}:", health)

# Launch Cloudflare Tunnel
print("Starting Cloudflare Tunnel...")
proc = subprocess.Popen(
    ["cloudflared", "tunnel", "--url", f"http://127.0.0.1:{PORT}"],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
)

public_url = None
assert proc.stdout is not None
for _ in range(100):
    line = proc.stdout.readline()
    if not line:
        break
    if "trycloudflare.com" in line:
        match = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
        if match:
            public_url = match.group(0)
            break

if not public_url:
    raise RuntimeError("Cloudflare tunnel failed to start or retrieve public URL.")

print("\n==========================================")
print("GPU_URL=", public_url)
print("Health Check:", public_url + "/health")
print("==========================================\n")
