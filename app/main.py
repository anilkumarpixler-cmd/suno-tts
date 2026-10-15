import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.story import router as story_router
from app.api.tts import router as tts_router
from app.api.voices import router as voices_router
from app.services.chatterbox_client import colab_configured, ping_colab
from app.services.profiles import gpu_monitor
from app.services.story_cache import purge_mp3_stories
from app.store import ensure_dirs

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
ensure_dirs()
purge_mp3_stories()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # In the background: startup never waits on (or fails because of) the GPU. The monitor keeps
    # the GPU state and its loaded narrators current, so a story tap never health-checks.
    monitor = asyncio.create_task(gpu_monitor())
    yield
    monitor.cancel()


app = FastAPI(title="Suno TTS", version="1.0.0", redirect_slashes=False, lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(voices_router, prefix="/v1")
app.include_router(story_router, prefix="/v1")
app.include_router(tts_router, prefix="/v1")


@app.exception_handler(RequestValidationError)
async def request_validation_exception_handler(request: Request, exc: RequestValidationError):
    errors = []
    for item in exc.errors():
        entry = {key: value for key, value in item.items() if key != "input"}
        raw = item.get("input")
        if isinstance(raw, (bytes, bytearray)):
            entry["input"] = f"<{len(raw)} bytes>"
        elif isinstance(raw, str) and len(raw) > 240:
            entry["input"] = raw[:240] + "..."
        else:
            entry["input"] = raw
        errors.append(entry)
    return JSONResponse(status_code=422, content={"detail": errors})


@app.get("/health")
async def health():
    configured = colab_configured()
    if configured:
        ping = await ping_colab()
    else:
        ping = {"reachable": False, "cuda": False, "loaded": False}

    gpu = os.getenv("GPU_URL", "").strip() or os.getenv("COLAB_TTS_URL", "").strip() or None
    return {
        "ok": True,
        "role": "proxy",
        "gpu_url": gpu,
        "colab": configured,
        "colabConfigured": configured,
        "colabReachable": bool(ping.get("reachable")),
        "colabCuda": bool(ping.get("cuda")),
        "colabLoaded": bool(ping.get("loaded")),
    }
