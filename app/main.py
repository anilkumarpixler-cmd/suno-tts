import asyncio

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.story import router as story_router
from app.api.tts import router as tts_router
from app.api.voices import router as voices_router
from app.services.chatterbox_client import colab_configured
from app.services.gpu_status import gpu_status, watch_gpu
from app.services.voice_prep import resume_pending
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


@app.on_event("startup")
async def resume_voice_prep():
    # Voices still "Preparing" were interrupted by a restart; finish them in the background.
    asyncio.create_task(resume_pending())
    # Keeps the GPU state fresh in the background, so /health never waits for Kaggle.
    if colab_configured():
        _background_tasks.append(asyncio.create_task(watch_gpu()))


# Strong references, so background loops are not garbage-collected.
_background_tasks: list[asyncio.Task[None]] = []


@app.get("/ping")
def ping():
    # Backend check only: answers at once and never touches Kaggle.
    return {"ok": True}


@app.get("/health")
def health():
    configured = colab_configured()
    gpu = gpu_status() if configured else {"reachable": False, "cuda": False, "loaded": False}
    return {
        "ok": True,
        "role": "proxy",
        "gpu_url": gpu,
        "colab": configured,
        "colabConfigured": configured,
        "colabReachable": bool(gpu.get("reachable")),
        "colabCuda": bool(gpu.get("cuda")),
        "colabLoaded": bool(gpu.get("loaded")),
    }
