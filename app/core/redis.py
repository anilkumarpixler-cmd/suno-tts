"""One shared Redis connection (REDIS_URL in .env).

Redis holds what every API server must see the same way (login limits now; plays and the GPU
queue later). Without REDIS_URL, or while Redis is down, callers fall back to memory, so the
backend keeps working on one server.
"""

import os

import redis.asyncio as aioredis

from app import config  # noqa: F401 — loads .env before REDIS_URL is read

REDIS_URL = os.environ.get("REDIS_URL", "").strip()
# Redis runs next to the backend: an answer takes a millisecond. Past this it is down, and a
# login must not hang on it.
REDIS_TIMEOUT_S = 2.0

_client: aioredis.Redis | None = None
# Result of the startup ping, shown by /health (which must answer without a network call).
redis_ok = False


def get_redis() -> aioredis.Redis | None:
    """The shared client, or None when REDIS_URL is not set."""
    global _client
    if not REDIS_URL:
        return None
    if _client is None:
        _client = aioredis.from_url(
            REDIS_URL,
            decode_responses=True,
            socket_connect_timeout=REDIS_TIMEOUT_S,
            socket_timeout=REDIS_TIMEOUT_S,
        )
    return _client


async def check_redis() -> bool:
    """Pings Redis once at startup and prints the result. Never raises."""
    global redis_ok
    client = get_redis()
    if client is None:
        print("🟡 REDIS_URL not set: login limits are kept in memory", flush=True)
        redis_ok = False
        return False
    try:
        await client.ping()
        redis_ok = True
        print("🟢 Redis connected", flush=True)
    except Exception as error:  # noqa: BLE001 — a missing Redis must not stop the server
        redis_ok = False
        print(f"🔴 Redis not reachable ({error}): login limits are kept in memory until it is", flush=True)
    return redis_ok


async def close_redis() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None
