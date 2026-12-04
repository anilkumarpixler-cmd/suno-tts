import os
import time
import uuid

from fastapi import Request
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded

from app.core.redis import REDIS_URL, get_redis

# Only these addresses (the tunnel on this machine) may say who the real caller is. A header from
# anyone else is ignored, so a caller can't send a fresh fake IP with every attempt.
TRUSTED_PROXIES = {
    ip.strip() for ip in os.getenv("TRUSTED_PROXIES", "127.0.0.1,::1").split(",") if ip.strip()
}


def client_ip(request: Request) -> str:
    """The caller's IP. Behind the tunnel every request comes from 127.0.0.1, so there the address
    the tunnel forwards counts; a direct caller is counted by its real connection address."""
    peer = request.client.host if request.client else "unknown"
    if peer in TRUSTED_PROXIES:
        forwarded = request.headers.get("cf-connecting-ip") or request.headers.get("x-forwarded-for")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return peer


# Counts are in Redis: they survive a restart and every API server shares them. Without
# REDIS_URL, or while Redis is down, they are kept in this process's memory instead.
limiter = Limiter(
    key_func=client_ip,
    storage_uri=REDIS_URL or "memory://",
    in_memory_fallback_enabled=bool(REDIS_URL),
)


def rate_limit_exceeded(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    # `detail`, like every other error, so the app shows this line to the user.
    return JSONResponse(
        status_code=429, content={"detail": "Too many attempts. Please wait a minute and try again."}
    )


# Failed logins, counted two ways:
# - per email + IP: 5 within 15 minutes blocks that IP for that email only. Someone guessing a
#   password blocks themselves, and the owner on another network can still log in.
# - per email, from any IP: 20 within an hour blocks the email for everyone. Catches a guesser
#   using many IPs; a real person never gets this far.
# A block ends when the oldest failure in it is older than its window.
LOGIN_MAX_FAILS = 5
LOGIN_LOCK_SECONDS = 15 * 60
LOGIN_MAX_FAILS_PER_EMAIL = 20
LOGIN_EMAIL_LOCK_SECONDS = 60 * 60

# In Redis: one sorted set per key, each failure a member scored by its time.
KEY_PREFIX = "login:fail"

# Fallback without Redis.
_pair_fails: dict[tuple[str, str], list[float]] = {}
_email_fails: dict[str, list[float]] = {}
# So a Redis outage is reported once, not on every login.
_redis_down_logged = False


def _pair_key(email: str, ip: str) -> str:
    return f"{KEY_PREFIX}:pair:{email}:{ip}"


def _email_key(email: str) -> str:
    return f"{KEY_PREFIX}:email:{email}"


def _redis_failed(error: Exception) -> None:
    global _redis_down_logged
    if not _redis_down_logged:
        _redis_down_logged = True
        print(f"[login] Redis unreachable, counting failed logins in memory: {error}", flush=True)


def _redis_back() -> None:
    global _redis_down_logged
    if _redis_down_logged:
        _redis_down_logged = False
        print("[login] Redis back, counting failed logins in Redis", flush=True)


def _recent(fails: dict, key, window: float) -> int:
    now = time.time()
    recent = [t for t in fails.get(key, []) if now - t < window]
    if recent:
        fails[key] = recent
    else:
        # Nothing recent: drop the entry so the dict doesn't grow with every email ever tried.
        fails.pop(key, None)
    return len(recent)


def _locked_message(pair_count: int, email_count: int) -> str | None:
    if pair_count >= LOGIN_MAX_FAILS:
        return "Too many failed attempts. Try again in 15 minutes."
    if email_count >= LOGIN_MAX_FAILS_PER_EMAIL:
        return "Too many failed attempts on this account. Try again in an hour."
    return None


async def login_locked(email: str, ip: str) -> str | None:
    """Why this login is blocked (the message for the user), or None if it may go ahead."""
    client = get_redis()
    if client is not None:
        now = time.time()
        try:
            async with client.pipeline(transaction=False) as pipe:
                pipe.zremrangebyscore(_pair_key(email, ip), 0, now - LOGIN_LOCK_SECONDS)
                pipe.zcard(_pair_key(email, ip))
                pipe.zremrangebyscore(_email_key(email), 0, now - LOGIN_EMAIL_LOCK_SECONDS)
                pipe.zcard(_email_key(email))
                _, pair_count, _, email_count = await pipe.execute()
            _redis_back()
            return _locked_message(pair_count, email_count)
        except Exception as error:  # noqa: BLE001 — a Redis outage must not stop logins
            _redis_failed(error)
    return _locked_message(
        _recent(_pair_fails, (email, ip), LOGIN_LOCK_SECONDS),
        _recent(_email_fails, email, LOGIN_EMAIL_LOCK_SECONDS),
    )


async def login_failed(email: str, ip: str) -> None:
    now = time.time()
    client = get_redis()
    if client is not None:
        # Unique member: two failures in the same instant both count.
        member = f"{now}:{uuid.uuid4().hex[:8]}"
        try:
            async with client.pipeline(transaction=False) as pipe:
                pipe.zadd(_pair_key(email, ip), {member: now})
                pipe.expire(_pair_key(email, ip), LOGIN_LOCK_SECONDS)
                pipe.zadd(_email_key(email), {member: now})
                pipe.expire(_email_key(email), LOGIN_EMAIL_LOCK_SECONDS)
                await pipe.execute()
            _redis_back()
            return
        except Exception as error:  # noqa: BLE001
            _redis_failed(error)
    _pair_fails.setdefault((email, ip), []).append(now)
    _email_fails.setdefault(email, []).append(now)


async def login_ok(email: str, ip: str) -> None:
    # The right password proves it's the owner: their counts start again.
    _pair_fails.pop((email, ip), None)
    _email_fails.pop(email, None)
    client = get_redis()
    if client is not None:
        try:
            await client.delete(_pair_key(email, ip), _email_key(email))
            _redis_back()
        except Exception as error:  # noqa: BLE001
            _redis_failed(error)
