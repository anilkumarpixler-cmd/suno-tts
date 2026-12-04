import asyncio

import pytest
import redis.asyncio as aioredis

from app.core import rate_limit as rl
from app.core.redis import REDIS_URL

TEST_PREFIX = "test:login:fail"


def _redis_reachable() -> bool:
    if not REDIS_URL:
        return False

    async def ping() -> bool:
        client = aioredis.from_url(REDIS_URL, socket_connect_timeout=1)
        try:
            return bool(await client.ping())
        except Exception:
            return False
        finally:
            await client.aclose()

    return asyncio.run(ping())


@pytest.fixture(
    params=[
        "memory",
        pytest.param("redis", marks=pytest.mark.skipif(not _redis_reachable(), reason="Redis not reachable")),
    ]
)
def run(request, monkeypatch):
    """Runs a test's steps in memory, then again on the real Redis (own keys, removed after)."""
    rl._pair_fails.clear()
    rl._email_fails.clear()
    monkeypatch.setattr(rl, "KEY_PREFIX", TEST_PREFIX)

    def runner(steps):
        async def scenario():
            client = aioredis.from_url(REDIS_URL, decode_responses=True) if request.param == "redis" else None
            # A client per event loop: each asyncio.run has its own.
            monkeypatch.setattr(rl, "get_redis", lambda: client)
            try:
                await steps()
            finally:
                if client is not None:
                    keys = [key async for key in client.scan_iter(f"{TEST_PREFIX}:*")]
                    if keys:
                        await client.delete(*keys)
                    await client.aclose()

        asyncio.run(scenario())

    yield runner
    rl._pair_fails.clear()
    rl._email_fails.clear()


def test_guesser_blocks_only_their_own_ip(run) -> None:
    async def steps():
        for _ in range(rl.LOGIN_MAX_FAILS):
            await rl.login_failed("a@x.com", "6.6.6.6")
        assert await rl.login_locked("a@x.com", "6.6.6.6")
        # The owner on their own network can still log in.
        assert await rl.login_locked("a@x.com", "1.2.3.4") is None

    run(steps)


def test_many_ips_block_the_email(run) -> None:
    async def steps():
        for n in range(rl.LOGIN_MAX_FAILS_PER_EMAIL):
            await rl.login_failed("a@x.com", f"10.0.0.{n}")
        assert await rl.login_locked("a@x.com", "1.2.3.4")

    run(steps)


def test_right_password_resets_the_counts(run) -> None:
    async def steps():
        for _ in range(rl.LOGIN_MAX_FAILS - 1):
            await rl.login_failed("a@x.com", "1.2.3.4")
        await rl.login_ok("a@x.com", "1.2.3.4")
        await rl.login_failed("a@x.com", "1.2.3.4")
        assert await rl.login_locked("a@x.com", "1.2.3.4") is None

    run(steps)


def test_redis_down_falls_back_to_memory(monkeypatch) -> None:
    rl._pair_fails.clear()
    rl._email_fails.clear()

    async def steps():
        # Nothing listens on port 1: every Redis call fails at once.
        down = aioredis.from_url("redis://localhost:1/0", socket_connect_timeout=0.5)
        monkeypatch.setattr(rl, "get_redis", lambda: down)
        try:
            for _ in range(rl.LOGIN_MAX_FAILS):
                await rl.login_failed("a@x.com", "6.6.6.6")
            assert await rl.login_locked("a@x.com", "6.6.6.6")
        finally:
            await down.aclose()

    asyncio.run(steps())
    rl._pair_fails.clear()
    rl._email_fails.clear()
