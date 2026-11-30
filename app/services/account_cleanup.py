"""My account → Deactivate / Delete account on the server.

- Deactivate pauses the account: every login ends and requests with it are refused until the user
  logs in again (that reactivates it). After DEACTIVATE_DAYS the pause simply ends by itself.
- Delete permanently sets `delete_after` 7 days ahead (there is no delete at once); logging in
  before then cancels it. Once it passes, the hourly sweep deletes the account.
- Deleting removes the user row; the database removes its voices, refresh tokens and the voices'
  story audio with it (ON DELETE CASCADE). The voices' files (recordings, prompts, bucket copies)
  go after the rows, as a single voice delete does (app/api/voices.py).
"""

import asyncio
from datetime import datetime, timedelta, timezone

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.db import sessionLocal
from app.models.refresh_token import RefreshToken
from app.models.user import User
from app.models.voice import Voice
from app.services import voice_files

DEACTIVATE_DAYS = 7
DELETE_GRACE_DAYS = 7
SWEEP_EVERY_S = 3600


def is_paused(user: User, now: datetime | None = None) -> bool:
    """Deactivated or waiting to be deleted: its tokens are refused until it logs in again."""
    now = now or datetime.now(timezone.utc)
    if user.delete_after is not None:
        return True
    if user.deactivated_at is not None:
        return user.deactivated_at > now - timedelta(days=DEACTIVATE_DAYS)
    return False


async def end_all_logins(db: AsyncSession, user_id: int) -> None:
    """Every refresh token of the user goes. Deleted, not revoked: another phone refreshing a
    revoked token later would look like a stolen token being reused (app/api/auth.py refresh)."""
    await db.execute(delete(RefreshToken).where(RefreshToken.user_id == user_id))


async def delete_account(db: AsyncSession, user: User) -> None:
    """Deletes the user and everything that belongs to it. Commits."""
    voice_ids = list(await db.scalars(select(Voice.id).where(Voice.user_id == user.id)))
    await db.delete(user)
    await db.commit()
    # Files only after the rows are gone: a failed delete keeps a working account.
    for voice_id in voice_ids:
        try:
            await asyncio.to_thread(voice_files.remove, voice_id)
        except Exception as error:
            print(f"[account] voice {voice_id}: file cleanup failed: {error}", flush=True)
    print(f"[account] user {user.id} deleted ({len(voice_ids)} voices)", flush=True)


async def sweep_accounts() -> int:
    """One sweep: deletes accounts whose 7 days are over and ends old pauses. Returns how many
    accounts were deleted."""
    now = datetime.now(timezone.utc)
    deleted = 0
    async with sessionLocal() as session:
        due = list(
            await session.scalars(
                select(User).where(User.delete_after.is_not(None), User.delete_after <= now)
            )
        )
        for user in due:
            await delete_account(session, user)
            deleted += 1
        await session.execute(
            update(User)
            .where(
                User.deactivated_at.is_not(None),
                User.deactivated_at <= now - timedelta(days=DEACTIVATE_DAYS),
            )
            .values(deactivated_at=None)
        )
        await session.commit()
    return deleted


async def watch_accounts() -> None:
    while True:
        try:
            removed = await sweep_accounts()
            if removed:
                print(f"[account] deleted {removed} accounts after their 7 days", flush=True)
        except Exception as error:
            # A database problem only skips this sweep.
            print(f"[account] sweep failed: {error}", flush=True)
        await asyncio.sleep(SWEEP_EVERY_S)
