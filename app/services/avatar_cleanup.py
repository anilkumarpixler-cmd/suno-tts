"""Deletes profile pictures nobody uses any more, once a day. A picture is left behind when its
delete was lost (a restart before the background delete ran), every retry failed, two uploads ran at
once, or an upload's database save failed. The sweep doesn't need to know why: every file under
avatars/ that is not some user's current avatar_key is deleted, unless it is younger than
GRACE_PERIOD (it may be an upload whose database save hasn't happened yet)."""

import asyncio
from datetime import datetime, timedelta, timezone

from sqlalchemy import select

from app.database.db import sessionLocal
from app.models.user import User
from app.services import storage

CLEANUP_EVERY_S = 24 * 3600
GRACE_PERIOD = timedelta(hours=1)


async def clean_orphan_avatars() -> int:
    """One sweep. Returns how many files were deleted."""
    if not storage.storage_configured():
        return 0
    # The bucket first, then the database: a file uploaded in between is younger than the grace
    # period, so it is never mistaken for an orphan.
    files = await asyncio.to_thread(storage.list_files, storage.AVATAR_PREFIX)
    if not files:
        return 0
    # A database error raises here, before anything is deleted: never judge files without it.
    async with sessionLocal() as db:
        in_use = set((await db.scalars(select(User.avatar_key).where(User.avatar_key.is_not(None)))).all())

    cutoff = datetime.now(timezone.utc) - GRACE_PERIOD
    deleted = 0
    for key, modified in files:
        if key in in_use or modified > cutoff:
            continue
        try:
            await asyncio.to_thread(storage.delete_file, key)
            deleted += 1
        except Exception as error:
            # Left for tomorrow's sweep.
            print(f"[avatars] could not delete orphan {key}: {error}", flush=True)
    return deleted


async def watch_orphan_avatars() -> None:
    while True:
        try:
            removed = await clean_orphan_avatars()
            print(f"[avatars] removed {removed} unused profile pictures", flush=True)
        except Exception as error:
            # A bucket or database problem only skips this sweep.
            print(f"[avatars] cleanup failed: {error}", flush=True)
        await asyncio.sleep(CLEANUP_EVERY_S)
