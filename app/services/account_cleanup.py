"""Deletes accounts for good once their Delete account wait (DELETE_AFTER_DAYS) is over, once an
hour. Files go first: the user's voice recordings (disk + bucket), the story audio made with their
voices (disk + bucket) and their profile pictures. Only then is the user row deleted; the database
cascades remove their voices, story_audio rows, refresh tokens and reset codes, and the
account_deletion_feedback row keeps the reason without a user. If a file can't be deleted, the user
is left for the next sweep, so nothing is half deleted."""

import asyncio
import shutil
from datetime import datetime, timezone

from sqlalchemy import delete, select

from app.database.db import sessionLocal
from app.models.story_audio import StoryAudio
from app.models.user import USER_PENDING_DELETION, User
from app.models.voice import Voice
from app.services import storage, voice_files
from app.services.story_stream import forget_saved_story, story_stream_dir

DELETE_AFTER_DAYS = 7
CLEANUP_EVERY_S = 3600


def _remove_story_files(story_key: str, final_key: str | None, partial_key: str | None) -> None:
    # Blocks: run in a thread.
    shutil.rmtree(story_stream_dir(story_key), ignore_errors=True)
    if storage.storage_configured():
        if storage.is_stored(final_key):
            storage.delete_file(final_key)
        if partial_key:
            storage.delete_file(partial_key)


def _remove_avatars(user_id: int) -> None:
    if storage.storage_configured():
        storage.delete_prefix(f"{storage.AVATAR_PREFIX}{user_id}/")


async def delete_user_for_good(user_id: int) -> None:
    """All files of the user, then the user row. Raises when something could not be deleted."""
    async with sessionLocal() as db:
        voice_ids = list((await db.scalars(select(Voice.id).where(Voice.user_id == user_id))).all())
        stories = (
            await db.execute(
                select(StoryAudio.story_key, StoryAudio.final_key, StoryAudio.partial_key).where(
                    StoryAudio.voice_id.in_(voice_ids)
                )
            )
        ).all() if voice_ids else []

    for story_key, final_key, partial_key in stories:
        await asyncio.to_thread(_remove_story_files, story_key, final_key, partial_key)
        forget_saved_story(story_key)
    for voice_id in voice_ids:
        await asyncio.to_thread(voice_files.remove, voice_id)
    await asyncio.to_thread(_remove_avatars, user_id)

    async with sessionLocal() as db:
        # Only if still waiting: a login that cancelled the delete meanwhile keeps the account.
        await db.execute(
            delete(User).where(User.id == user_id, User.status == USER_PENDING_DELETION)
        )
        await db.commit()
    print(
        f"[accounts] user {user_id} deleted for good ({len(voice_ids)} voices, {len(stories)} stories)",
        flush=True,
    )


async def clean_deleted_accounts() -> int:
    """One sweep. Returns how many accounts were deleted."""
    now = datetime.now(timezone.utc)
    async with sessionLocal() as db:
        user_ids = list(
            (
                await db.scalars(
                    select(User.id).where(
                        User.status == USER_PENDING_DELETION, User.delete_after <= now
                    )
                )
            ).all()
        )
    deleted = 0
    for user_id in user_ids:
        try:
            await delete_user_for_good(user_id)
            deleted += 1
        except Exception as error:
            # Kept for the next sweep.
            print(f"[accounts] user {user_id}: delete failed, retried next hour: {error}", flush=True)
    return deleted


async def watch_deleted_accounts() -> None:
    while True:
        try:
            await clean_deleted_accounts()
        except Exception as error:
            # A database problem only skips this sweep.
            print(f"[accounts] sweep failed: {error}", flush=True)
        await asyncio.sleep(CLEANUP_EVERY_S)
