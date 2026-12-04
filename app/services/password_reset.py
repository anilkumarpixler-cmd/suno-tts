"""Forgot / reset / change password.

Forgot: an emailed 6-digit code (only its hash is saved). Reset: email + code + new password.
Change: old password + new password (logged in). A reset or change logs the user out on every
other phone by revoking their refresh tokens."""

import asyncio
import secrets
from datetime import datetime, timedelta, timezone

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import hash_password, verify_password
from app.models.password_reset import PasswordReset
from app.models.refresh_token import RefreshToken
from app.models.user import User

CODE_DIGITS = 6
CODE_TTL = timedelta(minutes=10)
# Wrong guesses allowed per code; then it stops working and a new one must be asked for.
MAX_ATTEMPTS = 5
# A new code is not emailed again within this time (stops email flooding).
RESEND_COOLDOWN = timedelta(seconds=60)


class ResetError(Exception):
    """A reset that can't go ahead; the message is shown to the user."""


def new_code() -> str:
    return f"{secrets.randbelow(10 ** CODE_DIGITS):0{CODE_DIGITS}d}"


def reset_email_body(name: str, code: str) -> str:
    minutes = int(CODE_TTL.total_seconds() // 60)
    return (
        f"Hi {name},\n\n"
        f"Your Suno Stories password reset code is: {code}\n\n"
        f"It works for {minutes} minutes. If you did not ask for it, ignore this email: "
        f"your password stays the same.\n"
    )


async def _latest_open_code(db: AsyncSession, user_id: int, now: datetime) -> PasswordReset | None:
    return await db.scalar(
        select(PasswordReset)
        .where(
            PasswordReset.user_id == user_id,
            PasswordReset.used.is_(False),
            PasswordReset.expires_at > now,
        )
        .order_by(PasswordReset.created_at.desc(), PasswordReset.id.desc())
        .limit(1)
        .with_for_update()
    )


async def create_reset_code(db: AsyncSession, user: User) -> str | None:
    """A new code for `user`, saved hashed (older open codes stop working).
    None if one was just sent (cooldown): nothing new is emailed."""
    now = datetime.now(timezone.utc)
    latest = await _latest_open_code(db, user.id, now)
    if latest is not None and latest.created_at and latest.created_at > now - RESEND_COOLDOWN:
        return None

    await db.execute(
        update(PasswordReset)
        .where(PasswordReset.user_id == user.id, PasswordReset.used.is_(False))
        .values(used=True)
    )
    code = new_code()
    # Hashing is slow on purpose: in a thread, so streaming never waits on it.
    code_hash = await asyncio.to_thread(hash_password, code)
    db.add(PasswordReset(user_id=user.id, code_hash=code_hash, expires_at=now + CODE_TTL, created_at=now))
    await db.flush()
    return code


async def revoke_all_sessions(db: AsyncSession, user_id: int) -> None:
    now = datetime.now(timezone.utc)
    await db.execute(
        update(RefreshToken)
        .where(RefreshToken.user_id == user_id, RefreshToken.revoked.is_(False))
        .values(revoked=True, revoked_at=now)
    )


async def _set_password(db: AsyncSession, user: User, new_password: str) -> None:
    user.password_hash = await asyncio.to_thread(hash_password, new_password)
    await revoke_all_sessions(db, user.id)


async def reset_password(db: AsyncSession, email: str, code: str, new_password: str) -> User:
    """Checks the code and sets the new password. Raises ResetError (one message for an unknown
    email, a wrong code or an old code, so the reply never tells whether the email exists)."""
    invalid = "Invalid or expired code"
    user = await db.scalar(select(User).where(User.email == email))
    if user is None:
        raise ResetError(invalid)

    now = datetime.now(timezone.utc)
    reset = await _latest_open_code(db, user.id, now)
    if reset is None:
        raise ResetError(invalid)
    if reset.attempts >= MAX_ATTEMPTS:
        reset.used = True
        raise ResetError("Too many wrong codes. Please ask for a new code.")

    code_ok = await asyncio.to_thread(verify_password, code, reset.code_hash)
    if not code_ok:
        reset.attempts += 1
        if reset.attempts >= MAX_ATTEMPTS:
            reset.used = True
            raise ResetError("Too many wrong codes. Please ask for a new code.")
        raise ResetError(invalid)

    reset.used = True
    await _set_password(db, user, new_password)
    return user


async def change_password(db: AsyncSession, user_id: int, current_password: str, new_password: str) -> User:
    """Logged-in change: the current password must be right. Raises ResetError otherwise. The
    messages say "current password": the app shows those under the Current password field."""
    user = await db.get(User, user_id)
    if user is None:
        raise ResetError("User not found")
    current_ok = await asyncio.to_thread(verify_password, current_password, user.password_hash)
    if not current_ok:
        raise ResetError("Current password is wrong")
    if current_password == new_password:
        raise ResetError("New password must be different from the current one")
    await _set_password(db, user, new_password)
    return user
