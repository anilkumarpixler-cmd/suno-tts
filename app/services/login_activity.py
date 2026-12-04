"""Login activity: one row per login (device, IP, location, in / out times), and the push tokens
of the devices still logged in. Used by app/api/auth.py for the new-login alert."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from fastapi import Request
from sqlalchemy import delete, exists, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.rate_limit import client_ip
from app.core.security import REFRESH_TOKEN_EXPIRE_DAYS
from app.models.login_activity import LoginActivity, PushToken
from app.services.geo import ip_to_location

UNKNOWN_DEVICE = "Unknown device"
# Rows of logins that ended (or ran out) this long ago are deleted by the daily cleanup.
KEEP_DAYS = 30


@dataclass
class DeviceInfo:
    device_id: str | None
    device_name: str
    platform: str | None
    ip: str | None
    location: str | None


def _tidy(value: str | None, limit: int) -> str | None:
    value = " ".join(value.split()) if value else ""
    return value[:limit] or None


def _name_from_user_agent(user_agent: str) -> str:
    # Only when the app sent no name (an old app, or another client).
    ua = user_agent.lower()
    browser = next(
        (name for key, name in (("edg/", "Edge"), ("opr/", "Opera"), ("chrome/", "Chrome"),
                                ("firefox/", "Firefox"), ("safari/", "Safari")) if key in ua),
        None,
    )
    system = next(
        (name for key, name in (("android", "Android"), ("iphone", "iPhone"), ("ipad", "iPad"),
                                ("windows", "Windows"), ("mac os", "Mac"), ("linux", "Linux")) if key in ua),
        None,
    )
    if browser and system:
        return f"{browser} on {system}"
    return system or browser or UNKNOWN_DEVICE


def device_info(request: Request, body) -> DeviceInfo:
    """The device a login comes from: what the app sent, plus the IP. The location is the phone's
    GPS city when the app sent one, else the location of the IP."""
    ip = client_ip(request)
    name = _tidy(getattr(body, "device_name", None), 100) or _name_from_user_agent(
        request.headers.get("user-agent", "")
    )
    return DeviceInfo(
        device_id=_tidy(getattr(body, "device_id", None), 64),
        device_name=name,
        platform=_tidy(getattr(body, "platform", None), 20),
        ip=ip if ip and ip != "unknown" else None,
        location=_tidy(getattr(body, "location", None), 120) or ip_to_location(ip),
    )


async def start(db: AsyncSession, user_id: int, info: DeviceInfo) -> LoginActivity:
    """A new login: its id becomes the `sid` in the tokens."""
    now = datetime.now(timezone.utc)
    if info.device_id:
        # Logged in again on the same device: that device's earlier login of this account is over.
        await db.execute(
            update(LoginActivity)
            .where(
                LoginActivity.user_id == user_id,
                LoginActivity.device_id == info.device_id,
                LoginActivity.logged_out_at.is_(None),
            )
            .values(logged_out_at=now)
        )
    activity = LoginActivity(
        user_id=user_id,
        device_id=info.device_id,
        device_name=info.device_name,
        platform=info.platform,
        ip=info.ip,
        location=info.location,
        logged_in_at=now,
        last_seen_at=now,
    )
    db.add(activity)
    await db.flush()
    return activity


async def is_new_device(db: AsyncSession, user_id: int, device_id: str | None) -> bool:
    """This account never logged in on this device before. No device id: counted as new."""
    if not device_id:
        return True
    seen = await db.scalar(
        select(
            exists().where(LoginActivity.user_id == user_id, LoginActivity.device_id == device_id)
        )
    )
    return not seen


async def other_device_logged_in(db: AsyncSession, user_id: int, device_id: str | None) -> bool:
    """Another device of this account is still logged in (someone who can be warned)."""
    since = datetime.now(timezone.utc) - timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS)
    query = exists().where(
        LoginActivity.user_id == user_id,
        LoginActivity.logged_out_at.is_(None),
        LoginActivity.last_seen_at > since,
    )
    if device_id:
        query = query.where(LoginActivity.device_id.is_distinct_from(device_id))
    return bool(await db.scalar(select(query)))


async def alert_push_tokens(db: AsyncSession, user_id: int, device_id: str | None) -> list[str]:
    """Push tokens of the account's other devices: the new device itself is not warned."""
    query = select(PushToken.token).where(PushToken.user_id == user_id)
    if device_id:
        query = query.where(PushToken.device_id != device_id)
    return list((await db.scalars(query)).all())


async def touch(db: AsyncSession, sid: int, user_id: int, info: DeviceInfo) -> LoginActivity | None:
    """A refresh of login `sid`: still in use. None: no such open login of this user."""
    activity = await db.get(LoginActivity, sid)
    if activity is None or activity.user_id != user_id or activity.logged_out_at is not None:
        return None
    activity.last_seen_at = datetime.now(timezone.utc)
    if info.ip and info.ip != activity.ip:
        # Moved to another network (e.g. Wi-Fi to mobile data): the newest place is shown.
        activity.ip = info.ip
        activity.location = info.location or activity.location
    return activity


async def end(db: AsyncSession, sid: int, user_id: int) -> None:
    """Log out of one login: its device gets no more alerts for this account."""
    activity = await db.get(LoginActivity, sid)
    if activity is None or activity.user_id != user_id:
        return
    if activity.logged_out_at is None:
        activity.logged_out_at = datetime.now(timezone.utc)
    if activity.device_id:
        await db.execute(
            delete(PushToken).where(PushToken.user_id == user_id, PushToken.device_id == activity.device_id)
        )


async def end_all(db: AsyncSession, user_id: int, keep_sid: int | None = None) -> None:
    """The server ended every login of the account (but `keep_sid`, the device asking)."""
    now = datetime.now(timezone.utc)
    query = update(LoginActivity).where(
        LoginActivity.user_id == user_id, LoginActivity.logged_out_at.is_(None)
    )
    keep_device = None
    if keep_sid is not None:
        query = query.where(LoginActivity.id != keep_sid)
        kept = await db.get(LoginActivity, keep_sid)
        keep_device = kept.device_id if kept is not None and kept.user_id == user_id else None
    await db.execute(query.values(logged_out_at=now))
    tokens = delete(PushToken).where(PushToken.user_id == user_id)
    if keep_device:
        tokens = tokens.where(PushToken.device_id != keep_device)
    await db.execute(tokens)


async def save_push_token(db: AsyncSession, user_id: int, device_id: str, token: str) -> None:
    saved = await db.scalar(
        select(PushToken).where(PushToken.user_id == user_id, PushToken.device_id == device_id)
    )
    if saved is None:
        db.add(PushToken(user_id=user_id, device_id=device_id, token=token))
    else:
        saved.token = token
        saved.updated_at = datetime.now(timezone.utc)


async def recent(db: AsyncSession, user_id: int, limit: int = 20) -> list[LoginActivity]:
    return list(
        (
            await db.scalars(
                select(LoginActivity)
                .where(LoginActivity.user_id == user_id)
                .order_by(LoginActivity.logged_in_at.desc())
                .limit(limit)
            )
        ).all()
    )


async def clean_old(db: AsyncSession) -> int:
    """Rows of logins that ended or ran out KEEP_DAYS ago (daily, token_cleanup.py)."""
    before = datetime.now(timezone.utc) - timedelta(days=KEEP_DAYS)
    result = await db.execute(delete(LoginActivity).where(LoginActivity.last_seen_at < before))
    return result.rowcount or 0
