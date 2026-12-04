"""The "new login" alert: an email to the account, and a push to its other logged-in devices.
Sent after the login reply (background tasks), so the login never waits for it."""

from datetime import datetime

from fastapi import BackgroundTasks

from app.services.login_activity import DeviceInfo
from app.services.mailer import send_email
from app.services.push import send_push

LOGIN_ALERT_SUBJECT = "New login to your Suno Stories account"
PUSH_TITLE = "New login to your account"


def _when(at: datetime) -> str:
    return at.strftime("%d %b %Y, %H:%M UTC")


def login_alert_body(name: str, info: DeviceInfo, at: datetime) -> str:
    lines = [
        f"Hi {name},\n",
        "Your Suno Stories account was just logged in on a new device.\n",
        f"Device:   {info.device_name}",
        f"Location: {info.location or 'Unknown'}",
    ]
    if info.ip:
        lines.append(f"IP:       {info.ip}")
    lines += [
        f"Time:     {_when(at)}\n",
        "If this was you, you don't need to do anything.\n",
        "If this wasn't you, someone may know your password. Open the app on your phone, tap the "
        "alert and choose \"No, secure my account\": every other device is logged out. Then change "
        "your password (Profile → Security → Change password).\n",
        "The Suno team\n",
    ]
    return "\n".join(lines)


def push_body(info: DeviceInfo) -> str:
    place = f" near {info.location}" if info.location else ""
    return f"{info.device_name}{place}. Wasn't you? Tap to secure your account."


def queue_alert(
    background_tasks: BackgroundTasks,
    *,
    user_id: int,
    email: str,
    name: str,
    info: DeviceInfo,
    sid: int,
    at: datetime,
    push_tokens: list[str],
) -> None:
    background_tasks.add_task(send_email, email, LOGIN_ALERT_SUBJECT, login_alert_body(name, info, at))
    if push_tokens:
        background_tasks.add_task(
            send_push,
            push_tokens,
            PUSH_TITLE,
            push_body(info),
            {
                "type": "new_login",
                "user_id": user_id,
                "sid": sid,
                "device_name": info.device_name,
                "location": info.location,
                "at": at.isoformat(),
            },
        )
