"""Push notifications through Expo's push service (free; Expo passes them on to Google FCM and
Apple APNs). Runs as a background task: a failure is only logged, never seen by the user."""

import httpx
from sqlalchemy import delete

from app import config
from app.database.db import sessionLocal
from app.models.login_activity import PushToken

EXPO_PUSH_URL = "https://exp.host/--/api/v2/push/send"
# The Android channel the app makes for these (notifications.ts).
SECURITY_CHANNEL = "security"


def is_expo_token(token: str) -> bool:
    return token.startswith(("ExponentPushToken[", "ExpoPushToken[")) and token.endswith("]")


async def send_push(tokens: list[str], title: str, body: str, data: dict | None = None) -> None:
    if not tokens:
        return
    messages = [
        {
            "to": token,
            "title": title,
            "body": body,
            "data": data or {},
            "sound": "default",
            "priority": "high",
            "channelId": SECURITY_CHANNEL,
        }
        for token in tokens
    ]
    headers = {"Accept": "application/json", "Content-Type": "application/json"}
    if config.EXPO_ACCESS_TOKEN:
        headers["Authorization"] = f"Bearer {config.EXPO_ACCESS_TOKEN}"
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            response = await client.post(EXPO_PUSH_URL, json=messages, headers=headers)
        response.raise_for_status()
        tickets = response.json().get("data") or []
    except Exception as error:
        print(f"[push] sending to {len(tokens)} device(s) failed: {error}", flush=True)
        return

    # One ticket per message, in the same order. The app was uninstalled: forget that token.
    gone = [
        token
        for token, ticket in zip(tokens, tickets)
        if ticket.get("status") == "error"
        and (ticket.get("details") or {}).get("error") == "DeviceNotRegistered"
    ]
    sent = sum(1 for ticket in tickets if ticket.get("status") == "ok")
    print(f"[push] '{title}' sent to {sent}/{len(tokens)} device(s)", flush=True)
    if gone:
        try:
            async with sessionLocal() as session:
                await session.execute(delete(PushToken).where(PushToken.token.in_(gone)))
                await session.commit()
        except Exception as error:
            print(f"[push] removing old tokens failed: {error}", flush=True)
