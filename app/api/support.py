"""Help & Support: Report a Problem, Contact Support, Send Feedback, Rate App, Suggest a Feature and
Request a Story all send their form here (POST /v1/support). Each message is one support_requests
row; problems and contact requests are also emailed to SUPPORT_INBOX, and the user gets a "we got
it" email with the number."""

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import SUPPORT_INBOX
from app.core.auth_dependencies import get_current_user
from app.core.rate_limit import limiter
from app.database.db import get_db
from app.models.support_request import SupportRequest
from app.models.user import User
from app.schemas.support import REQUIRED_FIELDS, SupportCreate, SupportCreated
from app.services.mailer import send_email

router = APIRouter(prefix="/support", tags=["support"])

# Only these are emailed: they expect a reply. Ideas and ratings are read in the table.
EMAILED_TYPES = {"problem": "Problem", "contact": "Contact request"}


def _as_text(row: SupportRequest) -> str:
    """The answers one per line, then the app and phone ("App 1.0.3 | android 14 | Theme dark")."""
    lines = [f"{key}: {value}" for key, value in row.fields.items()]
    device = []
    if row.app_version:
        device.append(f"App {row.app_version}")
    if row.platform:
        device.append(f"{row.platform} {row.os_version or ''}".strip())
    if row.theme:
        device.append(f"Theme {row.theme}")
    if device:
        lines += ["", " | ".join(device)]
    return "\n".join(lines)


@router.post("", response_model=SupportCreated, status_code=201)
@limiter.limit("5/minute")
async def create_support_request(
    request: Request,
    body: SupportCreate,
    background: BackgroundTasks,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    # Empty answers are dropped, so a required field of only spaces counts as missing.
    fields = {key: value.strip() for key, value in body.fields.items() if value.strip()}
    if any(key not in fields for key in REQUIRED_FIELDS[body.type]):
        raise HTTPException(status_code=400, detail="Please fill in the required fields")
    if body.type == "rating" and body.rating is None:
        raise HTTPException(status_code=400, detail="Please choose a rating")

    row = SupportRequest(
        user_id=user.id,
        type=body.type,
        fields=fields,
        rating=body.rating if body.type == "rating" else None,
        app_version=body.app_version,
        platform=body.platform,
        os_version=body.os_version,
        theme=body.theme if body.type == "problem" else None,
    )
    db.add(row)
    try:
        await db.commit()
    except Exception:
        await db.rollback()
        raise HTTPException(status_code=500, detail="Could not send your message")

    # After the reply (background), so the app never waits on the mail server.
    label = EMAILED_TYPES.get(body.type)
    if label:
        text = _as_text(row)
        if SUPPORT_INBOX:
            background.add_task(
                send_email, SUPPORT_INBOX, f"Suno – {label} #{row.id} from {user.email}", text
            )
        background.add_task(
            send_email,
            user.email,
            f"Suno – we got your message #{row.id}",
            f"Hi {user.name},\n\nThanks for writing to us. The Suno team will reply to this email "
            f"soon.\n\nYour message (#{row.id}):\n{text}",
        )
    return {"id": row.id}
