from datetime import datetime

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Integer, SmallInteger, String, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.database.db import Base

# The Help & Support rows the app sends (HelpPage.tsx).
SUPPORT_TYPES = ("problem", "contact", "feedback", "rating", "feature", "story_request")
# Changed by the team while working through the messages.
SUPPORT_STATUSES = ("new", "in_progress", "closed")


def _sql_list(values: tuple[str, ...]) -> str:
    return ", ".join(f"'{value}'" for value in values)


class SupportRequest(Base):
    """One message from Help & Support. `id` is the number the user is shown ("#12")."""

    __tablename__ = "support_requests"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    # SET NULL: the message stays after the account is deleted, without naming anyone.
    user_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    type: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    # The form's filled-in answers by field key, e.g. {"area": "Playing stories", "what": "..."}.
    fields: Mapped[dict[str, str]] = mapped_column(JSONB, nullable=False, default=dict)
    # 1–5, only for type "rating".
    rating: Mapped[int | None] = mapped_column(SmallInteger, nullable=True)
    # Added by the app, not typed by the user.
    app_version: Mapped[str | None] = mapped_column(String(20), nullable=True)
    platform: Mapped[str | None] = mapped_column(String(20), nullable=True)
    os_version: Mapped[str | None] = mapped_column(String(20), nullable=True)
    # Report a Problem only: a look problem may show in one theme.
    theme: Mapped[str | None] = mapped_column(String(10), nullable=True)
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, server_default="new", default="new", index=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (
        CheckConstraint(f"type IN ({_sql_list(SUPPORT_TYPES)})", name="ck_support_requests_type"),
        CheckConstraint(f"status IN ({_sql_list(SUPPORT_STATUSES)})", name="ck_support_requests_status"),
        CheckConstraint("rating IS NULL OR rating BETWEEN 1 AND 5", name="ck_support_requests_rating"),
    )
