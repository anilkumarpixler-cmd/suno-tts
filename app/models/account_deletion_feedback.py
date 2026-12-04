from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column

from app.database.db import Base


class AccountDeletionFeedback(Base):
    """Why a user deleted their account (the reason picked on the Delete account page). Kept after
    the account is deleted for good: user_id then becomes NULL, so the row no longer names anyone."""

    __tablename__ = "account_deletion_feedback"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    reason: Mapped[str] = mapped_column(String(100), nullable=False)
    # Only for the reason "Other": the user's own words.
    other_text: Mapped[str | None] = mapped_column(String(200), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
