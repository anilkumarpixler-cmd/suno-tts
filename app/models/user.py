from datetime import datetime

from sqlalchemy import CheckConstraint, String, DateTime, func
from sqlalchemy.orm import Mapped, mapped_column

from app.database.db import Base

# users.status values.
USER_ACTIVE = "active"
USER_DEACTIVATED = "deactivated"
# My account → Delete account: deleted for good at delete_after unless the user logs in before.
USER_PENDING_DELETION = "pending_deletion"


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True ,autoincrement=True)

    # The person's name (shown in the app). Not unique: the email is the login.
    name: Mapped[str] = mapped_column(String(50), nullable=False)
    email: Mapped[str] = mapped_column(String(100), unique=True, nullable=False ,index=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    # Bucket key of the profile picture (avatars/<user id>/<random>.jpg), None when unset.
    # A key, not a URL: the bucket is private, so UserResponse signs a fresh link each time.
    avatar_key: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    # "active" or "deactivated" (My account → Deactivate; logging in with reactivate undoes it).
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, server_default=USER_ACTIVE, default=USER_ACTIVE, index=True
    )
    # When the status last changed; None for an account that was never deactivated.
    status_changed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # Only while pending_deletion: when the hourly cleanup deletes the account for good.
    delete_after: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        CheckConstraint(
            f"status IN ('{USER_ACTIVE}', '{USER_DEACTIVATED}', '{USER_PENDING_DELETION}')",
            name="ck_users_status",
        ),
    )