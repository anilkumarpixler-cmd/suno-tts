from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Index, Integer, String, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from app.database.db import Base


class LoginActivity(Base):
    """One login of an account on one device: from the login until its log out. Its `id` is
    the `sid` in that login's tokens, so a refresh, log out or password change knows which
    login it is (app/services/login_activity.py)."""

    __tablename__ = "login_activity"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    # The app's random id for this phone / browser (deviceId.ts). None: an app too old to send it.
    device_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # e.g. "OnePlus CPH2619 · Android 15", "Chrome on Windows".
    device_name: Mapped[str] = mapped_column(String(100), nullable=False)
    # android / ios / web
    platform: Mapped[str | None] = mapped_column(String(20), nullable=True)
    ip: Mapped[str | None] = mapped_column(String(45), nullable=True)
    # From the IP (app/services/geo.py), e.g. "Mohali, Punjab, India". None: unknown / local IP.
    location: Mapped[str | None] = mapped_column(String(120), nullable=True)
    logged_in_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    # Moved on every refresh: a login not seen for REFRESH_TOKEN_EXPIRE_DAYS has run out.
    last_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    # Set by a log out, and when the server ends the login (password change, "Not me", deactivate).
    logged_out_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (Index("ix_login_activity_user_device", "user_id", "device_id"),)


class PushToken(Base):
    """The Expo push token of a device for an account logged in on it: where a new-login alert
    is sent. Removed when that login ends; one phone with two accounts has two rows."""

    __tablename__ = "push_tokens"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    device_id: Mapped[str] = mapped_column(String(64), nullable=False)
    # ExponentPushToken[...]
    token: Mapped[str] = mapped_column(String(200), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    __table_args__ = (UniqueConstraint("user_id", "device_id", name="uq_push_tokens_user_device"),)
