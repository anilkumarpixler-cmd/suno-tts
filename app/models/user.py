from datetime import datetime

from sqlalchemy import String, DateTime, func
from sqlalchemy.orm import Mapped, mapped_column

from app.database.db import Base


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True ,autoincrement=True)

    # The person's name (shown in the app). Not unique: the email is the login.
    name: Mapped[str] = mapped_column(String(50), nullable=False)
    email: Mapped[str] = mapped_column(String(100), unique=True, nullable=False ,index=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    # My account → Deactivate: set while the account is paused. Logging in again clears it, and
    # the account cleanup clears it by itself after DEACTIVATE_DAYS (app/services/account_cleanup.py).
    deactivated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # My account → Delete in 7 days: the account (and its voices) is deleted at this time unless
    # the user logs in before it. Indexed: the cleanup looks rows up by it.
    delete_after: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, index=True
    )