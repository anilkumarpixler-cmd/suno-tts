from datetime import datetime, timedelta, timezone

from app.models.user import User
from app.services.account_cleanup import DEACTIVATE_DAYS, is_paused

NOW = datetime(2026, 11, 27, 12, 0, tzinfo=timezone.utc)


def _user(deactivated_at=None, delete_after=None) -> User:
    return User(
        name="Test",
        email="t@example.com",
        password_hash="x",
        deactivated_at=deactivated_at,
        delete_after=delete_after,
    )


def test_active_account_is_not_paused():
    assert not is_paused(_user(), NOW)


def test_deactivated_account_is_paused_for_7_days():
    assert is_paused(_user(deactivated_at=NOW - timedelta(days=1)), NOW)
    # After DEACTIVATE_DAYS the pause ends by itself, even before the sweep clears it.
    assert not is_paused(_user(deactivated_at=NOW - timedelta(days=DEACTIVATE_DAYS, seconds=1)), NOW)


def test_account_waiting_to_be_deleted_is_paused():
    assert is_paused(_user(delete_after=NOW + timedelta(days=3)), NOW)
    # Past its date it stays refused until the sweep deletes it.
    assert is_paused(_user(delete_after=NOW - timedelta(hours=1)), NOW)
