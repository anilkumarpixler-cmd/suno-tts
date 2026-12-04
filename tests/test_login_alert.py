from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from app.schemas.auth import LoginRequest, RefreshRequest
from app.services.geo import ip_to_location
from app.services.login_activity import DeviceInfo, _name_from_user_agent
from app.services.login_alert import login_alert_body, push_body
from app.services.push import is_expo_token

INFO = DeviceInfo(
    device_id="abc",
    device_name="Chrome on Windows",
    platform="web",
    ip="49.36.1.2",
    location="Mohali, Punjab, India",
)


def test_local_ips_have_no_location() -> None:
    for ip in ("127.0.0.1", "192.168.1.5", "10.0.0.2", "::1", "not an ip", None):
        assert ip_to_location(ip) is None


def test_device_name_from_user_agent() -> None:
    chrome = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/140.0 Safari/537.36"
    assert _name_from_user_agent(chrome) == "Chrome on Windows"
    edge = chrome + " Edg/140.0"
    assert _name_from_user_agent(edge) == "Edge on Windows"
    assert _name_from_user_agent("okhttp/4.12") == "Unknown device"


def test_email_names_device_place_and_time() -> None:
    body = login_alert_body("Asha", INFO, datetime(2026, 12, 2, 17, 5, tzinfo=timezone.utc))
    assert "Asha" in body and "Chrome on Windows" in body
    assert "Mohali, Punjab, India" in body and "49.36.1.2" in body
    assert "02 Dec 2026, 17:05 UTC" in body


def test_unknown_location_still_reads_well() -> None:
    info = DeviceInfo(None, "Unknown device", None, None, None)
    body = login_alert_body("Asha", info, datetime(2026, 12, 2, tzinfo=timezone.utc))
    assert "Location: Unknown" in body and "IP:" not in body
    assert push_body(info) == "Unknown device. Wasn't you? Tap to secure your account."


def test_push_body_has_place() -> None:
    assert push_body(INFO).startswith("Chrome on Windows near Mohali, Punjab, India.")


def test_expo_token_shape() -> None:
    assert is_expo_token("ExponentPushToken[xxxxxxxxxxxxxxxxxxxxxx]")
    assert is_expo_token("ExpoPushToken[xxxxxxxxxxxxxxxxxxxxxx]")
    assert not is_expo_token("fcm-token-123")


def test_login_and_refresh_take_device_fields_only() -> None:
    login = LoginRequest(email="a@x.com", password="x", device_id="d1", device_name="Pixel 9", platform="android")
    assert login.device_id == "d1"
    RefreshRequest(refresh_token="t", device_id="d1")
    # Old apps send no device fields: still fine.
    LoginRequest(email="a@x.com", password="x")
    with pytest.raises(ValidationError):
        LoginRequest(email="a@x.com", password="x", gps="1,2")
