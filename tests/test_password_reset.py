import pytest
from pydantic import ValidationError

from app.schemas.auth import ChangePasswordRequest, ResetPasswordRequest
from app.services import mailer, password_reset


def test_code_is_six_digits() -> None:
    for _ in range(200):
        code = password_reset.new_code()
        assert len(code) == 6 and code.isdigit()


def test_email_body_has_code_and_expiry() -> None:
    body = password_reset.reset_email_body("Asha", "042137")
    assert "042137" in body and "10 minutes" in body and "Asha" in body


def test_reset_request_needs_six_digit_code_and_long_password() -> None:
    ResetPasswordRequest(email="a@x.com", code="123456", new_password="newpass12")
    with pytest.raises(ValidationError):
        ResetPasswordRequest(email="a@x.com", code="12345", new_password="newpass12")
    with pytest.raises(ValidationError):
        ResetPasswordRequest(email="a@x.com", code="abcdef", new_password="newpass12")
    with pytest.raises(ValidationError):
        ResetPasswordRequest(email="a@x.com", code="123456", new_password="short")


def test_change_request_needs_long_new_password() -> None:
    ChangePasswordRequest(current_password="x", new_password="newpass12")
    with pytest.raises(ValidationError):
        ChangePasswordRequest(current_password="x", new_password="short")


def test_change_request_uses_the_apps_field_name() -> None:
    # The app sends current_password; the old name is refused (extra="forbid").
    with pytest.raises(ValidationError):
        ChangePasswordRequest(old_password="x", new_password="newpass12")


def test_mail_without_smtp_only_prints(monkeypatch, capsys) -> None:
    monkeypatch.setattr(mailer.config, "SMTP_HOST", "")
    mailer.send_email("a@x.com", "Code", "123456")
    assert "123456" in capsys.readouterr().out


def test_mail_failure_does_not_raise(monkeypatch) -> None:
    monkeypatch.setattr(mailer.config, "SMTP_HOST", "smtp.invalid")

    def boom(*_args):
        raise OSError("no server")

    monkeypatch.setattr(mailer, "_send", boom)
    mailer.send_email("a@x.com", "Code", "123456")