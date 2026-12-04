"""Sends plain-text emails over SMTP (Gmail, Brevo, Resend, SendGrid... only .env changes)."""

import smtplib
import ssl
from email.message import EmailMessage

from app import config


def email_configured() -> bool:
    return bool(config.SMTP_HOST)


def _send(to: str, subject: str, body: str) -> None:
    message = EmailMessage()
    message["From"] = config.MAIL_FROM
    message["To"] = to
    message["Subject"] = subject
    message.set_content(body)

    context = ssl.create_default_context()
    if config.SMTP_PORT == 465:
        with smtplib.SMTP_SSL(config.SMTP_HOST, config.SMTP_PORT, context=context, timeout=20) as smtp:
            if config.SMTP_USER:
                smtp.login(config.SMTP_USER, config.SMTP_PASSWORD)
            smtp.send_message(message)
    else:
        with smtplib.SMTP(config.SMTP_HOST, config.SMTP_PORT, timeout=20) as smtp:
            smtp.starttls(context=context)
            if config.SMTP_USER:
                smtp.login(config.SMTP_USER, config.SMTP_PASSWORD)
            smtp.send_message(message)


def send_email(to: str, subject: str, body: str) -> None:
    """Runs as a background task (after the reply is sent), so a slow mail server never delays
    the request. A failure is only logged: the user can ask for a new code."""
    if not email_configured():
        print(f"[email] SMTP not set, not sent. To: {to} | {subject}\n{body}", flush=True)
        return
    try:
        _send(to, subject, body)
        print(f"[email] sent '{subject}' to {to}", flush=True)
    except Exception as error:
        print(f"[email] sending to {to} failed: {error}", flush=True)
