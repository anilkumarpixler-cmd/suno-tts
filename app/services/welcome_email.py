"""The email a new account gets right after signup (sent by app/api/auth.py, in the background)."""

WELCOME_SUBJECT = "Welcome to Suno Stories"


def welcome_email_body(name: str) -> str:
    return (
        f"Hi {name},\n\n"
        "Welcome to Suno Stories! Your account is ready.\n\n"
        "Here's how to get started:\n"
        "- Add a family voice: open the Voices tab, tap Add family voice and record a short clip.\n"
        "- Play a story in that voice: pick a story on Home and choose your voice as the narrator.\n"
        "- Set a Sleep timer: Profile → Sleep timer, so stories pause at bedtime.\n\n"
        "Questions or problems? Open Profile → Help & Support in the app.\n\n"
        "If you didn't create this account, you can ignore this email.\n\n"
        "The Suno team\n"
    )
