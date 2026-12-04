from __future__ import annotations

import os
from pathlib import Path


def _load_dotenv() -> None:
    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ[key.strip()] = value.strip().strip('"').strip("'")


_load_dotenv()

COLAB_TTS_URL = (
    os.environ.get("COLAB_TTS_URL", "").strip().rstrip("/")
    or os.environ.get("GPU_URL", "").strip().rstrip("/")
)
COLAB_TTS_SECRET = os.environ.get("COLAB_TTS_SECRET", "").strip()
COLAB_TTS_TIMEOUT = float(os.environ.get("COLAB_TTS_TIMEOUT", "180"))

# S3-compatible bucket for finished stories (Backblaze B2 now, R2 later: only these values change).
STORAGE_ENDPOINT = os.environ.get("STORAGE_ENDPOINT", "").strip().rstrip("/")
STORAGE_REGION = os.environ.get("STORAGE_REGION", "").strip()
STORAGE_ACCESS_KEY_ID = os.environ.get("STORAGE_ACCESS_KEY_ID", "").strip()
STORAGE_SECRET_ACCESS_KEY = os.environ.get("STORAGE_SECRET_ACCESS_KEY", "").strip()
STORAGE_BUCKET = os.environ.get("STORAGE_BUCKET", "").strip()

# Email for password reset codes (app/services/email.py). Empty SMTP_HOST: the code is only
# printed in the server console (for local testing).
SMTP_HOST = os.environ.get("SMTP_HOST", "").strip()
SMTP_PORT = int(os.environ.get("SMTP_PORT", "587"))
SMTP_USER = os.environ.get("SMTP_USER", "").strip()
SMTP_PASSWORD = os.environ.get("SMTP_PASSWORD", "").strip()
MAIL_FROM = os.environ.get("MAIL_FROM", "").strip() or SMTP_USER

# Help & Support (app/api/support.py): a new Report a Problem / Contact Support is emailed here.
# Empty: not emailed, only saved in support_requests.
SUPPORT_INBOX = os.environ.get("SUPPORT_INBOX", "").strip()

# New-login alerts (app/services/login_alert.py).
# MaxMind GeoLite2-City database for the city / country of a login's IP (app/services/geo.py).
# Missing file: logins are saved without a location.
GEOIP_DB_PATH = os.environ.get(
    "GEOIP_DB_PATH", str(Path(__file__).resolve().parents[1] / "data" / "GeoLite2-City.mmdb")
).strip()
# Optional: only when "Enhanced push security" is on in the Expo project (app/services/push.py).
EXPO_ACCESS_TOKEN = os.environ.get("EXPO_ACCESS_TOKEN", "").strip()
