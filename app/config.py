"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"

# Load .env if present (safe no-op when running with platform env vars e.g. Render)
load_dotenv(dotenv_path=ENV_PATH)


class Settings(BaseModel):
    """Runtime settings for SparkCare WhatsApp AI Bot."""

    groq_api_key: str = Field(default="")
    groq_model: str = Field(default="llama-3.3-70b-versatile")
    twilio_account_sid: str = Field(default="")
    twilio_auth_token: str = Field(default="")
    twilio_whatsapp_number: str = Field(default="whatsapp:+14155238886")
    database_url: str = Field(default=f"sqlite:///{(BASE_DIR / 'sparkcare.db').as_posix()}")
    clinic_name: str = Field(default="SparkCare Dental & Aesthetic Clinic")
    clinic_location: str = Field(default="RS Puram, Coimbatore, Tamil Nadu")

    @property
    def has_groq_key(self) -> bool:
        return bool(self.groq_api_key and self.groq_api_key.strip() and "your_" not in self.groq_api_key.lower())

    @property
    def has_twilio_config(self) -> bool:
        return bool(
            self.twilio_account_sid
            and self.twilio_auth_token
            and self.twilio_whatsapp_number
            and "your_" not in self.twilio_account_sid.lower()
            and "your_" not in self.twilio_auth_token.lower()
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings loaded from environment."""
    load_dotenv(dotenv_path=ENV_PATH, override=False)
    return Settings(
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip() or "llama-3.3-70b-versatile",
        twilio_account_sid=os.getenv("TWILIO_ACCOUNT_SID", "").strip(),
        twilio_auth_token=os.getenv("TWILIO_AUTH_TOKEN", "").strip(),
        twilio_whatsapp_number=os.getenv("TWILIO_WHATSAPP_NUMBER", "whatsapp:+14155238886").strip(),
        database_url=os.getenv(
            "DATABASE_URL",
            f"sqlite:///{(BASE_DIR / 'sparkcare.db').as_posix()}",
        ).strip(),
    )
