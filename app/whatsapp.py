"""Twilio WhatsApp webhook parsing, TwiML XML builder, and outbound WhatsApp sender."""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import quote
from xml.sax.saxutils import escape

import httpx
from fastapi import HTTPException, Request, status

from app.config import get_settings
from app.database import normalize_phone_number


class TwilioConfigurationError(RuntimeError):
    """Raised when Twilio Sandbox credentials are missing or still placeholders."""


class TwilioSendError(RuntimeError):
    """Raised when Twilio WhatsApp REST API rejects an outbound message."""


@dataclass(frozen=True)
class WhatsAppInboundMessage:
    """Parsed inbound message from Twilio WhatsApp Sandbox webhook."""

    from_number: str
    raw_from: str
    body: str
    profile_name: str = ""
    message_sid: str = ""


def normalize_whatsapp_number(phone_number: str) -> str:
    """Normalize Indian/international phone numbers to E.164 (e.g. 9876543210 -> +919876543210)."""
    normalized = normalize_phone_number(phone_number)
    digits = "".join(ch for ch in normalized if ch.isdigit())
    if len(digits) < 8:
        raise ValueError("Please provide a valid phone number with at least 8 digits.")
    return normalized if normalized.startswith("+") else f"+{digits}"


def build_wa_me_link(phone_number: str, message: str = "") -> str:
    """Build a https://wa.me/<digits>?text=<encoded> click-to-chat URL."""
    normalized = normalize_whatsapp_number(phone_number)
    digits = "".join(ch for ch in normalized if ch.isdigit())
    cleaned_msg = (message or "").strip()
    if not cleaned_msg:
        return f"https://wa.me/{digits}"
    return f"https://wa.me/{digits}?text={quote(cleaned_msg, safe='')}"


def format_whatsapp_address(phone_number: str) -> str:
    """Ensure phone number has the 'whatsapp:+...' format expected by Twilio."""
    return f"whatsapp:{normalize_whatsapp_number(phone_number)}"


async def parse_twilio_webhook(request: Request) -> WhatsAppInboundMessage:
    """Parse URL-encoded form payload sent by Twilio WhatsApp webhook."""
    form = await request.form()
    raw_from = str(form.get("From", "")).strip()
    body = str(form.get("Body", "")).strip()
    profile_name = str(form.get("ProfileName", "")).strip()
    message_sid = str(form.get("MessageSid", "")).strip()

    if not raw_from:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing required Twilio field 'From'.",
        )
    if not body:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing required Twilio field 'Body'.",
        )

    return WhatsAppInboundMessage(
        from_number=normalize_phone_number(raw_from),
        raw_from=raw_from,
        body=body,
        profile_name=profile_name,
        message_sid=message_sid,
    )


def build_twiml_response(message_text: str) -> str:
    """Build valid TwiML XML response for Twilio WhatsApp Messaging webhook."""
    safe_text = escape((message_text or "").strip())
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<Response>\n"
        f"  <Message>{safe_text}</Message>\n"
        "</Response>"
    )


def send_whatsapp_message(to_number: str, body: str) -> dict:
    """Send an outbound WhatsApp message to `to_number` via Twilio REST API."""
    settings = get_settings()
    if not settings.has_twilio_config:
        raise TwilioConfigurationError(
            "Twilio credentials are not configured. Set TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, "
            "and TWILIO_WHATSAPP_NUMBER in .env, or use the 'Open in WhatsApp (wa.me)' button."
        )

    cleaned_body = (body or "").strip()
    if not cleaned_body:
        raise ValueError("Message body cannot be empty.")

    from_addr = format_whatsapp_address(settings.twilio_whatsapp_number)
    to_addr = format_whatsapp_address(to_number)
    url = f"https://api.twilio.com/2010-04-01/Accounts/{settings.twilio_account_sid}/Messages.json"

    try:
        response = httpx.post(
            url,
            auth=(settings.twilio_account_sid, settings.twilio_auth_token),
            data={
                "From": from_addr,
                "To": to_addr,
                "Body": cleaned_body,
            },
            timeout=20.0,
        )
    except httpx.HTTPError as exc:
        raise TwilioSendError(f"Failed to reach Twilio API: {exc}") from exc

    if response.status_code >= 400:
        try:
            err_json = response.json()
            detail = err_json.get("message") or response.text
        except Exception:
            detail = response.text
        raise TwilioSendError(f"Twilio API error ({response.status_code}): {detail}")

    data = response.json()
    return {
        "sid": data.get("sid", ""),
        "status": data.get("status", "queued"),
        "from": data.get("from", from_addr),
        "to": data.get("to", to_addr),
    }
