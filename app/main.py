"""FastAPI application routes, Twilio webhook, Chat Simulator API, and Dashboard serving."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app import database
from app.agent import AgentConfigurationError, draft_whatsapp_message, run_agent_turn
from app.config import get_settings
from app.database import Appointment, Lead, Message, get_db, init_db, normalize_phone_number, utc_now
from app.whatsapp import (
    TwilioConfigurationError,
    TwilioSendError,
    build_twiml_response,
    build_wa_me_link,
    normalize_whatsapp_number,
    parse_twilio_webhook,
    send_whatsapp_message,
)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite tables and indexes on application startup."""
    init_db()
    yield


app = FastAPI(
    title="SparkCare Dental & Aesthetic Clinic — WhatsApp AI Bot",
    description="LangGraph + Groq Llama 3.3 70B WhatsApp Lead Capture & Appointment Booking MVP",
    version="1.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class SimulateChatRequest(BaseModel):
    """Request schema for local WhatsApp Chat Simulator."""

    phone_number: str = Field(..., min_length=7, examples=["+919876543210"])
    message: str = Field(..., min_length=1, max_length=2000)

    @field_validator("phone_number")
    @classmethod
    def _clean_phone(cls, value: str) -> str:
        normalized = normalize_phone_number(value)
        if len(normalized) < 8:
            raise ValueError("Please provide a valid phone number.")
        return normalized

    @field_validator("message")
    @classmethod
    def _clean_message(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message cannot be empty.")
        return cleaned


class SimulateChatResponse(BaseModel):
    """Response schema for local WhatsApp Chat Simulator."""

    reply: str
    lead: dict


class SendWhatsAppRequest(BaseModel):
    """Request schema for sending a direct WhatsApp message via Twilio or wa.me link."""

    phone_number: str = Field(..., min_length=7, examples=["+919876543210"])
    message: str = Field(..., min_length=1, max_length=2000)
    mode: Literal["twilio", "link"] = Field(
        default="link",
        description="Delivery mode: 'twilio' sends via Twilio API when configured, 'link' returns a wa.me link.",
    )

    @field_validator("phone_number")
    @classmethod
    def _clean_phone(cls, value: str) -> str:
        return normalize_whatsapp_number(value)

    @field_validator("message")
    @classmethod
    def _clean_message(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message cannot be empty.")
        return cleaned


class DraftMessageRequest(BaseModel):
    """Request schema for drafting an outbound WhatsApp message with Groq AI."""

    phone_number: str = Field(..., min_length=7, examples=["+919876543210"])
    purpose: Literal["follow_up", "appointment_reminder", "promo"] = Field(default="follow_up")
    notes: str = Field(default="", max_length=500)

    @field_validator("phone_number")
    @classmethod
    def _clean_phone(cls, value: str) -> str:
        return normalize_whatsapp_number(value)


@app.get("/", include_in_schema=False)
async def serve_dashboard():
    """Serve the Admin Dashboard & WhatsApp Chat Simulator UI."""
    dashboard_file = STATIC_DIR / "dashboard.html"
    if not dashboard_file.exists():
        raise HTTPException(status_code=404, detail="Dashboard file not found.")
    return FileResponse(dashboard_file)


@app.get("/health")
async def health_check():
    """Health check endpoint for Render and monitoring."""
    settings = get_settings()
    return {
        "status": "ok",
        "clinic": settings.clinic_name,
        "groq_configured": settings.has_groq_key,
        "groq_model": settings.groq_model,
        "twilio_configured": settings.has_twilio_config,
    }


@app.post("/webhook/whatsapp")
async def twilio_whatsapp_webhook(request: Request):
    """Twilio WhatsApp Sandbox webhook receiving form data and returning TwiML XML."""
    inbound = await parse_twilio_webhook(request)
    try:
        result = await run_in_threadpool(
            run_agent_turn,
            phone_number=inbound.from_number,
            user_message=inbound.body,
            profile_name=inbound.profile_name,
        )
    except AgentConfigurationError as exc:
        twiml_err = build_twiml_response(
            "SparkCare AI is currently unavailable because GROQ_API_KEY is not configured."
        )
        return Response(content=twiml_err, media_type="application/xml", status_code=503)
    except Exception as exc:
        twiml_err = build_twiml_response(
            "Sorry, we hit a temporary snag processing your message. Please try again in a moment."
        )
        return Response(content=twiml_err, media_type="application/xml", status_code=500)

    twiml_xml = build_twiml_response(result["reply"])
    return Response(content=twiml_xml, media_type="application/xml", status_code=200)


@app.post("/api/simulate-chat", response_model=SimulateChatResponse)
async def simulate_chat(payload: SimulateChatRequest):
    """Simulate an inbound WhatsApp message locally without Twilio."""
    try:
        result = await run_in_threadpool(
            run_agent_turn,
            phone_number=payload.phone_number,
            user_message=payload.message,
        )
        return SimulateChatResponse(reply=result["reply"], lead=result["lead"])
    except AgentConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Agent execution failed: {exc}",
        ) from exc


def _log_outbound_message(phone_number: str, message: str) -> None:
    """Persist outbound assistant message and ensure a Lead row exists in SQLite."""
    db = database.SessionLocal()
    try:
        lead = db.execute(
            select(Lead).where(Lead.phone_number == phone_number)
        ).scalar_one_or_none()
        if lead is None:
            lead = Lead(
                phone_number=phone_number,
                name="",
                interested_service="",
                status="new",
                notes="Outbound WhatsApp initiated",
            )
            db.add(lead)
        db.add(Message(phone_number=phone_number, role="assistant", content=message))
        db.commit()
    finally:
        db.close()


@app.post("/api/send-whatsapp")
async def send_outbound_whatsapp(payload: SendWhatsAppRequest):
    """Send a direct WhatsApp message via Twilio when configured, or return a wa.me link."""
    wa_link = build_wa_me_link(payload.phone_number, payload.message)
    twilio_configured = get_settings().has_twilio_config

    if payload.mode == "twilio" and twilio_configured:
        try:
            twilio_res = await run_in_threadpool(
                send_whatsapp_message,
                to_number=payload.phone_number,
                body=payload.message,
            )
        except TwilioConfigurationError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
        except TwilioSendError as exc:
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

        await run_in_threadpool(_log_outbound_message, payload.phone_number, payload.message)
        return {
            "status": "sent",
            "wa_link": wa_link,
            "sid": twilio_res["sid"],
            "to": twilio_res["to"],
        }

    await run_in_threadpool(_log_outbound_message, payload.phone_number, payload.message)
    note = (
        "Twilio not configured; open wa_link to send directly"
        if not twilio_configured
        else "WhatsApp link ready; open wa_link to send directly"
    )
    return {
        "status": "ready_link",
        "wa_link": wa_link,
        "note": note,
    }


@app.post("/api/draft-message")
async def draft_outbound_message(payload: DraftMessageRequest):
    """Use Groq AI to draft a short, friendly WhatsApp message in English or Tanglish."""
    try:
        draft = await run_in_threadpool(
            draft_whatsapp_message,
            phone_number=payload.phone_number,
            purpose=payload.purpose,
            notes=payload.notes,
        )
        return {
            "draft": draft,
            "phone_number": payload.phone_number,
            "purpose": payload.purpose,
        }
    except AgentConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Draft generation failed: {exc}",
        ) from exc


@app.get("/api/dashboard-data")
async def get_dashboard_data(db: Session = Depends(get_db)):
    """Return KPIs, leads, appointments, and recent conversation logs for the dashboard."""
    leads = db.execute(select(Lead).order_by(Lead.updated_at.desc(), Lead.id.desc())).scalars().all()
    appointments = (
        db.execute(select(Appointment).order_by(Appointment.id.desc())).scalars().all()
    )
    recent_messages = (
        db.execute(select(Message).order_by(Message.id.desc()).limit(30)).scalars().all()
    )

    total_leads = len(leads)
    new_leads = sum(1 for lead in leads if lead.status == "new")
    qualified_leads = sum(1 for lead in leads if lead.status == "qualified")
    booked_leads = sum(1 for lead in leads if lead.status == "booked")

    confirmed_appointments = sum(1 for appt in appointments if appt.status == "confirmed")
    cancelled_appointments = sum(1 for appt in appointments if appt.status == "cancelled")
    total_messages = db.execute(select(func.count(Message.id))).scalar_one()

    conversion_rate_pct = round((booked_leads / total_leads) * 100, 1) if total_leads > 0 else 0.0

    settings = get_settings()
    return {
        "groq_configured": settings.has_groq_key,
        "groq_model": settings.groq_model,
        "twilio_configured": settings.has_twilio_config,
        "kpis": {
            "total_leads": total_leads,
            "new_leads": new_leads,
            "qualified_leads": qualified_leads,
            "booked_leads": booked_leads,
            "confirmed_appointments": confirmed_appointments,
            "cancelled_appointments": cancelled_appointments,
            "conversion_rate_pct": conversion_rate_pct,
            "total_messages": total_messages,
        },
        "leads": [lead.to_dict() for lead in leads],
        "appointments": [appt.to_dict() for appt in appointments],
        "recent_messages": [msg.to_dict() for msg in recent_messages],
    }


@app.patch("/api/appointments/{appointment_id}/cancel")
async def cancel_appointment(appointment_id: int, db: Session = Depends(get_db)):
    """Cancel a confirmed appointment and free its date/time slot."""
    appointment = db.get(Appointment, appointment_id)
    if appointment is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Appointment #{appointment_id} not found.",
        )

    if appointment.status == "cancelled":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Appointment {appointment.booking_code} is already cancelled.",
        )

    appointment.status = "cancelled"

    # If the lead has no other confirmed appointments, downgrade status back to 'qualified'
    if appointment.lead_id is not None:
        other_confirmed = db.execute(
            select(Appointment.id).where(
                Appointment.lead_id == appointment.lead_id,
                Appointment.id != appointment.id,
                Appointment.status == "confirmed",
            )
        ).first()
        if other_confirmed is None:
            lead = db.get(Lead, appointment.lead_id)
            if lead is not None and lead.status == "booked":
                lead.status = "qualified"
                lead.updated_at = utc_now()

    db.commit()
    db.refresh(appointment)

    return {
        "cancelled": True,
        "message": f"Appointment {appointment.booking_code} cancelled and slot freed.",
        "appointment": appointment.to_dict(),
    }
