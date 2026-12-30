"""Pydantic-validated LangChain tools for SparkCare Dental & Aesthetic Clinic."""

from __future__ import annotations

import json
import re
from datetime import date as date_cls
from datetime import datetime, timedelta, timezone
from typing import Type

from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app import database
from app.database import Appointment, Lead, normalize_phone_number, utc_now

IST_ZONE = timezone(timedelta(hours=5, minutes=30))

CLINIC_HOURS_DISPLAY = "Monday – Saturday, 9:00 AM – 7:00 PM (Closed on Sundays)"
CLINIC_LOCATION = "SparkCare Dental & Aesthetic Clinic, RS Puram, Coimbatore, Tamil Nadu"

CLINIC_SERVICES = [
    {"name": "General Consultation", "price_inr": 300, "price_display": "₹300", "duration_mins": 30},
    {"name": "Teeth Cleaning", "price_inr": 1200, "price_display": "₹1,200", "duration_mins": 45},
    {"name": "Teeth Whitening", "price_inr": 3500, "price_display": "₹3,500", "duration_mins": 60},
    {"name": "Root Canal", "price_inr": 4500, "price_display": "₹4,500", "duration_mins": 60},
    {"name": "Braces Consultation", "price_inr": 500, "price_display": "₹500", "duration_mins": 30},
]

CLINIC_TIME_SLOTS = [
    "10:00 AM",
    "11:00 AM",
    "12:00 PM",
    "1:00 PM",
    "2:00 PM",
    "3:00 PM",
    "4:00 PM",
    "5:00 PM",
    "6:00 PM",
]


def local_today() -> date_cls:
    """Return current date in India Standard Time (clinic timezone)."""
    return datetime.now(IST_ZONE).date()


def validate_appointment_date(date_str: str) -> date_cls:
    """Validate YYYY-MM-DD format."""
    cleaned = (date_str or "").strip()
    try:
        return datetime.strptime(cleaned, "%Y-%m-%d").date()
    except ValueError as exc:
        raise ValueError("Date must be in YYYY-MM-DD format (e.g., 2026-12-31).") from exc


def normalize_time_slot(raw_slot: str) -> str:
    """Normalize user/LLM time input to one of CLINIC_TIME_SLOTS (10:00 AM – 6:00 PM)."""
    cleaned = re.sub(r"\s+", " ", (raw_slot or "").strip().upper())
    cleaned = cleaned.replace(".", "")

    # Match formats like '10:00 AM', '10 AM', '2:00 PM', '14:00', '14', '2:00'
    match = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?\s*(AM|PM)?", cleaned)
    if not match:
        raise ValueError(
            f"Invalid time slot '{raw_slot}'. Choose an hourly slot between 10:00 AM and 6:00 PM."
        )

    hour = int(match.group(1))
    minute = int(match.group(2) or 0)
    meridiem = match.group(3)

    if minute != 0:
        raise ValueError(
            f"Appointments are scheduled on the hour only (received '{raw_slot}'). "
            f"Available hourly slots: {', '.join(CLINIC_TIME_SLOTS)}."
        )

    if meridiem:
        if hour < 1 or hour > 12:
            raise ValueError(f"Invalid 12-hour time '{raw_slot}'.")
        if meridiem == "AM":
            hour_24 = 0 if hour == 12 else hour
        else:
            hour_24 = 12 if hour == 12 else hour + 12
    else:
        # Infer clinic working hours if AM/PM omitted
        if 1 <= hour <= 6:
            hour_24 = hour + 12
        elif 10 <= hour <= 18:
            hour_24 = hour
        else:
            raise ValueError(
                f"Time '{raw_slot}' is outside clinic booking hours (10:00 AM – 6:00 PM)."
            )

    if hour_24 < 10 or hour_24 > 18:
        raise ValueError(
            f"Time '{raw_slot}' is outside booking hours. Hourly slots are 10:00 AM to 6:00 PM."
        )

    if hour_24 == 12:
        canonical = "12:00 PM"
    elif hour_24 > 12:
        canonical = f"{hour_24 - 12}:00 PM"
    else:
        canonical = f"{hour_24}:00 AM"

    return canonical


def normalize_service_name(raw_service: str) -> str:
    """Match service string to canonical clinic service name when applicable."""
    cleaned = (raw_service or "").strip()
    if not cleaned:
        return ""
    lowered = cleaned.lower()
    for svc in CLINIC_SERVICES:
        if svc["name"].lower() == lowered or svc["name"].lower() in lowered or lowered in svc["name"].lower():
            return svc["name"]
    return cleaned


class ClinicInfoInput(BaseModel):
    """Input schema for clinic info & pricing lookup (no parameters required)."""


class CheckSlotsInput(BaseModel):
    """Input schema for checking open appointment slots on a given date."""

    date: str = Field(
        ...,
        description="Target appointment date in YYYY-MM-DD format (e.g., '2026-12-31').",
    )

    @field_validator("date")
    @classmethod
    def _validate_date(cls, value: str) -> str:
        parsed = validate_appointment_date(value)
        return parsed.isoformat()


class SaveLeadInput(BaseModel):
    """Input schema for creating or updating a customer lead."""

    phone_number: str = Field(..., min_length=7, description="Customer WhatsApp phone number.")
    name: str = Field(default="", description="Customer full or first name.")
    interested_service: str = Field(default="", description="Dental or aesthetic service of interest.")
    notes: str = Field(default="", description="Optional notes about customer preferences or questions.")

    @field_validator("phone_number")
    @classmethod
    def _validate_phone(cls, value: str) -> str:
        normalized = normalize_phone_number(value)
        if len(normalized) < 8:
            raise ValueError("Invalid phone number.")
        return normalized


class BookAppointmentInput(BaseModel):
    """Input schema for booking a confirmed appointment slot."""

    phone_number: str = Field(..., min_length=7, description="Customer WhatsApp phone number.")
    customer_name: str = Field(..., min_length=1, description="Customer name for the appointment.")
    service: str = Field(..., min_length=2, description="Requested clinic service.")
    date: str = Field(..., description="Appointment date in YYYY-MM-DD format.")
    time_slot: str = Field(..., description="Requested hourly time slot (e.g., '10:00 AM', '2:00 PM').")

    @field_validator("phone_number")
    @classmethod
    def _validate_phone(cls, value: str) -> str:
        normalized = normalize_phone_number(value)
        if len(normalized) < 8:
            raise ValueError("Invalid phone number.")
        return normalized

    @field_validator("customer_name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Customer name is required to book an appointment.")
        return cleaned

    @field_validator("date")
    @classmethod
    def _validate_date(cls, value: str) -> str:
        parsed = validate_appointment_date(value)
        return parsed.isoformat()

    @field_validator("time_slot")
    @classmethod
    def _validate_slot(cls, value: str) -> str:
        return normalize_time_slot(value)


def _get_open_slots_for_date(db, date_str: str) -> tuple[list[str], list[str]]:
    """Return (available_slots, booked_slots) for the given YYYY-MM-DD date."""
    rows = db.execute(
        select(Appointment.time_slot).where(
            Appointment.appointment_date == date_str,
            Appointment.status == "confirmed",
        )
    ).scalars().all()
    booked_set = {slot for slot in rows}
    available = [slot for slot in CLINIC_TIME_SLOTS if slot not in booked_set]
    booked = [slot for slot in CLINIC_TIME_SLOTS if slot in booked_set]
    return available, booked


@tool("get_clinic_info_and_pricing", args_schema=ClinicInfoInput)
def get_clinic_info_and_pricing() -> str:
    """Return SparkCare clinic hours, Coimbatore location, and all services with INR pricing."""
    payload = {
        "clinic_name": "SparkCare Dental & Aesthetic Clinic",
        "location": CLINIC_LOCATION,
        "city": "Coimbatore",
        "hours": CLINIC_HOURS_DISPLAY,
        "booking_slots_window": "10:00 AM to 6:00 PM (hourly slots, Mon–Sat)",
        "services": CLINIC_SERVICES,
    }
    return json.dumps(payload, ensure_ascii=False)


@tool("check_available_slots", args_schema=CheckSlotsInput)
def check_available_slots(date: str) -> str:
    """Check SQLite for already-booked slots on `date` (YYYY-MM-DD) and return open hourly slots (10:00 AM–6:00 PM)."""
    parsed_date = validate_appointment_date(date)
    today = local_today()

    if parsed_date < today:
        return json.dumps(
            {
                "date": date,
                "is_open": False,
                "reason": f"{date} is in the past. Please choose today ({today.isoformat()}) or a future date.",
                "available_slots": [],
            },
            ensure_ascii=False,
        )

    if parsed_date.weekday() == 6:  # Sunday
        return json.dumps(
            {
                "date": date,
                "day_of_week": "Sunday",
                "is_open": False,
                "reason": "SparkCare Clinic is closed on Sundays. We are open Monday to Saturday, 9:00 AM – 7:00 PM.",
                "available_slots": [],
            },
            ensure_ascii=False,
        )

    db = database.SessionLocal()
    try:
        available, booked = _get_open_slots_for_date(db, date)
        return json.dumps(
            {
                "date": date,
                "day_of_week": parsed_date.strftime("%A"),
                "is_open": True,
                "available_slots": available,
                "booked_slots": booked,
                "total_open": len(available),
            },
            ensure_ascii=False,
        )
    finally:
        db.close()


def _upsert_lead(
    db,
    normalized_phone: str,
    name: str = "",
    service: str = "",
    target_status: str = "qualified",
    notes: str = "",
) -> Lead:
    """Create or update a Lead row in SQLite without downgrading an existing 'booked' status."""
    lead = db.execute(
        select(Lead).where(Lead.phone_number == normalized_phone)
    ).scalar_one_or_none()

    if lead is None:
        initial_status = target_status if (target_status == "booked" or name or service) else "new"
        lead = Lead(
            phone_number=normalized_phone,
            name=name,
            interested_service=service,
            status=initial_status,
            notes=notes,
        )
        db.add(lead)
        db.flush()
        return lead

    if name:
        lead.name = name
    if service:
        lead.interested_service = service
    if notes:
        lead.notes = f"{lead.notes} | {notes}".strip(" |") if lead.notes else notes

    if target_status == "booked":
        lead.status = "booked"
    elif lead.status == "new" and (lead.name or lead.interested_service):
        lead.status = "qualified"

    lead.updated_at = utc_now()
    db.flush()
    return lead


@tool("save_or_update_lead", args_schema=SaveLeadInput)
def save_or_update_lead(
    phone_number: str,
    name: str = "",
    interested_service: str = "",
    notes: str = "",
) -> str:
    """Upsert a customer lead record in SQLite using phone_number as unique identifier."""
    normalized_phone = normalize_phone_number(phone_number)
    cleaned_name = (name or "").strip()
    cleaned_service = normalize_service_name(interested_service)
    cleaned_notes = (notes or "").strip()

    db = database.SessionLocal()
    try:
        lead = _upsert_lead(
            db,
            normalized_phone=normalized_phone,
            name=cleaned_name,
            service=cleaned_service,
            target_status="qualified",
            notes=cleaned_notes,
        )
        db.commit()
        db.refresh(lead)
        return json.dumps({"saved": True, "lead": lead.to_dict()}, ensure_ascii=False)
    finally:
        db.close()


@tool("book_appointment", args_schema=BookAppointmentInput)
def book_appointment(
    phone_number: str,
    customer_name: str,
    service: str,
    date: str,
    time_slot: str,
) -> str:
    """Verify slot availability in SQLite, book the appointment, update lead status to 'booked', and return booking ID."""
    parsed_date = validate_appointment_date(date)
    today = local_today()
    normalized_phone = normalize_phone_number(phone_number)
    normalized_slot = normalize_time_slot(time_slot)
    canonical_service = normalize_service_name(service)
    cleaned_name = customer_name.strip()

    if parsed_date < today:
        return json.dumps(
            {
                "booked": False,
                "error": "PAST_DATE",
                "message": f"Cannot book an appointment for past date {date}. Today is {today.isoformat()}.",
            },
            ensure_ascii=False,
        )

    if parsed_date.weekday() == 6:
        return json.dumps(
            {
                "booked": False,
                "error": "CLINIC_CLOSED",
                "message": f"{date} is a Sunday. SparkCare Clinic is open Monday–Saturday only.",
            },
            ensure_ascii=False,
        )

    db = database.SessionLocal()
    try:
        # Check if slot is already confirmed
        existing = db.execute(
            select(Appointment).where(
                Appointment.appointment_date == date,
                Appointment.time_slot == normalized_slot,
                Appointment.status == "confirmed",
            )
        ).scalar_one_or_none()

        if existing is not None:
            _upsert_lead(
                db,
                normalized_phone=normalized_phone,
                name=cleaned_name,
                service=canonical_service,
                target_status="qualified",
                notes=f"Requested occupied slot {date} {normalized_slot}",
            )
            db.commit()
            available, _ = _get_open_slots_for_date(db, date)
            return json.dumps(
                {
                    "booked": False,
                    "error": "SLOT_ALREADY_BOOKED",
                    "message": (
                        f"The {normalized_slot} slot on {date} is already booked. "
                        f"Please choose another available slot."
                    ),
                    "requested_date": date,
                    "requested_slot": normalized_slot,
                    "available_slots": available,
                },
                ensure_ascii=False,
            )

        # Upsert Lead and transition status to 'booked'
        lead = _upsert_lead(
            db,
            normalized_phone=normalized_phone,
            name=cleaned_name,
            service=canonical_service,
            target_status="booked",
            notes=f"Booked {canonical_service} on {date} at {normalized_slot}",
        )

        appointment = Appointment(
            lead_id=lead.id,
            customer_name=cleaned_name,
            phone_number=normalized_phone,
            service=canonical_service,
            appointment_date=date,
            time_slot=normalized_slot,
            status="confirmed",
        )
        db.add(appointment)
        db.commit()
        db.refresh(appointment)

        return json.dumps(
            {
                "booked": True,
                "booking_id": appointment.booking_code,
                "appointment": appointment.to_dict(),
                "message": (
                    f"Appointment confirmed! Booking ID: {appointment.booking_code} for "
                    f"{cleaned_name} ({canonical_service}) on {date} at {normalized_slot}."
                ),
            },
            ensure_ascii=False,
        )
    except IntegrityError:
        db.rollback()
        available, _ = _get_open_slots_for_date(db, date)
        return json.dumps(
            {
                "booked": False,
                "error": "SLOT_ALREADY_BOOKED",
                "message": f"The {normalized_slot} slot on {date} was just taken. Please pick another open slot.",
                "available_slots": available,
            },
            ensure_ascii=False,
        )
    finally:
        db.close()


ALL_CLINIC_TOOLS = [
    get_clinic_info_and_pricing,
    check_available_slots,
    save_or_update_lead,
    book_appointment,
]
