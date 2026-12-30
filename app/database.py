"""SQLAlchemy ORM models and SQLite database session management."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Generator

from sqlalchemy import (
    CheckConstraint,
    Column,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    create_engine,
    event,
    text,
)
from sqlalchemy.orm import Session, declarative_base, relationship, sessionmaker

from app.config import get_settings


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def normalize_phone_number(raw_phone: str) -> str:
    """Normalize WhatsApp/E.164 phone numbers consistently (strips 'whatsapp:' prefix)."""
    cleaned = (raw_phone or "").strip()
    if cleaned.lower().startswith("whatsapp:"):
        cleaned = cleaned.split(":", 1)[1].strip()
    for ch in (" ", "-", "(", ")"):
        cleaned = cleaned.replace(ch, "")
    if cleaned and not cleaned.startswith("+") and cleaned.isdigit():
        if len(cleaned) == 10:
            cleaned = f"+91{cleaned}"
        elif len(cleaned) == 11 and cleaned.startswith("0"):
            cleaned = f"+91{cleaned[1:]}"
        else:
            cleaned = f"+{cleaned}"
    return cleaned


Base = declarative_base()


class Lead(Base):
    """Customer lead tracked across WhatsApp conversations."""

    __tablename__ = "leads"

    id = Column(Integer, primary_key=True, index=True)
    phone_number = Column(String(32), unique=True, nullable=False, index=True)
    name = Column(String(120), nullable=False, default="")
    interested_service = Column(String(120), nullable=False, default="")
    status = Column(
        String(20),
        CheckConstraint("status IN ('new', 'qualified', 'booked')", name="ck_lead_status"),
        nullable=False,
        default="new",
        index=True,
    )
    notes = Column(Text, nullable=False, default="")
    created_at = Column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)

    appointments = relationship("Appointment", back_populates="lead", cascade="all, delete-orphan")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "phone_number": self.phone_number,
            "name": self.name,
            "interested_service": self.interested_service,
            "status": self.status,
            "notes": self.notes,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class Appointment(Base):
    """Confirmed or cancelled clinic appointment slot."""

    __tablename__ = "appointments"
    __table_args__ = (
        # Prevent double-booking the same date + time_slot while still allowing re-booking cancelled slots
        Index(
            "uq_confirmed_date_slot",
            "appointment_date",
            "time_slot",
            unique=True,
            sqlite_where=text("status = 'confirmed'"),
        ),
    )

    id = Column(Integer, primary_key=True, index=True)
    lead_id = Column(Integer, ForeignKey("leads.id", ondelete="SET NULL"), nullable=True, index=True)
    customer_name = Column(String(120), nullable=False)
    phone_number = Column(String(32), nullable=False, index=True)
    service = Column(String(120), nullable=False)
    appointment_date = Column(String(10), nullable=False, index=True)  # YYYY-MM-DD
    time_slot = Column(String(16), nullable=False)  # e.g., "10:00 AM"
    status = Column(
        String(20),
        CheckConstraint("status IN ('confirmed', 'cancelled')", name="ck_appointment_status"),
        nullable=False,
        default="confirmed",
        index=True,
    )
    created_at = Column(DateTime(timezone=True), nullable=False, default=utc_now)

    lead = relationship("Lead", back_populates="appointments")

    @property
    def booking_code(self) -> str:
        return f"SC-{self.id:04d}"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "booking_id": self.booking_code,
            "lead_id": self.lead_id,
            "customer_name": self.customer_name,
            "phone_number": self.phone_number,
            "service": self.service,
            "appointment_date": self.appointment_date,
            "time_slot": self.time_slot,
            "status": self.status,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class Message(Base):
    """Per-message conversation log stored in SQLite."""

    __tablename__ = "messages"

    id = Column(Integer, primary_key=True, index=True)
    phone_number = Column(String(32), nullable=False, index=True)
    role = Column(
        String(20),
        CheckConstraint("role IN ('user', 'assistant')", name="ck_message_role"),
        nullable=False,
    )
    content = Column(Text, nullable=False)
    timestamp = Column(DateTime(timezone=True), nullable=False, default=utc_now, index=True)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "phone_number": self.phone_number,
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
        }


def _create_engine(database_url: str | None = None):
    url = database_url or get_settings().database_url
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    eng = create_engine(url, connect_args=connect_args, future=True)

    if url.startswith("sqlite"):
        @event.listens_for(eng, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.close()

    return eng


engine = _create_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)


def configure_database(database_url: str) -> None:
    """Rebind engine and SessionLocal to a different database URL (useful in tests)."""
    global engine, SessionLocal
    if engine is not None:
        engine.dispose()
    engine = _create_engine(database_url)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)
    init_db()


def init_db() -> None:
    """Create all SQLite tables and indexes if they do not exist."""
    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency providing a scoped SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
