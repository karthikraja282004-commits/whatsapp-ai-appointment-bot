"""End-to-end verification script for SparkCare WhatsApp AI Lead & Booking Bot.

Usage:
  python test_flow.py          # Deterministic full-stack test using scripted LangChain LLM + real LangGraph/Tools/SQLite
  python test_flow.py --live   # Live HTTP test against http://127.0.0.1:8000 using configured GROQ_API_KEY
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import xml.etree.ElementTree as ET
from datetime import timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import httpx
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from sqlalchemy import select

from app import agent as agent_module
from app import database
from app.database import Appointment, Lead, Message
from app.main import app
from app.tools import local_today


class ScriptedClinicChatModel(BaseChatModel):
    """Test-only BaseChatModel that exercises real LangGraph tool calls and tool outputs."""

    @property
    def _llm_type(self) -> str:
        return "scripted-clinic-test-model"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedClinicChatModel":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        # Inspect the most recent message to decide whether to call a tool or summarize tool result
        last_msg = messages[-1]

        if isinstance(last_msg, ToolMessage):
            payload = json.loads(last_msg.content)
            tool_name = last_msg.name

            if tool_name == "get_clinic_info_and_pricing":
                services_lines = [
                    f"- *{s['name']}*: {s['price_display']}" for s in payload["services"]
                ]
                reply = (
                    f"Vanakkam! Welcome to *{payload['clinic_name']}* ({payload['city']}).\n"
                    f"Hours: {payload['hours']}\n"
                    + "\n".join(services_lines)
                )
            elif tool_name == "check_available_slots":
                if not payload.get("is_open"):
                    reply = payload.get("reason", "Clinic is closed on that date.")
                else:
                    slots = ", ".join(payload["available_slots"])
                    reply = f"Open slots on *{payload['date']}*: {slots}"
            elif tool_name == "book_appointment":
                if payload.get("booked"):
                    appt = payload["appointment"]
                    reply = (
                        f"Confirmed! Booking ID *{payload['booking_id']}* for "
                        f"{appt['customer_name']} ({appt['service']}) on "
                        f"{appt['appointment_date']} at {appt['time_slot']}."
                    )
                else:
                    open_slots = ", ".join(payload.get("available_slots", []))
                    reply = (
                        f"Sorry, {payload.get('message', 'that slot is unavailable.')} "
                        f"Available slots: {open_slots}"
                    )
            else:
                reply = json.dumps(payload)

            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])

        # Otherwise last_msg is a HumanMessage; trigger real tool calls based on user text
        text = str(last_msg.content).lower()
        # Extract caller phone from SystemMessage context
        caller_phone = "+919876543210"
        for msg in messages:
            if msg.type == "system" and "Caller phone number:" in str(msg.content):
                for line in str(msg.content).splitlines():
                    if "Caller phone number:" in line:
                        caller_phone = line.split("Caller phone number:", 1)[1].strip()
                        break

        target_date = _next_business_date_iso()

        if "service" in text or "price" in text or "hours" in text or "enna" in text:
            ai_msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_clinic_info_and_pricing",
                        "args": {},
                        "id": "call_faq_1",
                        "type": "tool_call",
                    }
                ],
            )
            return ChatResult(generations=[ChatGeneration(message=ai_msg)])

        if "check" in text or "available" in text or "slots" in text:
            ai_msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "check_available_slots",
                        "args": {"date": target_date},
                        "id": "call_slots_1",
                        "type": "tool_call",
                    }
                ],
            )
            return ChatResult(generations=[ChatGeneration(message=ai_msg)])

        if "book" in text:
            customer_name = "Priya" if "priya" in text else "Karthik"
            service = "General Consultation" if "general consultation" in text else "Teeth Cleaning"
            slot = "11:00 AM"
            ai_msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "book_appointment",
                        "args": {
                            "phone_number": caller_phone,
                            "customer_name": customer_name,
                            "service": service,
                            "date": target_date,
                            "time_slot": slot,
                        },
                        "id": "call_book_1",
                        "type": "tool_call",
                    }
                ],
            )
            return ChatResult(generations=[ChatGeneration(message=ai_msg)])

        if "draft a whatsapp message" in text:
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="Vanakkam! Reminder from *SparkCare Dental Clinic* (Coimbatore) — reply to confirm your slot!"
                        )
                    )
                ]
            )

        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content="How can I help you today?"))]
        )


def _next_business_date_iso() -> str:
    """Return tomorrow's YYYY-MM-DD (or Monday if tomorrow is Sunday)."""
    candidate = local_today() + timedelta(days=1)
    if candidate.weekday() == 6:
        candidate += timedelta(days=1)
    return candidate.isoformat()


def run_deterministic_suite() -> None:
    """Verify full FastAPI + LangGraph + Tools + SQLite flow without external Groq dependency."""
    target_date = _next_business_date_iso()
    temp_dir = tempfile.TemporaryDirectory()
    temp_db_path = Path(temp_dir.name) / "test_sparkcare.db"
    db_url = f"sqlite:///{temp_db_path.as_posix()}"

    # Isolate SQLite DB and inject scripted BaseChatModel into the real LangGraph pipeline
    original_url = database.engine.url.render_as_string(hide_password=False)
    database.configure_database(db_url)
    agent_module.set_llm_override(ScriptedClinicChatModel())

    try:
        with TestClient(app) as client:
            # 0) Verify Dashboard HTML & Health
            r_home = client.get("/")
            assert r_home.status_code == 200, f"GET / failed: {r_home.status_code}"
            assert "SparkCare Dental" in r_home.text

            # 1) Service / price FAQ
            r1 = client.post(
                "/api/simulate-chat",
                json={
                    "phone_number": "+919876543210",
                    "message": "Hi, what services and prices do you offer?",
                },
            )
            assert r1.status_code == 200, r1.text
            d1 = r1.json()
            assert "Teeth Cleaning" in d1["reply"]
            assert "1,200" in d1["reply"]
            assert "Coimbatore" in d1["reply"]
            print("[PASS] 1. Service/price FAQ returned clinic services & INR pricing.")

            # 2) Slot check returns open slots
            r2 = client.post(
                "/api/simulate-chat",
                json={
                    "phone_number": "+919876543210",
                    "message": f"Please check available slots for {target_date}",
                },
            )
            assert r2.status_code == 200, r2.text
            d2 = r2.json()
            assert "10:00 AM" in d2["reply"]
            assert "11:00 AM" in d2["reply"]
            assert "6:00 PM" in d2["reply"]
            print(f"[PASS] 2. Slot check returned open slots for {target_date}.")

            # 3) Booking creates appointment record and updates lead status to 'booked'
            r3 = client.post(
                "/api/simulate-chat",
                json={
                    "phone_number": "+919876543210",
                    "message": f"My name is Karthik, please book Teeth Cleaning on {target_date} at 11:00 AM",
                },
            )
            assert r3.status_code == 200, r3.text
            d3 = r3.json()
            assert "SC-" in d3["reply"], f"Expected booking ID in reply, got: {d3['reply']}"
            assert d3["lead"]["status"] == "booked"
            assert d3["lead"]["name"] == "Karthik"

            db = database.SessionLocal()
            try:
                appts = db.execute(select(Appointment)).scalars().all()
                assert len(appts) == 1
                assert appts[0].status == "confirmed"
                assert appts[0].appointment_date == target_date
                assert appts[0].time_slot == "11:00 AM"
                lead_row = db.execute(
                    select(Lead).where(Lead.phone_number == "+919876543210")
                ).scalar_one()
                assert lead_row.status == "booked"
                appt_id = appts[0].id
            finally:
                db.close()
            print("[PASS] 3. Booking created confirmed appointment in SQLite and marked lead 'booked'.")

            # 4) Trying to book the same date & slot again is cleanly rejected
            r4 = client.post(
                "/api/simulate-chat",
                json={
                    "phone_number": "+919876501234",
                    "message": f"Hi I am Priya, book General Consultation on {target_date} at 11:00 AM",
                },
            )
            assert r4.status_code == 200, r4.text
            d4 = r4.json()
            assert "already booked" in d4["reply"].lower()
            assert d4["lead"]["status"] != "booked"

            db = database.SessionLocal()
            try:
                confirmed_count = (
                    db.execute(
                        select(Appointment).where(
                            Appointment.appointment_date == target_date,
                            Appointment.time_slot == "11:00 AM",
                            Appointment.status == "confirmed",
                        )
                    )
                    .scalars()
                    .all()
                )
                assert len(confirmed_count) == 1, "Double-booking must not create a second confirmed row!"
            finally:
                db.close()
            print("[PASS] 4. Double-booking attempt for same date & 11:00 AM slot cleanly rejected.")

            # 5) Verify Twilio webhook returns valid TwiML XML
            r_tw = client.post(
                "/webhook/whatsapp",
                data={"From": "whatsapp:+919876599999", "Body": "What are your clinic hours?"},
            )
            assert r_tw.status_code == 200, r_tw.text
            assert "application/xml" in r_tw.headers["content-type"]
            root = ET.fromstring(r_tw.text)
            assert root.tag == "Response"
            msg_el = root.find("Message")
            assert msg_el is not None and "SparkCare" in (msg_el.text or "")
            print("[PASS] 5. POST /webhook/whatsapp returned valid TwiML XML.")

            # 6) Verify dashboard-data and appointment cancellation freeing the slot
            r_dash = client.get("/api/dashboard-data")
            assert r_dash.status_code == 200
            kpis = r_dash.json()["kpis"]
            assert kpis["confirmed_appointments"] == 1
            assert kpis["booked_leads"] == 1

            r_cancel = client.patch(f"/api/appointments/{appt_id}/cancel")
            assert r_cancel.status_code == 200, r_cancel.text
            assert r_cancel.json()["appointment"]["status"] == "cancelled"

            # Now Priya can book the freed 11:00 AM slot!
            r_rebook = client.post(
                "/api/simulate-chat",
                json={
                    "phone_number": "+919876501234",
                    "message": f"Hi I am Priya, book General Consultation on {target_date} at 11:00 AM",
                },
            )
            assert r_rebook.status_code == 200, r_rebook.text
            assert "Confirmed!" in r_rebook.json()["reply"]
            print("[PASS] 6. Cancellation freed 11:00 AM slot and allowed re-booking.")

            # 7) Verify save_or_update_lead, Sunday closure guard, and SQLite memory hydration
            from app.tools import check_available_slots as slots_tool, save_or_update_lead as lead_tool

            lead_res = json.loads(
                lead_tool.invoke(
                    {
                        "phone_number": "+919876588888",
                        "name": "Arjun",
                        "interested_service": "Teeth Whitening",
                        "notes": "Asked for weekend slot",
                    }
                )
            )
            assert lead_res["saved"] is True
            assert lead_res["lead"]["status"] == "qualified"

            sunday = local_today() + timedelta(days=(6 - local_today().weekday()) % 7 or 7)
            sunday_res = json.loads(slots_tool.invoke({"date": sunday.isoformat()}))
            assert sunday_res["is_open"] is False
            assert sunday_res["available_slots"] == []

            # Simulate server restart (reset MemorySaver) and verify SQLite history rehydrates
            agent_module.reset_agent()
            r_after_restart = client.post(
                "/api/simulate-chat",
                json={
                    "phone_number": "+919876543210",
                    "message": "Check available slots for tomorrow",
                },
            )
            assert r_after_restart.status_code == 200
            state = agent_module.get_agent().graph.get_state(
                {"configurable": {"thread_id": "+919876543210"}}
            )
            assert len(state.values.get("messages", [])) >= 4
            print("[PASS] 7. Lead qualification, Sunday guard, and SQLite history rehydration passed.")

            # 8) Verify phone normalization, wa.me link generation, and /api/send-whatsapp SQLite logging
            from unittest.mock import MagicMock, patch
            from app.config import Settings
            from app.whatsapp import build_wa_me_link, normalize_whatsapp_number

            assert normalize_whatsapp_number("9876543210") == "+919876543210"
            assert normalize_whatsapp_number("09876543210") == "+919876543210"
            assert normalize_whatsapp_number("whatsapp:+91 98765-43210") == "+919876543210"
            wa_url = build_wa_me_link("9876543210", "Vanakkam! SparkCare")
            assert wa_url == "https://wa.me/919876543210?text=Vanakkam%21%20SparkCare"

            unconfigured_settings = Settings(groq_api_key="gsk_test", twilio_account_sid="", twilio_auth_token="")
            with patch("app.main.get_settings", return_value=unconfigured_settings):
                # mode="link"
                r_link = client.post(
                    "/api/send-whatsapp",
                    json={"phone_number": "9876512345", "message": "Hello from SparkCare!", "mode": "link"},
                )
                assert r_link.status_code == 200, r_link.text
                d_link = r_link.json()
                assert d_link["status"] == "ready_link"
                assert d_link["wa_link"].startswith("https://wa.me/919876512345?text=")

                # mode="twilio" falls back cleanly to ready_link when Twilio creds are missing
                r_fallback = client.post(
                    "/api/send-whatsapp",
                    json={"phone_number": "9876512345", "message": "Fallback link test", "mode": "twilio"},
                )
                assert r_fallback.status_code == 200, r_fallback.text
                d_fb = r_fallback.json()
                assert d_fb["status"] == "ready_link"
                assert "Twilio not configured" in d_fb["note"]

            # Verify SQLite Message and Lead were persisted for +919876512345
            db = database.SessionLocal()
            try:
                logged_msgs = (
                    db.execute(
                        select(Message).where(
                            Message.phone_number == "+919876512345",
                            Message.role == "assistant",
                        )
                    )
                    .scalars()
                    .all()
                )
                assert len(logged_msgs) == 2
                lead_created = db.execute(
                    select(Lead).where(Lead.phone_number == "+919876512345")
                ).scalar_one_or_none()
                assert lead_created is not None
            finally:
                db.close()

            configured_settings = Settings(
                groq_api_key="gsk_test",
                twilio_account_sid="ACtest12345",
                twilio_auth_token="auth_secret_test",
                twilio_whatsapp_number="whatsapp:+14155238886",
            )
            mock_resp = MagicMock()
            mock_resp.status_code = 201
            mock_resp.json.return_value = {
                "sid": "SMtest999",
                "status": "queued",
                "from": "whatsapp:+14155238886",
                "to": "whatsapp:+919876512345",
            }
            with (
                patch("app.main.get_settings", return_value=configured_settings),
                patch("app.whatsapp.get_settings", return_value=configured_settings),
                patch("app.whatsapp.httpx.post", return_value=mock_resp) as mock_post,
            ):
                r_tw_send = client.post(
                    "/api/send-whatsapp",
                    json={"phone_number": "9876512345", "message": "Vanakkam! Slot confirmed.", "mode": "twilio"},
                )
                assert r_tw_send.status_code == 200, r_tw_send.text
                res_json = r_tw_send.json()
                assert res_json["status"] == "sent"
                assert res_json["sid"] == "SMtest999"
                assert res_json["wa_link"].startswith("https://wa.me/919876512345?text=")
                assert mock_post.called
            print("[PASS] 8. Phone normalization, wa.me links, /api/send-whatsapp & SQLite logging passed.")

            # 9) Verify /api/draft-message
            r_draft = client.post(
                "/api/draft-message",
                json={"phone_number": "9876543210", "purpose": "appointment_reminder", "notes": "Tanglish please"},
            )
            assert r_draft.status_code == 200, r_draft.text
            assert r_draft.json()["phone_number"] == "+919876543210"
            assert "SparkCare" in r_draft.json()["draft"]
            print("[PASS] 9. /api/draft-message generated clinic outreach draft.")

    finally:
        agent_module.set_llm_override(None)
        database.configure_database(original_url)
        temp_dir.cleanup()

    print("\nAll deterministic full-stack verification checks passed!")


def run_live_suite(base_url: str) -> None:
    """Verify live running uvicorn server + live Groq Llama 3.3 70B via /api/simulate-chat."""
    target_date = _next_business_date_iso()
    phone1 = "+919811111111"
    phone2 = "+919822222222"

    with httpx.Client(base_url=base_url, timeout=45.0) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200, r_health.text
        if not r_health.json().get("groq_configured"):
            raise RuntimeError(
                "Live server reports GROQ_API_KEY is not configured. Add it to .env first."
            )

        # 1) FAQ
        r1 = client.post(
            "/api/simulate-chat",
            json={"phone_number": phone1, "message": "Hi! What dental services and prices do you have?"},
        )
        assert r1.status_code == 200, r1.text
        print("[LIVE 1] FAQ Reply:", r1.json()["reply"])

        # 2) Slot check
        r2 = client.post(
            "/api/simulate-chat",
            json={"phone_number": phone1, "message": f"Check available slots for {target_date}"},
        )
        assert r2.status_code == 200, r2.text
        print("[LIVE 2] Slots Reply:", r2.json()["reply"])

        # 3) Booking
        r3 = client.post(
            "/api/simulate-chat",
            json={
                "phone_number": phone1,
                "message": f"My name is Karthik. Please book Teeth Cleaning for me on {target_date} at 11:00 AM.",
            },
        )
        assert r3.status_code == 200, r3.text
        d3 = r3.json()
        print("[LIVE 3] Booking Reply:", d3["reply"], "| Lead:", d3["lead"]["status"])
        assert d3["lead"]["status"] == "booked"

        # 4) Double booking rejection
        r4 = client.post(
            "/api/simulate-chat",
            json={
                "phone_number": phone2,
                "message": f"Hi I am Priya, please book General Consultation on {target_date} at 11:00 AM.",
            },
        )
        assert r4.status_code == 200, r4.text
        d4 = r4.json()
        print("[LIVE 4] Double-book Reply:", d4["reply"], "| Lead:", d4["lead"]["status"])
        assert d4["lead"]["status"] != "booked"

    print("\nAll LIVE Groq + Uvicorn verification checks passed!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify SparkCare WhatsApp AI Booking Bot flow")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Test against a live running server at --url using GROQ_API_KEY",
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000",
        help="Base URL for --live mode (default: http://127.0.0.1:8000)",
    )
    args = parser.parse_args()

    if args.live:
        run_live_suite(args.url)
    else:
        run_deterministic_suite()


if __name__ == "__main__":
    main()
