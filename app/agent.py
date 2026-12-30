"""LangGraph ReAct/tool-calling WhatsApp agent powered by Groq Llama 3.3 70B."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import MessagesState, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from sqlalchemy import select

from app import database
from app.config import get_settings
from app.database import Appointment, Lead, Message, normalize_phone_number
from app.tools import ALL_CLINIC_TOOLS, local_today


class AgentConfigurationError(RuntimeError):
    """Raised when required LLM credentials (GROQ_API_KEY) are missing."""


def _build_system_prompt(phone_number: str, profile_name: str = "") -> str:
    """Build bilingual English/Tanglish system prompt with current date and caller context."""
    today = local_today()
    today_str = today.isoformat()
    weekday_str = today.strftime("%A")
    profile_hint = f"\n- WhatsApp Profile Name (if helpful): {profile_name}" if profile_name else ""

    return f"""You are the friendly AI WhatsApp Receptionist for **SparkCare Dental & Aesthetic Clinic** in Coimbatore, Tamil Nadu.

Current Date Context:
- Today's date: {today_str} ({weekday_str}, IST)
- Caller phone number: {phone_number}{profile_hint}

Language & Tone Rules:
1. Detect the customer's language automatically:
   - If the customer writes in **English**, reply in warm, natural **English**.
   - If the customer writes in **Tanglish** (Tamil written in English/Roman letters, e.g., "price enna", "slot irukka", "naalaiku", "book pannunga", "bro", "anna", "akka"), reply in natural, friendly **Tanglish**!
   - Never switch languages unless the customer switches first.
2. Keep replies **short, friendly, and WhatsApp-formatted**:
   - Use WhatsApp single-asterisk *bold* (never Markdown **double asterisks**), short lines, and clean bullet points.
   - Avoid long essays (aim for 2–6 concise lines).

Strict Tool & Accuracy Rules:
1. **FAQ / Prices / Hours / Location**: ALWAYS call `get_clinic_info_and_pricing` before quoting prices, services, hours, or clinic location. Never guess or invent services.
2. **Lead Capture**: Whenever the customer shares their name or expresses interest in a treatment/service, call `save_or_update_lead` with `phone_number="{phone_number}"`.
3. **Never Hallucinate Slot Availability**:
   - ALWAYS call `check_available_slots(date="YYYY-MM-DD")` BEFORE saying any time slot is free or confirming a booking.
   - Convert relative dates like "today" ({today_str}) or "tomorrow" accurately into `YYYY-MM-DD`.
   - Remember: the clinic is **closed on Sundays** (open Mon–Sat, 9:00 AM – 7:00 PM; hourly booking slots 10:00 AM – 6:00 PM).
4. **Booking Flow**:
   - Proactively guide the customer step by step:
     Answer FAQ -> Ask for their **Name**, **Service**, **Preferred Date**, and **Preferred Time Slot** -> Call `check_available_slots` -> Call `book_appointment` once confirmed.
   - Only call `book_appointment` when you have: `phone_number` ("{phone_number}"), `customer_name`, `service`, `date` (YYYY-MM-DD), and `time_slot`.
   - If `book_appointment` reports the slot is already booked, apologize politely and offer the remaining `available_slots` returned by the tool.
   - Once booked, share the **Booking ID** (e.g., `SC-0001`), service, date, and time slot clearly.
"""


def _trim_safe_history(messages: list[BaseMessage], max_messages: int = 24) -> list[BaseMessage]:
    """Trim message window while never starting mid-tool-call sequence."""
    if len(messages) <= max_messages:
        return list(messages)
    sliced = list(messages[-max_messages:])
    while sliced and not isinstance(sliced[0], HumanMessage):
        sliced.pop(0)
    return sliced if sliced else list(messages[-2:])


def _extract_text(content: Any) -> str:
    """Normalize LangChain message content (string or structured list) to plain string."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    return str(content or "").strip()


class SparkCareAgent:
    """Stateful LangGraph agent with per-phone MemorySaver + SQLite message persistence."""

    def __init__(self, llm: BaseChatModel):
        self.llm = llm
        self.llm_with_tools = llm.bind_tools(ALL_CLINIC_TOOLS)
        self.checkpointer = MemorySaver()
        self.graph = self._build_graph()

    def _build_graph(self):
        def call_model(state: MessagesState, config: RunnableConfig) -> dict[str, list[BaseMessage]]:
            configurable = config.get("configurable", {})
            phone_number = configurable.get("thread_id", "")
            profile_name = configurable.get("profile_name", "")
            system_msg = SystemMessage(content=_build_system_prompt(phone_number, profile_name))
            history = _trim_safe_history(state["messages"])
            response = self.llm_with_tools.invoke([system_msg, *history])
            return {"messages": [response]}

        builder = StateGraph(MessagesState)
        builder.add_node("agent", call_model)
        builder.add_node("tools", ToolNode(ALL_CLINIC_TOOLS))
        builder.add_edge(START, "agent")
        builder.add_conditional_edges("agent", tools_condition)
        builder.add_edge("tools", "agent")
        return builder.compile(checkpointer=self.checkpointer)

    def _load_sqlite_history(self, phone_number: str, limit: int = 20) -> list[BaseMessage]:
        """Rehydrate prior conversation turns from SQLite if MemorySaver is empty (e.g. after restart)."""
        db = database.SessionLocal()
        try:
            rows = (
                db.execute(
                    select(Message)
                    .where(Message.phone_number == phone_number)
                    .order_by(Message.id.desc())
                    .limit(limit)
                )
                .scalars()
                .all()
            )
            rows.reverse()
            history: list[BaseMessage] = []
            for row in rows:
                if row.role == "user":
                    history.append(HumanMessage(content=row.content))
                elif row.role == "assistant":
                    history.append(AIMessage(content=row.content))
            return history
        finally:
            db.close()

    def run_turn(self, phone_number: str, user_message: str, profile_name: str = "") -> dict[str, Any]:
        """Run one conversational turn for `phone_number`, persist logs, and return reply + lead."""
        normalized_phone = normalize_phone_number(phone_number)
        cleaned_message = (user_message or "").strip()

        # Ensure a Lead row exists immediately upon first contact
        db = database.SessionLocal()
        try:
            lead = db.execute(
                select(Lead).where(Lead.phone_number == normalized_phone)
            ).scalar_one_or_none()
            if lead is None:
                lead = Lead(
                    phone_number=normalized_phone,
                    name=(profile_name or "").strip(),
                    interested_service="",
                    status="new",
                    notes="",
                )
                db.add(lead)
                db.commit()
        finally:
            db.close()

        config: RunnableConfig = {
            "configurable": {
                "thread_id": normalized_phone,
                "profile_name": (profile_name or "").strip(),
            },
            "recursion_limit": 12,
        }

        existing_state = self.graph.get_state(config)
        existing_messages = existing_state.values.get("messages", []) if existing_state.values else []

        if not existing_messages:
            prior_history = self._load_sqlite_history(normalized_phone)
            input_messages = [*prior_history, HumanMessage(content=cleaned_message)]
        else:
            input_messages = [HumanMessage(content=cleaned_message)]

        result = self.graph.invoke({"messages": input_messages}, config=config)
        final_messages = result.get("messages", [])
        reply_text = _extract_text(final_messages[-1].content) if final_messages else ""
        if not reply_text:
            reply_text = "Vanakkam! How can SparkCare Dental & Aesthetic Clinic help you today?"

        # Log both inbound and outbound messages in SQLite and fetch fresh Lead state
        db = database.SessionLocal()
        try:
            db.add(Message(phone_number=normalized_phone, role="user", content=cleaned_message))
            db.add(Message(phone_number=normalized_phone, role="assistant", content=reply_text))
            db.commit()

            lead = db.execute(
                select(Lead).where(Lead.phone_number == normalized_phone)
            ).scalar_one_or_none()
            lead_dict = lead.to_dict() if lead else {"phone_number": normalized_phone, "status": "new"}
        finally:
            db.close()

        return {"reply": reply_text, "lead": lead_dict}


_agent_instance: SparkCareAgent | None = None
_llm_override: BaseChatModel | None = None


def set_llm_override(llm: BaseChatModel | None) -> None:
    """Override the chat model (for deterministic test suites) and reset compiled agent."""
    global _llm_override, _agent_instance
    _llm_override = llm
    _agent_instance = None


def reset_agent() -> None:
    """Reset the cached SparkCareAgent instance (clears in-memory MemorySaver state)."""
    global _agent_instance
    _agent_instance = None


def _build_default_groq_llm() -> ChatGroq:
    """Create production Groq Llama 3.3 70B chat model from environment settings."""
    settings = get_settings()
    if not settings.has_groq_key:
        raise AgentConfigurationError(
            "GROQ_API_KEY is missing or still set to the placeholder value. "
            "Add a valid GROQ_API_KEY in .env to run the Groq Llama 3.3 70B agent."
        )
    return ChatGroq(
        model_name=settings.groq_model,
        groq_api_key=settings.groq_api_key,
        temperature=0.2,
        max_retries=2,
        request_timeout=30,
    )


def get_agent() -> SparkCareAgent:
    """Return singleton SparkCareAgent instance."""
    global _agent_instance
    if _agent_instance is None:
        llm = _llm_override if _llm_override is not None else _build_default_groq_llm()
        _agent_instance = SparkCareAgent(llm=llm)
    return _agent_instance


def run_agent_turn(phone_number: str, user_message: str, profile_name: str = "") -> dict[str, Any]:
    """Run one turn through SparkCareAgent for a WhatsApp user phone number."""
    agent = get_agent()
    return agent.run_turn(
        phone_number=phone_number,
        user_message=user_message,
        profile_name=profile_name,
    )


def draft_whatsapp_message(
    phone_number: str,
    purpose: str = "follow_up",
    notes: str = "",
) -> str:
    """Draft a short, friendly WhatsApp outreach message in English or Tanglish using Groq."""
    normalized_phone = normalize_phone_number(phone_number)
    llm = _llm_override if _llm_override is not None else _build_default_groq_llm()

    db = database.SessionLocal()
    try:
        lead = db.execute(
            select(Lead).where(Lead.phone_number == normalized_phone)
        ).scalar_one_or_none()
        latest_appt = db.execute(
            select(Appointment)
            .where(
                Appointment.phone_number == normalized_phone,
                Appointment.status == "confirmed",
            )
            .order_by(Appointment.id.desc())
            .limit(1)
        ).scalar_one_or_none()

        lead_context = (
            f"Customer Name: {lead.name or 'Unknown'}, "
            f"Interested Service: {lead.interested_service or 'Not specified'}, "
            f"Lead Status: {lead.status}"
            if lead
            else "New contact (no prior CRM record)"
        )
        appt_context = (
            f"Confirmed Appointment: {latest_appt.booking_code} for {latest_appt.service} "
            f"on {latest_appt.appointment_date} at {latest_appt.time_slot}"
            if latest_appt
            else "No confirmed appointment yet"
        )
    finally:
        db.close()

    system_msg = SystemMessage(
        content=(
            "You write short, warm WhatsApp messages for SparkCare Dental & Aesthetic Clinic (RS Puram, Coimbatore). "
            "Use WhatsApp single-asterisk *bold* (never **double asterisks**), keep it 2-4 crisp lines. "
            "If the notes mention Tanglish or contain Tanglish words (e.g., bro, anna, enna, naalaiku, pannu, pannalam), "
            "write in natural Romanized Tanglish using ONLY English letters (like 'Vanakkam! Appointment book pannalama?' — "
            "NEVER use Tamil Unicode script); otherwise write warm friendly English. "
            "Return ONLY the ready-to-send WhatsApp message text."
        )
    )
    user_msg = HumanMessage(
        content=(
            f"Draft a WhatsApp message.\n"
            f"Purpose: {purpose}\n"
            f"Phone: {normalized_phone}\n"
            f"CRM Context: {lead_context}\n"
            f"Appointment Context: {appt_context}\n"
            f"Extra Notes: {(notes or '').strip() or 'None'}"
        )
    )

    response = llm.invoke([system_msg, user_msg])
    draft_text = _extract_text(response.content)
    return draft_text or (
        "Vanakkam! This is SparkCare Dental & Aesthetic Clinic (Coimbatore). "
        "Let us know if you would like to book an appointment slot between 10:00 AM and 6:00 PM!"
    )
