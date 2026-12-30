# SparkCare Dental & Aesthetic Clinic — WhatsApp AI Lead & Appointment Booking Bot

A production-grade MVP for **SparkCare Dental & Aesthetic Clinic (Coimbatore)** that captures leads, answers FAQs in **English & Tanglish**, checks real-time slot availability in SQLite, prevents double-booking, and books appointments over **WhatsApp (Twilio Sandbox)** powered by **LangGraph** and **Groq (`llama-3.3-70b-versatile`)**.

---

## Architecture

```text
WhatsApp User ──► Twilio Sandbox ──► POST /webhook/whatsapp (TwiML XML) ──┐
                                                                          ├──► LangGraph Agent (Llama 3.3 70B)
Admin Browser ──► static/dashboard.html ──► POST /api/simulate-chat ──────┘         │
                       │                                                             ├──► get_clinic_info_and_pricing()
                       ├──► GET /api/dashboard-data (KPIs, Leads, Slots, Logs)       ├──► check_available_slots(date)
                       └──► PATCH /api/appointments/{id}/cancel                      ├──► save_or_update_lead(...)
                                                                                     └──► book_appointment(...)
                                                                                                 │
                                                                                                 ▼
                                                                                     SQLite (leads, appointments, messages)
```

### Project Structure

```text
whatsapp-ai-booking-bot/
├── app/
│   ├── __init__.py
│   ├── config.py        # Loads .env settings (GROQ_API_KEY, Twilio, SQLite URL)
│   ├── database.py      # SQLAlchemy models (Lead, Appointment, Message) & partial unique index
│   ├── tools.py         # Pydantic-validated LangChain tools for FAQ, slots, leads & booking
│   ├── agent.py         # LangGraph StateGraph + ToolNode + MemorySaver + SQLite history hydration
│   ├── whatsapp.py      # Parses Twilio form payload & builds TwiML XML responses
│   └── main.py          # FastAPI routes, static dashboard serving & error handling
├── static/
│   └── dashboard.html   # Live KPI Dashboard + CRM tables + interactive WhatsApp Chat Simulator
├── test_flow.py         # End-to-end verification suite (FAQ, slots, booking, double-booking guard)
├── .env.example
├── requirements.txt
├── render.yaml          # Free-tier Render deployment blueprint
└── README.md
```

---

## Local Setup (Windows 10 / PowerShell)

### 1. Create Virtual Environment & Install Dependencies

Using `uv` (recommended):
```powershell
uv venv .venv
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

Or using standard `venv`:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your **Groq API Key** (free tier at https://console.groq.com/keys):

```powershell
Copy-Item .env.example .env
```

Edit `.env`:
```env
GROQ_API_KEY=gsk_your_actual_groq_key
GROQ_MODEL=llama-3.3-70b-versatile
TWILIO_ACCOUNT_SID=ACxxxxxxxxxxxxxxxxxxxxxxxxxxxx
TWILIO_AUTH_TOKEN=your_twilio_auth_token
TWILIO_WHATSAPP_NUMBER=whatsapp:+14155238886
```

### 3. Run the Server

```powershell
uvicorn app.main:app --reload --port 8000
```

Open your browser at **http://127.0.0.1:8000** to view the live Admin Dashboard and test the full booking flow immediately in the **WhatsApp Chat Simulator** panel.

### 4. Run Automated Verification

```powershell
# Runs deterministic end-to-end verification of FAQ, slot check, booking & double-booking guard
python test_flow.py

# Or test against your live running server + live Groq API (requires GROQ_API_KEY in .env)
python test_flow.py --live
```

---

## Twilio WhatsApp Sandbox Setup

1. Log in to the [Twilio Console](https://console.twilio.com/) and open **Messaging → Try it out → Send a WhatsApp message**.
2. Join your sandbox from your phone by sending the shown `join <word>-<word>` code to `+1 415 523 8886`.
3. Expose your local server using **ngrok** (or deploy via `render.yaml`):
   ```powershell
   ngrok http 8000
   ```
4. In Twilio Console under **Sandbox Settings → When a message comes in**, set the webhook URL to:
   ```text
   https://<your-ngrok-or-render-domain>/webhook/whatsapp
   ```
   Method: **`HTTP POST`**.
5. Send a WhatsApp message like `"Hi, teeth cleaning price enna?"` or `"Book teeth whitening tomorrow at 2 PM"` — SparkCare AI replies instantly via TwiML XML!

---

## Free-Tier Deployment on Render

1. Push this repository to GitHub.
2. In Render, choose **New → Blueprint** and select this repository (`render.yaml` is preconfigured).
3. Add `GROQ_API_KEY` (and optional Twilio secrets) in Render's Environment Variables prompt.
4. Set Twilio's sandbox webhook to `https://<your-render-service>.onrender.com/webhook/whatsapp`.
