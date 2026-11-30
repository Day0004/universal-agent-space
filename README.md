# Universal Multi-Bot Agent Space

> **[English](./README.md)** | **[简体中文教程](./README_ZH.md)** | **[Changelog](./CHANGELOG.md)**

A lightweight, pure-CPU, multi-persona AI Agent hub built with **FastAPI + Gradio + Turso Cloud SQLite**.  
Run **multiple independent QQ Bots / Web / WeChat AI agents** inside a **single container**, with **strictly isolated short-term memory, long-term memory, and autonomous scheduled tasks**.

---

## Key Features

1. **True Multi-Bot & Multi-Persona Isolation (`persona_id` Partitioning)**
   - Bind multiple QQ Bot accounts (`AppID` + `AppSecret`) inside one container via dedicated routes (`/webhook/qq/assistant`, `/webhook/qq/companion`, etc.) or automatic `X-Bot-Appid` routing (`/webhook/qq`).
   - Every bot is completely isolated across all database tables (`chat_sessions`, `user_facts`, `scheduled_tasks`) using `persona_id`. Zero cross-talk between bots.
2. **Three-Layer Memory Architecture**
   - **Layer 1 (Pinned User Impressions)**: `user_impressions` stores an immutable `core_profile` (birthdays, core preferences, hard boundaries) and a `dynamic_impression` that automatically refreshes every 10 fact updates.
   - **Layer 2 (Vectorized Long-Term Memory + Semantic Merge)**: Uses `baai/bge-m3` (1024-dim float32 `BLOB` embeddings) for hybrid retrieval (top cosine-similar facts + newest facts) and automatically merges/overwrites semantically similar facts (`>= 0.82`) in place.
   - **Layer 3 (Rolling Mid-Term Summary + 20-Message Sliding Window)**: `session_summaries` maintains a 150–200 char rolling transition summary of overflow messages (auto-expiring after 12 hours), paired with a 10-round (20-message) chronological sliding window and non-intrusive time-lapse awareness.
3. **3-Tier LLM Fallback, Provider Lock & Native Multimodal Vision**
   - **Tier 1 (Primary)**: OpenRouter (`z-ai/glm-5.3-flash`, supports native text + vision, with configurable provider pinning via `OPENROUTER_PROVIDER` & `OPENROUTER_ALLOW_FALLBACKS`)
   - **Tier 2 (Backup)**: NVIDIA NIM (`deepseek-ai/deepseek-v4.1-flash`)
   - **Tier 3 (Recovery)**: OpenRouter fallback + optional Google Gemini Vision fallback
   - Per-persona `temperature` tuning + automatic `<think>...</think>` tag stripping.
4. **Autonomous Scheduled Tasks & Live Web Search Digest**
   - Bots understand natural language scheduling (*"Remind me tomorrow at 8:00 AM"*, *"Send me two check-ins every day"*, *"Search game updates daily at 6 PM"*, *"Cancel reminders"*).
   - Supports single tasks, JSON multi-task arrays, past-date anti-loop snapping, duplicate `daily` task merging, zero-key **Google News & Bing RSS** web search digests, and explicit timezone locking (default `Asia/Tokyo`, configurable via `TZ` / `APP_TIMEZONE_OFFSET_HOURS`).
5. **Low-Overhead Pure CPU Design (30-Min Cycles)**
   - Background heartbeat and task scheduler run on low-frequency 30-minute intervals (`1800s`) by default to minimize database calls and avoid cloud abuse flags.
   - Zero GPU inference required (uses remote LLM APIs). Includes a passive `@spaces.GPU` startup stub in `app.py` so it boots cleanly even on Hugging Face ZeroGPU containers without ever calling the GPU.
6. **4-Tab Gradio Admin & Operations Console**
   - Live Multimodal Chat & Diagnostics
   - Two-Layer Memory Inspector (Long-Term Facts & Sliding Window per persona)
   - Scheduled Tasks Manager (Create, Trigger Immediately, Delete)
   - System Health, TTS Test (`SiliconFlow` / free `Edge-TTS`), and Webhook Docs

---

## Project Structure

```text
├── app.py                 # FastAPI webhooks, scheduler/heartbeat loops, Gradio admin UI
├── agent.py               # 3-tier LLM fallback, vision routing, task JSON parser, fact extractor
├── config.py              # Persona registry, timezone lock, model & secret env bindings
├── db.py                  # Turso Cloud SQLite HTTP pipeline client + local SQLite fallback
├── qq_client.py           # Official QQ Bot OAuth2 client & Ed25519 OpCode 13 signer
├── search_tool.py         # Keyless web search (Google News RSS + Bing RSS)
├── tts.py                 # SiliconFlow TTS + free Edge-TTS fallback
├── discord_client.py      # Optional Discord Interactions webhook & gateway client
├── personas/
│   ├── assistant.txt      # Persona A prompt (Technical Assistant)
│   └── companion.txt      # Persona B prompt (Daily Companion)
├── .env.example           # Environment variables template
├── requirements.txt       # Python dependencies
├── README.md              # English documentation
└── README_ZH.md           # Chinese documentation
```

---

## Quickstart Deployment Guide

### Step 1: Prepare Turso Cloud SQLite (Free Tier)

1. Sign up at [Turso](https://turso.tech/) and create a database.
2. Obtain your **Database URL** (`libsql://<db-name>.turso.io`) and **Auth Token** (`turso db tokens create <db-name>`).
   *(If `TURSO_DB_URL` is omitted locally, `db.py` falls back automatically to a local `agent_memory.db` file.)*

### Step 2: Configure Environment Variables / Secrets

Copy `.env.example` to `.env` (for local runs) or add them in **Hugging Face Space -> Settings -> Variables and secrets** (never commit plaintext secrets to Git!):

| Variable | Required | Description |
| :--- | :---: | :--- |
| `WEB_USERNAME` / `WEB_PASSWORD` | Yes | Gradio Web Console login credentials |
| `API_SECRET_KEY` | Yes | Secret token for `X-Agent-Secret` header on `/api/*` endpoints |
| `OPENROUTER_API_KEY` | Yes | Primary LLM & Multimodal Vision API key |
| `TURSO_DB_URL` / `TURSO_AUTH_TOKEN` | Recommended | Persistent cloud SQLite memory & tasks storage |
| `PUBLIC_BASE_URL` | Recommended | Public HTTPS domain (e.g. `https://your-space.hf.space`) |
| `QQ_APP_ID` / `QQ_BOT_SECRET` | Bot 1 | QQ Bot AppID & AppSecret for `assistant` |
| `QQ_BOT_2_APP_ID` / `QQ_BOT_2_SECRET` | Bot 2 | QQ Bot AppID & AppSecret for `companion` |
| `TZ` / `APP_TIMEZONE_OFFSET_HOURS` | Optional | Timezone lock (defaults to `Asia/Tokyo` / `9`) |
| `HEARTBEAT_INTERVAL_SECONDS` | Optional | Keep-alive DB ping interval in seconds (default `1800`) |
| `SCHEDULER_INTERVAL_SECONDS` | Optional | Due task polling interval in seconds (default `1800`) |

### Step 3: Run Locally or Deploy to Hugging Face Spaces

#### Option A: Hugging Face Spaces (Gradio SDK)
1. Create a new Space selecting **Gradio** SDK.
2. Push this repository to your Space repo (`git push`).
3. Add all required secrets in Space **Settings -> Variables and secrets**.
4. Wait for stage `Running`. Test `GET https://<your-space>.hf.space/health`.

#### Option B: Local Run
```bash
pip install -r requirements.txt
# Set environment variables from .env.example
uvicorn app:app --host 0.0.0.0 --port 7860
```

### Step 4: Bind QQ Official Bot Webhooks

In the [QQ Open Platform Console](https://q.qq.com/):
1. Go to **Development Settings (开发设置) -> Event Subscription & Callback (事件订阅与回调)**.
2. Switch mode from `WebSocket` to **`Webhook`**.
3. Set the dedicated callback URL for each bot:
   - Bot 1 (`assistant`): `https://<your-domain>/webhook/qq/assistant`
   - Bot 2 (`companion`): `https://<your-domain>/webhook/qq/companion`
4. Under **Event Selection (接收事件配置)**, check **`C2C_MESSAGE_CREATE`** (private chat) and **`GROUP_AT_MESSAGE_CREATE`** (group `@` mentions), or select All Events, then click **Save**.
   > **Note on Sandbox vs Production**: Cloud platforms such as Hugging Face Spaces use dynamic outbound IPs. Tencent's Production API checks IP whitelists, whereas the **Sandbox Environment (`sandbox.api.sgroup.qq.com`)** works directly without IP whitelisting. Add your QQ account/group in **Sandbox Settings (沙箱配置)** for testing.

### Step 5: Add More Bots / Personas

1. Create `personas/custom_bot.txt` with your system prompt.
2. Add its `QQ_CUSTOM_APP_ID` and `QQ_CUSTOM_SECRET` to environment secrets.
3. Register `"custom_bot"` in the `PERSONAS` dictionary in `config.py`.
4. Gradio UI dropdowns and `/webhook/qq/custom_bot` work automatically!

---

## REST API Reference

Include header `X-Agent-Secret: <API_SECRET_KEY>` on protected endpoints:

- `GET /health` *(Public)* — Returns Turso latency, active timezone, local time, heartbeat & scheduler status.
- `POST /api/chat` — Send chat message (optionally with `image_urls` or `persona_id`):
  ```json
  {
    "message": "Remind me at 9:00 AM tomorrow to check emails.",
    "platform": "web",
    "user_id": "owner",
    "persona_id": "assistant"
  }
  ```
- `GET /api/facts?master_user_id=owner&persona_id=assistant` — Fetch distilled long-term facts for a persona.
- `POST /api/facts/extract?master_user_id=owner&persona_id=assistant` — Manually distill overflow messages.

---

## License

MIT License
