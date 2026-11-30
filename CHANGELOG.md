# Changelog / 更新日志

All notable changes to **Universal Multi-Bot Agent Space** are documented in this file.

---

## [v2.0.0] - 2026-11-30

### 🚀 Highlights / 核心升级

#### 1. Three-Layer Memory Architecture / 三层记忆架构重构 (`db.py`, `agent.py`, `app.py`)
- **Layer 1 — Pinned User Impressions (`user_impressions`)**:
  - Added `core_profile` (immutable core facts, never evicted) and `dynamic_impression` (auto-refreshed every 10 fact updates via `fact_counter`).
  - Added idempotent startup migration (`_backfill_core_profiles`) to migrate early/imported facts into `core_profile`.
- **Layer 2 — Vectorized Long-Term Memory & Semantic Merge (`user_facts`)**:
  - Added `embedding` (`BLOB`, 1024-dim float32 packed via stdlib `struct`) and OpenRouter `baai/bge-m3` embedding client (`get_embedding`) with graceful timeout fallback.
  - Added background embedding backfill (`backfill_missing_embeddings`) on startup with transient failure retry.
  - Tightened fact extraction prompt to filter out small talk, transient emotions, and jokes.
  - Implemented cosine similarity check (`>= 0.82`) on insert: semantically similar facts are merged and rewritten in place (`UPDATE`) instead of duplicating entries.
  - Replaced the hard 25-fact cap with hybrid retrieval (`retrieve_hybrid_facts`: top cosine-similar facts + newest facts, deduplicated by `id`).
- **Layer 3 — Rolling Mid-Term Summary & Sliding Window (`session_summaries`)**:
  - Added parallel rolling summary updates (`_update_rolling_session_summary`, 150–200 chars) for messages overflowing the 20-message sliding window.
  - Summaries older than **12 hours** automatically expire and clear without touching raw `chat_sessions` history.

#### 2. OpenRouter Provider Lock / 模型供应商锁定 (`config.py`, `agent.py`, `app.py`, `.env.example`)
- Added `OPENROUTER_PROVIDER` (default `relace`) and `OPENROUTER_ALLOW_FALLBACKS` (default `false`) to pin `z-ai/glm-5.3-flash` routing and prevent provider hopping.
- Exposed `provider_lock` status in `/health`.

#### 3. Non-Intrusive Time-Lapse Awareness / 无感时间流逝感知 (`agent.py`)
- Added per-persona `last_user_msg` gap calculation so agents naturally perceive elapsed time since the user's last message without polluting system prompts.

#### 4. Multi-Task Scheduling in Single Turn / 单轮多定时任务解析 (`agent.py`, `db.py`)
- Enhanced natural-language task parser to handle JSON arrays of multiple scheduled tasks in a single chat turn, with duplicate `daily` task merging.

---

## [v1.0.0] - 2026-11-28

- Initial open-source release of **Universal Multi-Bot Agent Space**.
- Multi-bot & multi-persona isolation (`persona_id` partitioning) for QQ Bot (Webhook/WebSocket), WeChat, Discord, and REST `/api/chat`.
- Two-layer memory (`chat_sessions` 10-round sliding window + `user_facts` distillation).
- 3-tier LLM fallback, native multimodal vision, autonomous scheduled tasks, keyless RSS web search, Edge-TTS / SiliconFlow TTS, and 4-tab Gradio admin UI.
