import os
import time
import datetime
from pathlib import Path

# Lock runtime timezone to Asia/Tokyo (UTC+9) container-wide
os.environ.setdefault("TZ", "Asia/Tokyo")
if hasattr(time, "tzset"):
    try:
        time.tzset()
    except Exception:
        pass

APP_TIMEZONE_OFFSET_HOURS = int(os.getenv("APP_TIMEZONE_OFFSET_HOURS", "9"))
APP_TIMEZONE_NAME = os.getenv("TZ", "Asia/Tokyo")
APP_TZ = datetime.timezone(datetime.timedelta(hours=APP_TIMEZONE_OFFSET_HOURS))


def get_local_now() -> datetime.datetime:
    """Return current datetime in the configured local timezone (default UTC+9 Tokyo)."""
    return datetime.datetime.now(APP_TZ)


def get_local_now_str() -> str:
    """Return current local timestamp string formatted as YYYY-MM-DD HH:MM:SS."""
    return get_local_now().strftime("%Y-%m-%d %H:%M:%S")

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
AUDIO_DIR = STATIC_DIR / "audio"
PROMPT_TEMPLATE_PATH = BASE_DIR / "prompt_template.txt"
PERSONAS_DIR = BASE_DIR / "personas"

# Hugging Face Space / Public Endpoint Info
SPACE_ID = os.getenv("SPACE_ID", "your-username/universal-agent-space")
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "https://your-space.hf.space")
HF_TOKEN = os.getenv("HF_TOKEN", "")

# Turso Cloud SQLite Database (fallback to local agent_memory.db if left blank)
TURSO_DB_URL = os.getenv("TURSO_DB_URL", "")
TURSO_AUTH_TOKEN = os.getenv("TURSO_AUTH_TOKEN", "")

# LLM Credentials
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
NVIDIA_BASE_URL = os.getenv(
    "NVIDIA_BASE_URL",
    "https://integrate.api.nvidia.com/v1"
)
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = os.getenv(
    "OPENROUTER_BASE_URL",
    "https://openrouter.ai/api/v1"
)

# OpenRouter Provider Routing Lock (Prevent provider jumping on GLM 5.3 Flash)
OPENROUTER_PROVIDER = os.getenv("OPENROUTER_PROVIDER", "relace")
OPENROUTER_ALLOW_FALLBACKS = os.getenv("OPENROUTER_ALLOW_FALLBACKS", "false").lower() in ("true", "1")

# Three-tier Fallback Models
# Tier 1: GLM 5.3 Flash via OpenRouter (Highest Priority - Ultra-fast & native multimodal)
TIER1_MODEL = os.getenv("TIER1_MODEL", "z-ai/glm-5.3-flash")
# Tier 2: DeepSeek V4.1 Flash via NVIDIA NIM (Backup)
TIER2_MODEL = os.getenv("TIER2_MODEL", "deepseek-ai/deepseek-v4.1-flash")
# Tier 3: GLM 5.3 Flash via OpenRouter (Disaster recovery)
TIER3_MODEL = os.getenv("TIER3_MODEL", "z-ai/glm-5.3-flash")

# Multimodal Vision Models (Auto-triggered when images are attached)
VISION_MODEL = os.getenv("VISION_MODEL", "z-ai/glm-5.3-flash")
VISION_FALLBACK_MODEL = os.getenv("VISION_FALLBACK_MODEL", "google/gemini-2.5-flash")

# Model Generation Parameters (User specified 1.1)
MODEL_TEMPERATURE = float(os.getenv("MODEL_TEMPERATURE", "1.1"))
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "4096"))

# Messaging & Bot Platforms (QQ Bot / WeChat / Discord)
QQ_APP_ID = os.getenv("QQ_APP_ID", "")
QQ_BOT_TOKEN = os.getenv("QQ_BOT_TOKEN", "")
QQ_BOT_SECRET = os.getenv("QQ_BOT_SECRET", "")
QQ_API_BASE = os.getenv("QQ_API_BASE", "https://api.sgroup.qq.com")
QQ_MODE = os.getenv("QQ_MODE", "webhook")

# Multi-Bot Account 2 (Companion / Second Persona) Credentials
QQ_BOT_2_APP_ID = os.getenv("QQ_BOT_2_APP_ID", "")
QQ_BOT_2_TOKEN = os.getenv("QQ_BOT_2_TOKEN", "")
QQ_BOT_2_SECRET = os.getenv("QQ_BOT_2_SECRET", "")

# Multi-Persona Registry (Add any number of isolated personas here)
PERSONAS = {
    "assistant": {
        "id": "assistant",
        "name": "Technical Assistant (技术助理)",
        "prompt_file": "assistant.txt",
        "default_voice": "zh-CN-XiaoxiaoNeural",
        "temperature": 0.8,
        "qq_app_id": QQ_APP_ID,
        "qq_bot_token": QQ_BOT_TOKEN,
        "qq_bot_secret": QQ_BOT_SECRET,
    },
    "companion": {
        "id": "companion",
        "name": "Daily Companion (日常伙伴)",
        "prompt_file": "companion.txt",
        "default_voice": "zh-CN-XiaoyiNeural",
        "temperature": 0.85,
        "qq_app_id": QQ_BOT_2_APP_ID,
        "qq_bot_token": QQ_BOT_2_TOKEN,
        "qq_bot_secret": QQ_BOT_2_SECRET,
    },
}

# Security & Access Control Configuration (Strictly injected via HF Space Secrets, never hardcoded)
WEB_USERNAME = os.getenv("WEB_USERNAME", "admin")
WEB_PASSWORD = os.getenv("WEB_PASSWORD", "")
API_SECRET_KEY = os.getenv("API_SECRET_KEY", "")

# Discord Bot Credentials & Switch
DISCORD_ENABLED = os.getenv("DISCORD_ENABLED", "false").lower() in ("true", "1")  # Disabled per user request
DISCORD_APP_ID = os.getenv("DISCORD_APP_ID", "")
DISCORD_PUBLIC_KEY = os.getenv("DISCORD_PUBLIC_KEY", "")
DISCORD_BOT_TOKEN = os.getenv("DISCORD_BOT_TOKEN", "")

# Autonomous Heartbeat & Scheduler Configuration (Runs every 30 minutes / 1800s)
HEARTBEAT_INTERVAL_SECONDS = int(os.getenv("HEARTBEAT_INTERVAL_SECONDS", "1800"))
SCHEDULER_INTERVAL_SECONDS = int(os.getenv("SCHEDULER_INTERVAL_SECONDS", "1800"))

# WeChat Webhook Verification Token (Default for WeChat Official Account / OpenClaw)
WECHAT_TOKEN = os.getenv("WECHAT_TOKEN", "universal_agent_token_2026")

# SiliconFlow (硅基流动) TTS Configuration
SILICONFLOW_API_KEY = os.getenv("SILICONFLOW_API_KEY", "")
SILICONFLOW_API_URL = os.getenv(
    "SILICONFLOW_API_URL",
    "https://api.siliconflow.cn/v1/audio/speech"
)
SILICONFLOW_TTS_MODEL = os.getenv(
    "SILICONFLOW_TTS_MODEL",
    "FunAudioLLM/CosyVoice2-0.5B"
)
SILICONFLOW_TTS_VOICE = os.getenv(
    "SILICONFLOW_TTS_VOICE",
    "FunAudioLLM/CosyVoice2-0.5B:alex"
)

# Edge-TTS Free Fallback Voice (used if SiliconFlow key is missing or fails)
EDGE_TTS_VOICE = os.getenv("EDGE_TTS_VOICE", "zh-CN-XiaoxiaoNeural")

# Memory & Sliding Window Configuration
MAX_SLIDING_WINDOW_ROUNDS = int(os.getenv("MAX_SLIDING_WINDOW_ROUNDS", "10"))  # 10 rounds = 20 messages
DEFAULT_MASTER_USER = os.getenv("DEFAULT_MASTER_USER", "owner")

# Default System Prompt
DEFAULT_SYSTEM_PROMPT = (
    "你是一名高效、严谨且富有洞察力的私人智能助手。\n"
    "请通过空一行（两个换行符）来自然划分不同的消息气泡，系统会将每段单独发送。\n"
    "当你感到强烈的情感共鸣或情绪波动时，请在回答的最末尾另起一行标记：[VOICE: true]，否则标记：[VOICE: false]。"
)

def get_system_prompt(persona_id: str = "assistant") -> str:
    """Reads persona-specific system prompt from personas/ directory."""
    p_info = PERSONAS.get(persona_id, PERSONAS["assistant"])
    prompt_file = PERSONAS_DIR / p_info.get("prompt_file", f"{persona_id}.txt")
    if prompt_file.exists():
        try:
            with open(prompt_file, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if content:
                    return content
        except Exception:
            pass
    if persona_id != "assistant":
        p_name = p_info.get("name", persona_id)
        return f"你是{p_name}。请严格基于属于你的独立记忆与历史会话与对方自然交流。"
    return DEFAULT_SYSTEM_PROMPT


def get_persona_by_app_id(app_id: str) -> str:
    """Find persona_id matching a QQ Bot app_id."""
    if not app_id:
        return "assistant"
    for pid, p_info in PERSONAS.items():
        if p_info.get("qq_app_id") and str(p_info.get("qq_app_id")).strip() == str(app_id).strip():
            return pid
    return "assistant"
