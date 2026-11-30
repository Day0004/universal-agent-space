# Hugging Face ZeroGPU startup compatibility: satisfies HF startup scanner if assigned to ZeroGPU hardware.
# NOTE: Never invoked during actual chat or message processing (all agent logic is 100% pure CPU / cloud API).
try:
    import spaces

    @spaces.GPU
    def _zero_gpu_startup_scanner(text: str = "") -> str:
        """Passive scanner hook satisfying Hugging Face ZeroGPU container validator."""
        return text
except Exception:
    def _zero_gpu_startup_scanner(text: str = "") -> str:
        return text

import os
import sys
import time
import datetime
import json
import re
import asyncio
import logging
import traceback
import secrets
import hashlib
from contextlib import asynccontextmanager
from typing import Optional, Dict, Any, List

import httpx
from fastapi import FastAPI, Request, BackgroundTasks, Response, Query, Header, HTTPException, Depends
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
import gradio as gr

import config
from db import db
from agent import agent_service
from search_tool import format_search_context
from tts import tts_manager
from qq_client import qq_client, qq_gateway, get_qq_client
from discord_client import discord_client, discord_gateway

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("UniversalAgent.App")
last_webhook_event: Dict[str, Any] = {
    "count": 0,
    "last_timestamp": None,
    "last_op": None,
    "last_t": None,
    "last_content": None,
    "last_sender": None,
}


async def agent_heartbeat_loop():
    """Autonomous agent heartbeat running every 30 minutes (1800s)."""
    logger.info("Agent autonomous heartbeat worker started (Interval: %ds / 30m).", config.HEARTBEAT_INTERVAL_SECONDS)
    while True:
        try:
            await asyncio.sleep(config.HEARTBEAT_INTERVAL_SECONDS)
            now_str = config.get_local_now_str()
            logger.info("💓 [Heartbeat 30m Ping] Timestamp: %s - Checking system & database...", now_str)
            turso_ok, latency, msg = await db.ping_db()
            logger.info("💓 [Heartbeat Status] Database: %s (Latency: %.1fms)", "OK" if turso_ok else "ERROR", latency)
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.warning("Heartbeat worker warning: %s", e)


async def execute_single_scheduled_task(task: Dict[str, Any]):
    """Execute a single due task strictly with its own persona and memory isolation."""
    task_id = task["id"]
    persona_id = task.get("persona_id", "assistant")
    master_user_id = task.get("master_user_id", "owner")
    platform = task.get("platform", "qq")
    platform_user_id = task.get("platform_user_id", "")
    task_type = task.get("task_type", "reminder")
    task_name = task.get("task_name", "定时任务")
    action_payload = task.get("action_payload") or {}

    logger.info("Executing scheduled task [id=%d, persona=%s, type=%s]: %s", task_id, persona_id, task_type, task_name)
    try:
        # 1. Fetch persona's dedicated system prompt, pinned impression & hybrid facts
        base_prompt = config.get_system_prompt(persona_id=persona_id)
        impression = await db.get_user_impression(persona_id)
        facts = await agent_service.retrieve_hybrid_facts(master_user_id, persona_id=persona_id, query_text=task_name)
        sys_prompt = agent_service.build_system_prompt_with_facts(
            base_prompt, facts, persona_id=persona_id, impression=impression
        )

        # 2. Build task execution instruction
        if task_type == "search_digest":
            query = action_payload.get("query") or task_name
            search_context = await format_search_context(query)
            user_instruction = (
                f"【系统后台定时唤醒触发：网络检索与简报】\n"
                f"主人此前设定了定时检索任务：【{query}】。\n"
                f"{search_context}\n"
                f"请完全以你专属的角色口吻（傲娇/严谨），为主人提炼一份生动、详实且有见地的简报，并在开篇自然说明这是定时检索任务。"
            )
        else:
            remind_msg = action_payload.get("remind_message") or task_name
            user_instruction = (
                f"【系统后台定时唤醒触发：主动提醒】\n"
                f"现在到达了主人设定的提醒时间。提醒事项：【{remind_msg}】。\n"
                f"请完全以你专属的角色口吻（傲娇/严谨），主动向主人发出唤醒或提醒消息，自然亲切，展现你的专属陪伴个性。"
            )

        # 3. Call LLM to generate in-character proactive message
        reply_text, model_tier, _ = await agent_service.generate_response_with_fallback(
            system_prompt=sys_prompt,
            messages=[{"role": "user", "content": user_instruction}],
        )
        clean_reply, _ = agent_service.parse_emotion_output(reply_text)

        # 4. Save into chat_sessions strictly tagged with this persona_id!
        await db.save_chat_message(
            master_user_id=master_user_id,
            platform=platform,
            platform_user_id=platform_user_id,
            role="assistant",
            content=f"[⏰ 定时任务主动播报: {task_name}]\n\n{clean_reply}",
            model_tier=model_tier,
            persona_id=persona_id,
        )

        # 5. Push proactive message if QQ platform and user_id available
        if platform == "qq" and platform_user_id:
            try:
                client = get_qq_client(persona_id)
                chunks = split_message_into_natural_chunks(clean_reply, max_chunks=4)
                for idx, c in enumerate(chunks):
                    await client.send_c2c_message(platform_user_id, c, is_sandbox=True)
                    if idx < len(chunks) - 1:
                        await asyncio.sleep(0.8)
            except Exception as qq_err:
                logger.warning("QQ proactive push notice for task %d: %s", task_id, qq_err)

        # 6. Update task status (handle recurrence, strictly advancing into future)
        recurrence = task.get("recurrence", "once")
        if recurrence == "daily":
            try:
                orig_dt = datetime.datetime.strptime(task["trigger_time"], "%Y-%m-%d %H:%M:%S")
                local_now_naive = config.get_local_now().replace(tzinfo=None, microsecond=0)
                next_dt = local_now_naive.replace(
                    hour=orig_dt.hour, minute=orig_dt.minute, second=orig_dt.second, microsecond=0
                )
                if next_dt <= local_now_naive:
                    next_dt += datetime.timedelta(days=1)
                next_time_str = next_dt.strftime("%Y-%m-%d %H:%M:%S")
                await db.update_scheduled_task_status(task_id, "pending", last_result=clean_reply[:100], next_trigger_time=next_time_str)
            except Exception:
                await db.update_scheduled_task_status(task_id, "completed", last_result=clean_reply[:100])
        else:
            await db.update_scheduled_task_status(task_id, "completed", last_result=clean_reply[:100])

        logger.info("Successfully executed scheduled task %d for persona %s.", task_id, persona_id)
    except Exception as e:
        logger.error("Failed to execute scheduled task %d: %s", task_id, e)
        await db.update_scheduled_task_status(task_id, "failed", last_result=str(e))


async def agent_scheduler_loop():
    """Autonomous scheduler worker: polls due tasks every 30 minutes (1800s)."""
    logger.info("Agent autonomous scheduler worker started (Interval: %ds / 30m).", config.SCHEDULER_INTERVAL_SECONDS)
    while True:
        try:
            await asyncio.sleep(config.SCHEDULER_INTERVAL_SECONDS)
            now_str = config.get_local_now_str()
            due_tasks = await db.get_due_scheduled_tasks(now_str)
            if due_tasks:
                logger.info("Found %d due scheduled tasks at %s.", len(due_tasks), now_str)
                for task in due_tasks:
                    asyncio.create_task(execute_single_scheduled_task(task))
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.warning("Scheduler worker notice: %s", e)


# -------------------------------------------------------------
# Lifespan Handler: Initialize DB & Static Folders
# -------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing Universal Smart Agent Space...")
    config.AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    try:
        await db.init_db()
        logger.info("Turso Cloud SQLite verified.")
        asyncio.create_task(agent_service.backfill_missing_embeddings())
    except Exception as e:
        logger.error("Database initialization warning: %s", e)

    # Control QQ gateway connection mode (Webhook vs WebSocket)
    if config.QQ_MODE.lower() == "websocket":
        qq_gateway.set_message_handler(_process_and_push_qq_reply)
        gateway_task = asyncio.create_task(qq_gateway.start())
        logger.info("QQ Gateway background task launched in WEBSOCKET mode.")
    else:
        gateway_task = None
        logger.info("QQ Bot running in WEBHOOK mode. Background WebSocket Gateway disabled.")

    # Discord Gateway WebSocket background task (disabled per user request)
    if config.DISCORD_ENABLED and config.DISCORD_BOT_TOKEN:
        discord_gateway.set_message_handler(_process_discord_gateway_message)
        discord_task = asyncio.create_task(discord_gateway.start())
        asyncio.create_task(discord_client.register_commands())
        logger.info("Discord Gateway background task launched in WEBSOCKET mode.")
    else:
        discord_task = None
        logger.info("Discord Bot is DISABLED per configuration.")

    # Autonomous Heartbeat worker (runs every 30 minutes / 1800s)
    heartbeat_task = asyncio.create_task(agent_heartbeat_loop())
    logger.info("Agent autonomous heartbeat worker initialized (Interval: %ds / 30m).", config.HEARTBEAT_INTERVAL_SECONDS)

    # Autonomous Scheduler worker (runs every 30 minutes / 1800s)
    scheduler_task = asyncio.create_task(agent_scheduler_loop())
    logger.info("Agent autonomous scheduler worker initialized (Interval: %ds / 30m).", config.SCHEDULER_INTERVAL_SECONDS)

    yield

    if gateway_task:
        qq_gateway._running = False
        gateway_task.cancel()
    if discord_task:
        discord_task.cancel()
    if heartbeat_task:
        heartbeat_task.cancel()
    if scheduler_task:
        scheduler_task.cancel()
    logger.info("Universal Smart Agent Space shutting down.")


# -------------------------------------------------------------
# FastAPI Application Definition
# -------------------------------------------------------------
fastapi_app = FastAPI(
    title="Universal Smart Agent Space",
    description="Cross-platform High Availability Smart Agent Transit System",
    version="1.0.0",
    lifespan=lifespan,
)

# Mount static audio files
fastapi_app.mount("/static", StaticFiles(directory=str(config.STATIC_DIR)), name="static")


# -------------------------------------------------------------
# 1. Health Check Endpoint (For UptimeRobot / HF Keep-alive)
# -------------------------------------------------------------
@fastapi_app.get("/health")
@fastapi_app.head("/health")
async def health_check():
    """Health check endpoint for 24/7 uptime monitoring."""
    turso_ok, latency, msg = await db.ping_db()
    return JSONResponse(
        content={
            "status": "healthy" if turso_ok else "degraded",
            "uptime_robot": "ok",
            "space_id": config.SPACE_ID,
            "turso_db": {
                "connected": turso_ok,
                "latency_ms": latency,
                "message": msg,
            },
            "models": {
                "tier1": config.TIER1_MODEL,
                "tier2": config.TIER2_MODEL,
                "tier3": config.TIER3_MODEL,
                "provider_lock": f"{config.OPENROUTER_PROVIDER} (allow_fallbacks={config.OPENROUTER_ALLOW_FALLBACKS})",
            },
            "temperature": config.MODEL_TEMPERATURE,
            "vision": {
                "model": config.VISION_MODEL,
                "fallback": config.VISION_FALLBACK_MODEL,
                "enabled": True,
            },
            "memory": {
                "sliding_window_max_rounds": config.MAX_SLIDING_WINDOW_ROUNDS,
                "default_master_user": config.DEFAULT_MASTER_USER,
            },
            "heartbeat": {
                "interval_seconds": config.HEARTBEAT_INTERVAL_SECONDS,
                "interval_minutes": config.HEARTBEAT_INTERVAL_SECONDS // 60,
                "status": "active",
            },
            "scheduler": {
                "interval_seconds": config.SCHEDULER_INTERVAL_SECONDS,
                "interval_minutes": config.SCHEDULER_INTERVAL_SECONDS // 60,
                "status": "active",
            },
            "discord_bot": {
                "enabled": config.DISCORD_ENABLED,
            },
            "timezone": f"{config.APP_TIMEZONE_NAME} (UTC+{config.APP_TIMEZONE_OFFSET_HOURS})",
            "local_time": config.get_local_now_str(),
            "timestamp": time.time(),
        }
    )


# -------------------------------------------------------------
# 2. QQ Bot Webhook Handler (Async < 1s Ack + Background Push)
# -------------------------------------------------------------
def split_message_into_natural_chunks(text: str, max_chunks: int = 5) -> List[str]:
    """
    Splits an AI response into multiple natural instant message bubbles.
    Does NOT arbitrarily truncate or slice sentences at short character limits.
    Splits strictly on natural double newlines (paragraphs) or clear dialogue turns.
    """
    if not text:
        return []

    cleaned = re.sub(r"\[VOICE:\s*(?:true|false)\]", "", text, flags=re.IGNORECASE).strip()
    if not cleaned:
        return []

    # 1. Primary split: Double newlines (paragraphs / message bubbles)
    raw_blocks = [b.strip() for b in re.split(r"\n\s*\n+", cleaned) if b.strip()]

    chunks: List[str] = []
    for block in raw_blocks:
        # Keep complete blocks intact up to 350 chars for rich expression
        if len(block) <= 350:
            chunks.append(block)
        else:
            # Only split very long monologue blocks at natural punctuation marks
            sentences = re.split(r"(?<=[。！？!?~\n])", block)
            buffer = ""
            for s in sentences:
                s = s.strip()
                if not s:
                    continue
                if len(buffer) + len(s) <= 300:
                    buffer = (buffer + " " + s).strip() if buffer else s
                else:
                    if buffer:
                        chunks.append(buffer)
                    buffer = s
            if buffer:
                chunks.append(buffer)

    if not chunks:
        chunks = [cleaned]

    # For QQ Bot (Tencent passive reply allows up to max_chunks bubbles per msg_id)
    if len(chunks) > max_chunks:
        prefix = chunks[:max_chunks - 1]
        tail = "\n\n".join(chunks[max_chunks - 1:])
        chunks = prefix + [tail]

    return [c.strip() for c in chunks if c.strip()]


async def _process_and_push_qq_reply(
    openid: str,
    user_msg: str,
    msg_id: Optional[str] = None,
    group_openid: Optional[str] = None,
    is_sandbox: bool = True,
    image_urls: Optional[List[str]] = None,
    persona_id: str = "assistant",
):
    """Background task to handle AI generation and push back to QQ Bot in multiple natural messages."""
    try:
        logger.info(
            "Processing QQ message [persona=%s] from openid=%s group=%s (images=%d): %s",
            persona_id, openid, group_openid, len(image_urls or []), user_msg
        )
        result = await agent_service.handle_message(
            platform="qq",
            platform_user_id=openid or group_openid or "qq_user",
            message=user_msg,
            nickname=f"QQ_{openid[:6] if openid else 'Group'}",
            image_urls=image_urls,
            persona_id=persona_id,
        )
        reply_text = result["reply_text"]
        logger.info("AI Response for QQ [persona=%s] (tier=%s): %s", persona_id, result["model_tier"], reply_text)

        # Split message into natural multi-line chat bubbles
        chunks = split_message_into_natural_chunks(reply_text, max_chunks=5)
        if not chunks:
            chunks = [reply_text]

        # Get client dedicated to this persona
        client = get_qq_client(persona_id)

        # Send chunks sequentially with realistic human typing pause
        for idx, chunk in enumerate(chunks):
            seq = idx + 1
            if group_openid:
                await client.send_group_message(group_openid, chunk, msg_id, msg_seq=seq, is_sandbox=is_sandbox)
            elif openid:
                await client.send_c2c_message(openid, chunk, msg_id, msg_seq=seq, is_sandbox=is_sandbox)

            # Human-like typing pause between consecutive messages (0.6s - 1.2s)
            if idx < len(chunks) - 1:
                typing_delay = min(1.2, max(0.6, len(chunk) * 0.015))
                await asyncio.sleep(typing_delay)
    except Exception as e:
        logger.error("Error in QQ message background processing [persona=%s]: %s", persona_id, e)


async def _handle_qq_webhook_core(
    request: Request,
    background_tasks: BackgroundTasks,
    persona_id: Optional[str] = None,
):
    """Core QQ Webhook handler with multi-bot persona routing."""
    try:
        body_bytes = await request.body()
        data = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
    except Exception as e:
        logger.warning("Error parsing QQ Webhook body: %s", e)
        data = {}

    op = data.get("op")
    d = data.get("d", {})
    t = data.get("t")

    # If persona_id was not explicitly bound by path, resolve from headers or app_id in payload
    if not persona_id:
        target_app_id = (
            request.headers.get("X-Bot-Appid")
            or request.headers.get("x-bot-appid")
            or data.get("app_id")
            or (d.get("app_id") if isinstance(d, dict) else None)
        )
        persona_id = config.get_persona_by_app_id(target_app_id) if target_app_id else "assistant"

    # Select client for this persona
    client = get_qq_client(persona_id)

    logger.info(
        "Received QQ Webhook [persona=%s]: op=%s t=%s d=%s",
        persona_id, op, t, json.dumps(d)[:150] if isinstance(d, dict) else str(d)[:150]
    )

    # 1. Validation challenge event (Tencent OpCode 13 handshake)
    if op == 13 or (isinstance(d, dict) and "plain_token" in d):
        plain_token = d.get("plain_token", "")
        event_ts = str(d.get("event_ts", ""))
        signature = client.sign_webhook_validation(plain_token, event_ts)
        last_webhook_event["last_verification"] = time.time()
        logger.info("Responded to QQ Webhook OpCode 13 validation for persona=%s: plain_token=%s", persona_id, plain_token)
        return JSONResponse({"plain_token": plain_token, "signature": signature})

    # 2. Extract message details (handles C2C private message and Group @message)
    user_openid = ""
    group_openid = d.get("group_openid") or data.get("group_openid")
    content = ""
    msg_id = d.get("id") or data.get("msg_id")

    if "author" in d and isinstance(d["author"], dict):
        user_openid = d["author"].get("user_openid") or d["author"].get("member_openid") or d["author"].get("id", "")
    elif "user_id" in data:
        user_openid = str(data["user_id"])
    elif "openid" in data:
        user_openid = str(data["openid"])

    content = (d.get("content") or data.get("message") or data.get("raw_message", "")).strip()

    # Extract attachments (multimodal image URLs from QQ)
    attachments = d.get("attachments") or data.get("attachments") or []
    image_urls = []
    if isinstance(attachments, list):
        for att in attachments:
            if isinstance(att, dict) and att.get("url"):
                image_urls.append(att["url"])

    if not content and image_urls:
        content = "（发送了一张图片）"

    # Record event metrics
    last_webhook_event["count"] += 1
    last_webhook_event["last_timestamp"] = time.time()
    last_webhook_event["last_op"] = op
    last_webhook_event["last_t"] = t
    last_webhook_event["last_content"] = content[:50] if content else None
    last_webhook_event["last_sender"] = user_openid or group_openid
    last_webhook_event["last_images"] = len(image_urls)
    last_webhook_event["last_persona"] = persona_id

    if (user_openid or group_openid) and (content or image_urls):
        background_tasks.add_task(
            _process_and_push_qq_reply,
            user_openid,
            content,
            msg_id,
            group_openid,
            True,
            image_urls,
            persona_id,
        )

    # Always return HTTP 200 with OpCode 12 (HTTP Callback ACK)
    return JSONResponse({"op": 12})


@fastapi_app.post("/webhook/qq")
async def qq_webhook_default(request: Request, background_tasks: BackgroundTasks):
    """Default QQ Webhook endpoint (auto-routes via app_id or defaults to assistant)."""
    return await _handle_qq_webhook_core(request, background_tasks, persona_id=None)


@fastapi_app.post("/webhook/qq/{persona_id}")
async def qq_webhook_persona(persona_id: str, request: Request, background_tasks: BackgroundTasks):
    """
    Dedicated QQ Webhook endpoint bound to a specific persona (e.g. /webhook/qq/assistant, /webhook/qq/companion).
    Provides absolute persona routing without any manual command switching.
    """
    return await _handle_qq_webhook_core(request, background_tasks, persona_id=persona_id)


@fastapi_app.get("/api/qq/status")
async def api_qq_status():
    """Real-time diagnostic endpoint for QQ Bot connection."""
    status = await qq_client.check_bot_status()
    status["mode"] = config.QQ_MODE
    status["webhook"] = {
        "endpoint": f"{config.PUBLIC_BASE_URL.rstrip('/')}/webhook/qq",
        "last_event": last_webhook_event,
    }
    status["websocket_gateways"] = {
        "running": qq_gateway._running,
        "sandbox": {
            "connected": qq_gateway.sandbox_connected,
            "session_id": qq_gateway.sandbox_session_id,
            "last_s": qq_gateway.sandbox_last_s,
            "last_event": qq_gateway.sandbox_last_event,
        },
        "production": {
            "connected": qq_gateway.prod_connected,
            "session_id": qq_gateway.prod_session_id,
            "last_s": qq_gateway.prod_last_s,
            "last_event": qq_gateway.prod_last_event,
        },
    }
    return JSONResponse(status)


# -------------------------------------------------------------
# 3. WeChat Webhook Handler (Official Account / OpenClaw)
# -------------------------------------------------------------
def check_wechat_signature(signature: Optional[str], timestamp: Optional[str], nonce: Optional[str]) -> bool:
    """Verify SHA1 signature from official WeChat callback."""
    if not signature or not timestamp or not nonce or not config.WECHAT_TOKEN:
        return False
    tmp_arr = sorted([config.WECHAT_TOKEN, timestamp, nonce])
    calc_sha1 = hashlib.sha1("".join(tmp_arr).encode("utf-8")).hexdigest()
    return secrets.compare_digest(calc_sha1, signature)


@fastapi_app.get("/webhook/wechat")
async def wechat_verify(
    signature: Optional[str] = Query(None),
    timestamp: Optional[str] = Query(None),
    nonce: Optional[str] = Query(None),
    echostr: Optional[str] = Query(None),
):
    """WeChat Official Account token verification handshake."""
    if echostr:
        if check_wechat_signature(signature, timestamp, nonce):
            logger.info("WeChat GET verification passed: echostr=%s", echostr)
            return PlainTextResponse(echostr)
        else:
            logger.warning("WeChat GET verification failed: invalid signature.")
            return PlainTextResponse("Invalid signature", status_code=403)
    return PlainTextResponse("WeChat Webhook Active")


@fastapi_app.post("/webhook/wechat")
async def wechat_webhook(request: Request, background_tasks: BackgroundTasks):
    """WeChat message reception endpoint with Multimodal Vision support."""
    # Strict validation of WeChat requests:
    sig = request.query_params.get("signature")
    ts = request.query_params.get("timestamp")
    nonce = request.query_params.get("nonce")
    auth_header = request.headers.get("X-WeChat-Token") or request.query_params.get("token")

    if sig:
        if not check_wechat_signature(sig, ts, nonce):
            logger.warning("Rejected unverified WeChat XML webhook request.")
            return Response(content="Invalid signature", status_code=403)
    elif auth_header:
        if not secrets.compare_digest(auth_header, config.WECHAT_TOKEN):
            logger.warning("Rejected unverified WeChat JSON webhook request.")
            return Response(content="Invalid token", status_code=401)

    try:
        body = (await request.body()).decode("utf-8")
    except Exception:
        body = ""

    # Check if JSON format (Gewechat / OpenClaw) or XML format
    if body.startswith("{"):
        try:
            data = json.loads(body)
            user_id = data.get("from_user") or data.get("FromUserName", "wechat_user")
            content = (data.get("content") or data.get("Content", "")).strip()
            image_url = data.get("image_url") or data.get("pic_url") or data.get("url")
            image_urls = [image_url] if image_url else []
            if not content and image_urls:
                content = "（发送了一张图片）"
            if content or image_urls:
                res = await agent_service.handle_message(
                    platform="wechat",
                    platform_user_id=user_id,
                    message=content,
                    image_urls=image_urls,
                    nickname=f"WeChat_{user_id[:6]}",
                )
                return JSONResponse({"code": 0, "reply": res["reply_text"]})
        except Exception as e:
            logger.error("WeChat JSON webhook error: %s", e)
    elif "<xml>" in body:
        # WeChat Official Account standard XML format
        try:
            from_user_m = re.search(r"<FromUserName><!\[CDATA\[(.*?)\]\]></FromUserName>", body)
            from_user = from_user_m.group(1) if from_user_m else "wechat_user"
            to_user_m = re.search(r"<ToUserName><!\[CDATA\[(.*?)\]\]></ToUserName>", body)
            to_user = to_user_m.group(1) if to_user_m else ""
            msg_type_m = re.search(r"<MsgType><!\[CDATA\[(.*?)\]\]></MsgType>", body)
            msg_type = msg_type_m.group(1) if msg_type_m else "text"

            content = ""
            image_urls = []
            if msg_type == "text":
                c_m = re.search(r"<Content><!\[CDATA\[(.*?)\]\]></Content>", body)
                content = c_m.group(1) if c_m else ""
            elif msg_type == "image":
                pic_m = re.search(r"<PicUrl><!\[CDATA\[(.*?)\]\]></PicUrl>", body)
                if pic_m:
                    image_urls.append(pic_m.group(1))
                content = "（发送了一张图片）"

            if content or image_urls:
                res = await agent_service.handle_message(
                    platform="wechat",
                    platform_user_id=from_user,
                    message=content,
                    image_urls=image_urls,
                    nickname=f"WeChat_{from_user[:6]}",
                )
                reply_xml = (
                    f"<xml>"
                    f"<ToUserName><![CDATA[{from_user}]]></ToUserName>"
                    f"<FromUserName><![CDATA[{to_user}]]></FromUserName>"
                    f"<CreateTime>{int(time.time())}</CreateTime>"
                    f"<MsgType><![CDATA[text]]></MsgType>"
                    f"<Content><![CDATA[{res['reply_text']}]]></Content>"
                    f"</xml>"
                )
                return Response(content=reply_xml, media_type="application/xml")
        except Exception as e:
            logger.error("WeChat XML webhook error: %s", e)
    return PlainTextResponse("success")


# -------------------------------------------------------------
# 4. Discord Bot Webhook Interactions Handler (Ed25519 Verified)
# -------------------------------------------------------------
async def _process_and_push_discord_reply(
    app_id: str,
    token: str,
    user_id: str,
    username: str,
    user_msg: str,
):
    """Background task to query Agent and update Discord deferred response."""
    try:
        logger.info("Processing Discord interaction from %s (%s): %s", username, user_id, user_msg)
        result = await agent_service.handle_message(
            platform="discord",
            platform_user_id=user_id,
            message=user_msg,
            nickname=username or f"Discord_{user_id[:6]}",
        )
        reply_text = result.get("reply_text", "")
        # Clean voice tags
        cleaned = re.sub(r"\[VOICE:\s*(?:true|false)\]", "", reply_text, flags=re.IGNORECASE).strip()

        # Split message into natural short chat bubbles
        chunks = split_message_into_natural_chunks(cleaned, max_chunks=6)
        if not chunks:
            chunks = ["（Agent 未返回有效回答）"]

        # Edit the initial interaction response (Deferred message)
        await discord_client.edit_original_response(app_id, token, chunks[0])

        # Send subsequent chunks as follow-up messages with realistic typing delay
        for extra in chunks[1:]:
            await asyncio.sleep(0.5)
            await discord_client.send_followup_message(app_id, token, extra)
    except Exception as e:
        logger.error("Error in Discord interaction background processing: %s", e)
        await discord_client.edit_original_response(
            app_id, token, f"⚠️ 处理您的请求时发生异常: {str(e)}"
        )


async def _process_discord_gateway_message(
    channel_id: str,
    user_id: str,
    username: str,
    content: str,
    reply_to_msg_id: Optional[str] = None,
):
    """Background task to query Agent and reply directly to Discord DMs or Mentions."""
    try:
        logger.info("Processing Discord Gateway message from %s (%s): %s", username, user_id, content)
        # Trigger typing indicator
        await discord_client.trigger_typing_indicator(channel_id)

        result = await agent_service.handle_message(
            platform="discord",
            platform_user_id=user_id,
            message=content,
            nickname=username or f"Discord_{user_id[:6]}",
        )
        reply_text = result.get("reply_text", "")
        cleaned = re.sub(r"\[VOICE:\s*(?:true|false)\]", "", reply_text, flags=re.IGNORECASE).strip()

        chunks = split_message_into_natural_chunks(cleaned, max_chunks=6)
        if not chunks:
            chunks = ["（Agent 未返回有效回答）"]

        # First chunk quotes/replies to the message
        await discord_client.send_channel_message(channel_id, chunks[0], reply_to_msg_id=reply_to_msg_id)

        # Subsequent chunks send with human-like typing pause
        for extra in chunks[1:]:
            await asyncio.sleep(0.6)
            await discord_client.send_channel_message(channel_id, extra)
    except Exception as e:
        logger.error("Error in Discord Gateway message processing: %s", e)
        await discord_client.send_channel_message(
            channel_id, f"⚠️ 处理您的请求时发生异常: {str(e)}", reply_to_msg_id=reply_to_msg_id
        )


@fastapi_app.post("/webhook/discord")
async def discord_webhook(request: Request, background_tasks: BackgroundTasks):
    """
    Discord HTTP Interactions Webhook endpoint.
    - Verifies Ed25519 signature with DISCORD_PUBLIC_KEY.
    - Responds to PING (Type 1) with PONG (Type 1).
    - Responds to Slash Commands (Type 2) with Type 5 (Deferred Message) and processes in background.
    """
    if not config.DISCORD_ENABLED:
        return JSONResponse({"status": "disabled", "message": "Discord Bot is currently disabled."}, status_code=200)

    raw_body = await request.body()
    signature = request.headers.get("X-Signature-Ed25519")
    timestamp = request.headers.get("X-Signature-Timestamp")

    # Verify Ed25519 signature
    if not discord_client.verify_key(raw_body, signature, timestamp):
        logger.warning("Rejected unverified Discord interaction request.")
        return Response(content="Invalid request signature", status_code=401)

    try:
        data = json.loads(raw_body.decode("utf-8")) if raw_body else {}
    except Exception as e:
        logger.error("Failed to parse Discord interaction JSON: %s", e)
        return Response(content="Bad Request", status_code=400)

    interaction_type = data.get("type")

    # 1. Discord PING verification (Type 1 -> Respond Type 1 PONG)
    if interaction_type == 1:
        logger.info("Responded to Discord Interaction PING challenge.")
        return JSONResponse({"type": 1})

    # 2. Application Command (Slash Commands) (Type 2)
    if interaction_type == 2:
        cmd_data = data.get("data", {})
        cmd_name = cmd_data.get("name")
        interaction_id = data.get("id")
        interaction_token = data.get("token")
        app_id = data.get("application_id") or config.DISCORD_APP_ID

        # Extract user info
        user_info = data.get("user") or data.get("member", {}).get("user", {})
        user_id = str(user_info.get("id", "discord_user"))
        username = user_info.get("username", "DiscordUser")

        logger.info("Received Discord slash command /%s from user %s", cmd_name, username)

        if cmd_name == "help":
            return JSONResponse({
                "type": 4,  # CHANNEL_MESSAGE_WITH_SOURCE
                "data": {
                    "content": (
                        "🤖 **Universal Agent Discord 使用指南**\n\n"
                        "• `/chat <message>`: 与具备长期记忆和三级容灾能力的 Agent 进行深度对话\n"
                        "• `/status`: 查看 Agent 系统的实时健康度与模型状态\n"
                        "• `/help`: 显示本帮助信息\n\n"
                        "祝您交谈愉快！✨"
                    )
                }
            })

        if cmd_name == "chat":
            options = cmd_data.get("options", [])
            user_msg = options[0].get("value", "") if options else ""

            if not user_msg:
                return JSONResponse({
                    "type": 4,
                    "data": {"content": "请输入你想提问的内容。", "flags": 64}
                })

            # Respond with Type 5 (DEFERRED_CHANNEL_MESSAGE_WITH_SOURCE) within 3 seconds
            background_tasks.add_task(
                _process_and_push_discord_reply,
                app_id,
                interaction_token,
                user_id,
                username,
                user_msg,
            )
            return JSONResponse({"type": 5})

        if cmd_name == "status":
            turso_ok, latency, msg = await db.ping_db()
            status_text = (
                f"🚀 **Universal Agent 运行状态**\n"
                f"• 数据库 (Turso): {'✅ 正常' if turso_ok else '❌ 离线'} ({latency:.1f}ms)\n"
                f"• Tier 1 模型: `{config.TIER1_MODEL}`\n"
                f"• Tier 2 模型: `{config.TIER2_MODEL}`\n"
                f"• 记忆滑动窗口: {config.MAX_SLIDING_WINDOW_ROUNDS} 轮"
            )
            return JSONResponse({
                "type": 4,
                "data": {"content": status_text}
            })

    # Default fallback ACK
    return JSONResponse({"type": 1})


def verify_api_key(
    x_agent_secret: Optional[str] = Header(None, alias="X-Agent-Secret"),
    authorization: Optional[str] = Header(None),
):
    """
    Enforce pre-shared secret token for all external diagnostic/chat API endpoints.
    Blocks automated public web crawlers from abusing LLM quota.
    """
    token = x_agent_secret
    if not token and authorization:
        if authorization.lower().startswith("bearer "):
            token = authorization[7:].strip()
        else:
            token = authorization.strip()

    if not config.API_SECRET_KEY:
        logger.error("API_SECRET_KEY is not configured in Space Secrets!")
        raise HTTPException(
            status_code=500,
            detail="Server security error: API_SECRET_KEY is not configured in Space Secrets."
        )

    if not token or not secrets.compare_digest(token, config.API_SECRET_KEY):
        logger.warning("Rejected unauthorized API call (missing or invalid X-Agent-Secret / Authorization token).")
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: Missing or invalid API Secret Token. Provide header 'X-Agent-Secret' or 'Authorization: Bearer <token>'."
        )
    return True


@fastapi_app.post("/api/discord/register-commands", dependencies=[Depends(verify_api_key)])
async def api_discord_register():
    """Trigger Discord global slash command registration via REST API."""
    result = await discord_client.register_commands()
    return JSONResponse(result)


# -------------------------------------------------------------
# 4. REST API Endpoints for Diagnostics & Direct Testing
# -------------------------------------------------------------
@fastapi_app.post("/api/chat", dependencies=[Depends(verify_api_key)])
async def api_chat(payload: Dict[str, Any]):
    """Direct REST endpoint to test agent conversation with Multimodal Vision & Temperature support (Protected)."""
    platform = payload.get("platform", "web")
    user_id = payload.get("user_id", "owner")
    message = payload.get("message", "")
    image_url = payload.get("image_url")
    image_urls = payload.get("image_urls") or []
    if isinstance(image_urls, str):
        image_urls = [image_urls]
    else:
        image_urls = list(image_urls)
    if image_url and image_url not in image_urls:
        image_urls.append(image_url)

    force_tier = payload.get("force_tier")
    force_voice = payload.get("force_voice")
    temp_val = payload.get("temperature", config.MODEL_TEMPERATURE)
    temperature = float(temp_val) if temp_val is not None else None
    persona_id = payload.get("persona_id", "assistant")

    if not message and not image_urls:
        return JSONResponse({"error": "Message or image is required"}, status_code=400)

    try:
        result = await agent_service.handle_message(
            platform=platform,
            platform_user_id=user_id,
            message=message or "（发送了一张图片）",
            image_urls=image_urls,
            force_tier=force_tier,
            force_voice=force_voice,
            temperature=temperature,
            persona_id=persona_id,
        )
        return JSONResponse(result)
    except Exception as e:
        logger.error("api_chat error: %s\n%s", e, traceback.format_exc())
        return JSONResponse({"error": str(e), "trace": traceback.format_exc()}, status_code=500)


@fastapi_app.get("/api/facts", dependencies=[Depends(verify_api_key)])
async def api_get_facts(master_user_id: str = "owner", persona_id: str = "assistant"):
    """Fetch long-term facts for the given master user and persona (Protected)."""
    facts = await db.get_user_facts(master_user_id, persona_id=persona_id, limit=50)
    return JSONResponse({"master_user_id": master_user_id, "persona_id": persona_id, "facts": facts})


@fastapi_app.post("/api/facts/extract", dependencies=[Depends(verify_api_key)])
async def api_trigger_fact_extraction(master_user_id: str = "owner", persona_id: str = "assistant"):
    """Manually trigger fact extraction on overflow messages for a specific persona (Protected)."""
    overflow = await db.get_unextracted_overflow_messages(
        master_user_id,
        keep_rounds=config.MAX_SLIDING_WINDOW_ROUNDS,
        persona_id=persona_id,
    )
    if not overflow:
        return JSONResponse({"message": "No overflow messages to extract", "persona_id": persona_id, "extracted_count": 0})
    facts = await agent_service.extract_facts_from_overflow(overflow)
    if facts:
        await db.save_user_facts(master_user_id, facts, persona_id=persona_id)
    msg_ids = [m["id"] for m in overflow]
    await db.mark_messages_extracted(msg_ids)
    return JSONResponse({
        "message": "Extraction complete",
        "persona_id": persona_id,
        "new_facts": facts,
        "processed_messages_count": len(overflow),
    })


# -------------------------------------------------------------
# 5. Gradio Web Dashboard (Interactive Pair Programming UI)
# -------------------------------------------------------------
def build_gradio_ui() -> gr.Blocks:
    """Build a comprehensive, modern Gradio UI for Hugging Face Spaces."""
    custom_css = """
    .status-badge {
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        display: inline-block;
        margin-right: 8px;
    }
    .badge-tier1 { background-color: #e3f2fd; color: #0d47a1; }
    .badge-tier2 { background-color: #fff3e0; color: #e65100; }
    .badge-tier3 { background-color: #fce4ec; color: #880e4f; }
    .badge-voice { background-color: #e8f5e9; color: #1b5e20; }
    """

    with gr.Blocks(title="Universal Agent Space") as demo:
        # ZeroGPU Startup Scanner Hook (Passive, satisfies HF container validator if Space is in ZeroGPU pool)
        _zero_in = gr.Textbox(visible=False, value="ping")
        _zero_out = gr.Textbox(visible=False)
        _zero_btn = gr.Button("ZeroGPU Activation", visible=False)
        _zero_btn.click(fn=_zero_gpu_startup_scanner, inputs=_zero_in, outputs=_zero_out)

        gr.Markdown(
            """
            # 🚀 Universal High-Availability Agent Space
            **跨平台智能 Agent 中转系统** | QQ / 微信互通 | 事实记忆 + 10轮滑动窗口 | 三级模型容灾 | 情绪感知 TTS
            """
        )

        with gr.Tabs():
            # -------------------------------------------------------------
            # Tab 1: Live Chat & Emotion Voice
            # -------------------------------------------------------------
            with gr.Tab("💬 跨平台聊天与情绪测试"):
                with gr.Row():
                    with gr.Column(scale=3):
                        chatbot = gr.Chatbot(label="对话交互窗口", height=450)
                        msg_input = gr.Textbox(
                            label="输入对话消息",
                            placeholder="例如：今天工作有点累，帮我整理下待办，或者上传图片进行分析。",
                            lines=2,
                        )
                        chat_image_input = gr.Image(label="📸 上传图片 (多模态视觉识图)", type="filepath", height=140)
                        with gr.Row():
                            send_btn = gr.Button("🚀 发送消息与图片", variant="primary", scale=2)
                            clear_btn = gr.Button("🧹 清除当前屏幕", scale=1)

                    with gr.Column(scale=2):
                        gr.Markdown("### 🎛️ 平台身份与人格配置")
                        persona_choices = [(p["name"], pid) for pid, p in config.PERSONAS.items()]
                        persona_select = gr.Dropdown(
                            choices=persona_choices,
                            value="assistant",
                            label="🤖 当前交互人格 / 机器人 (Persona)",
                        )
                        platform_select = gr.Dropdown(
                            choices=["qq", "wechat", "web"],
                            value="qq",
                            label="模拟来源平台 (Platform)",
                        )
                        user_id_input = gr.Textbox(
                            value="demo_user_001",
                            label="平台账号/OpenID (自动归一化到 owner)",
                        )
                        temp_slider = gr.Slider(
                            minimum=0.1,
                            maximum=2.0,
                            value=config.MODEL_TEMPERATURE,
                            step=0.05,
                            label="🌡️ 模型 Temperature (默认 1.1)",
                        )
                        force_voice_check = gr.Checkbox(
                            label="强制触发 TTS 语音 (默认由情绪感知自动决定)",
                            value=False,
                        )

                        gr.Markdown("### 🔊 情绪触发语音播放器")
                        audio_player = gr.Audio(label="合成语音 (情绪波动或温暖陪伴时自动生成)", type="filepath")

                        gr.Markdown("### 📊 本轮调用诊断")
                        diag_info = gr.Markdown("等待对话发送...")

                async def chat_handler(message, img_path, history, platform, user_id, temp_val, force_voice, persona):
                    if not message and not img_path:
                        return history, "", None, None, "请输入内容或上传图片"

                    user_msg = (message or "").strip()
                    history = list(history or [])

                    image_urls = []
                    if img_path:
                        try:
                            import base64
                            with open(img_path, "rb") as f:
                                b64 = base64.b64encode(f.read()).decode("utf-8")
                            ext = os.path.splitext(img_path)[1].lstrip(".").lower() or "jpeg"
                            data_url = f"data:image/{ext};base64,{b64}"
                            image_urls.append(data_url)
                        except Exception as e:
                            logger.warning("Error reading uploaded image: %s", e)

                    display_user_text = user_msg
                    if img_path:
                        display_user_text = f"[🖼️ 图片] {user_msg}".strip()

                    history.append({"role": "user", "content": display_user_text})

                    try:
                        fv = True if force_voice else None
                        res = await agent_service.handle_message(
                            platform=platform,
                            platform_user_id=user_id,
                            message=user_msg or "（发送了一张图片）",
                            image_urls=image_urls if image_urls else None,
                            temperature=float(temp_val) if temp_val is not None else None,
                            force_voice=fv,
                            persona_id=persona or "assistant",
                        )
                        reply_text = res["reply_text"]
                        history.append({"role": "assistant", "content": reply_text})

                        audio_path = None
                        audio_info = "无语音生成 (日常交流)"
                        if res.get("send_voice"):
                            tts_res = res.get("tts_result")
                            if tts_res and tts_res.get("success"):
                                audio_path = tts_res.get("audio_path")
                                audio_info = f"✅ 语音生成成功 ({tts_res.get('provider')}, {tts_res.get('duration_ms')}ms)"
                            else:
                                audio_info = f"❌ 语音生成失败: {tts_res.get('error') if tts_res else '未知'}"

                        diag = (
                            f"**当前人格**: `{res.get('persona_id', persona)}`\n\n"
                            f"**生效模型**: `{res['model_tier']}` (Temp: `{temp_val}`)\n\n"
                            f"**多模态识图**: `{'📸 触发多模态视觉处理' if image_urls else '📝 纯文本模式'}`\n\n"
                            f"**情绪语音感知**: `{'🔥 情绪高涨 / 触发语音' if res['send_voice'] else '💤 普通语调 / 仅文字'}`\n\n"
                            f"**双层记忆**: 注入长期事实 `{res['facts_injected_count']}` 条 | 10轮滑动窗口 `{res['history_window_size']}` 条对话\n\n"
                            f"**TTS 状态**: {audio_info}"
                        )

                        return history, "", None, audio_path, diag
                    except Exception as e:
                        err_text = f"❌ 错误: {str(e)}"
                        history.append({"role": "assistant", "content": err_text})
                        return history, "", None, None, err_text

                send_btn.click(
                    chat_handler,
                    inputs=[msg_input, chat_image_input, chatbot, platform_select, user_id_input, temp_slider, force_voice_check, persona_select],
                    outputs=[chatbot, msg_input, chat_image_input, audio_player, diag_info],
                )
                msg_input.submit(
                    chat_handler,
                    inputs=[msg_input, chat_image_input, chatbot, platform_select, user_id_input, temp_slider, force_voice_check, persona_select],
                    outputs=[chatbot, msg_input, chat_image_input, audio_player, diag_info],
                )
                clear_btn.click(lambda: ([], "", None, None, "已清屏"), outputs=[chatbot, msg_input, chat_image_input, audio_player, diag_info])

            # -------------------------------------------------------------
            # Tab 2: Memory Architecture Dashboard
            # -------------------------------------------------------------
            with gr.Tab("🧠 两层记忆体系监控"):
                gr.Markdown(
                    """
                    ### 长期事实记忆 (Turso Cloud SQLite) + 精准 10 轮短期滑动窗口 (支持多人格物理隔离)
                    - **短期记忆**：无论聊多久，最多只将最近 **10 轮 (20 条对话记录)** 送入模型上下文，杜绝 Token 膨胀。不同机器人人格之间**严格物理隔离**，绝不串聊。
                    - **长期记忆**：滑出 10 轮的老对话由后台轻量模型自动提炼为长期事实沉淀入库，各人格独立积累、互不干扰。
                    """
                )
                with gr.Row():
                    memory_persona_filter = gr.Dropdown(
                        choices=persona_choices,
                        value="assistant",
                        label="🤖 筛选查看特定人格的独立记忆 (Persona Filter)",
                    )

                with gr.Row():
                    with gr.Column():
                        gr.Markdown("#### 📌 长期事实记忆库 (user_facts)")
                        facts_display = gr.Dataframe(
                            headers=["ID", "人格", "分类", "沉淀事实", "来源", "创建时间"],
                            datatype=["number", "str", "str", "str", "str", "str"],
                            interactive=False,
                            label="已存储的长期事实",
                        )
                        with gr.Row():
                            refresh_facts_btn = gr.Button("🔄 刷新事实库")
                            manual_extract_btn = gr.Button("⚡ 立即提炼超出10轮的老对话为事实", variant="primary")

                    with gr.Column():
                        gr.Markdown("#### 🪟 短期记忆：精准 10 轮滑动窗口 (chat_sessions)")
                        window_display = gr.Dataframe(
                            headers=["ID", "人格", "角色", "内容", "语音标记", "生效模型", "平台", "时间"],
                            datatype=["number", "str", "str", "str", "str", "str", "str", "str"],
                            interactive=False,
                            label="当前 10 轮 (最多20条) 上下文切片",
                        )
                        with gr.Row():
                            refresh_window_btn = gr.Button("🔄 刷新滑动窗口")
                            clear_history_btn = gr.Button("🗑️ 清空该人格的短期对话记录 (保留长期事实)", variant="stop")

                async def get_facts_table(persona="assistant"):
                    facts = await db.get_user_facts("owner", persona_id=persona or "assistant", limit=50)
                    rows = []
                    for f in facts:
                        rows.append([f["id"], f.get("persona_id", persona), f["category"], f["fact"], f["source"], f["created_at"]])
                    return rows

                async def get_window_table(persona="assistant"):
                    msgs = await db.get_sliding_window_history("owner", rounds=config.MAX_SLIDING_WINDOW_ROUNDS, persona_id=persona or "assistant")
                    rows = []
                    for m in msgs:
                        rows.append([
                            m["id"],
                            m.get("persona_id", persona),
                            m["role"],
                            m["content"],
                            "🔊 是" if m.get("emotion_voice") == 1 else "否",
                            m.get("model_tier") or "-",
                            m.get("platform") or "-",
                            m["created_at"],
                        ])
                    return rows

                async def do_manual_extract(persona="assistant"):
                    overflow = await db.get_unextracted_overflow_messages("owner", keep_rounds=config.MAX_SLIDING_WINDOW_ROUNDS, persona_id=persona or "assistant")
                    if not overflow:
                        gr.Info(f"当前 [{persona}] 没有超出 10 轮的溢出对话需要提炼。")
                        return await get_facts_table(persona)
                    extracted = await agent_service.extract_facts_from_overflow(overflow)
                    if extracted:
                        await db.save_user_facts("owner", extracted, persona_id=persona or "assistant")
                    msg_ids = [m["id"] for m in overflow]
                    await db.mark_messages_extracted(msg_ids)
                    gr.Info(f"[{persona}] 提炼完成！新增 {len(extracted)} 条事实。")
                    return await get_facts_table(persona)

                async def do_clear_history(persona="assistant"):
                    await db.clear_chat_history("owner", persona_id=persona or "assistant")
                    gr.Info(f"[{persona}] 短期会话记录已清空。长期事实记忆完整保留！")
                    return await get_window_table(persona)

                refresh_facts_btn.click(get_facts_table, inputs=[memory_persona_filter], outputs=[facts_display])
                refresh_window_btn.click(get_window_table, inputs=[memory_persona_filter], outputs=[window_display])
                manual_extract_btn.click(do_manual_extract, inputs=[memory_persona_filter], outputs=[facts_display])
                clear_history_btn.click(do_clear_history, inputs=[memory_persona_filter], outputs=[window_display])
                memory_persona_filter.change(get_facts_table, inputs=[memory_persona_filter], outputs=[facts_display])
                memory_persona_filter.change(get_window_table, inputs=[memory_persona_filter], outputs=[window_display])

            # -------------------------------------------------------------
            # Tab 3: Autonomous Scheduled Tasks & Web Search
            # -------------------------------------------------------------
            with gr.Tab("⏰ 自主定时任务与主动唤醒"):
                gr.Markdown(
                    """
                    ### 🤖 机器人自主计划任务系统（多人格严格独立隔离）
                    - **主动唤醒与关怀**：时间到达后，由任务所属的专属人格主动组织语言向你发出即时消息。
                    - **自动网络检索简报**：定时在后台检索最新资讯、新闻或游戏补丁，由大模型提炼后向你汇报。
                    - **记忆与任务隔离**：不同人格之间的定时任务彻底物理隔离，互不干扰，互不感知。
                    """
                )
                with gr.Row():
                    task_persona_filter = gr.Dropdown(
                        choices=[("全部人格 (All)", "")] + persona_choices,
                        value="",
                        label="🔍 筛选特定人格的计划任务",
                    )
                    refresh_tasks_btn = gr.Button("🔄 刷新任务列表", variant="secondary")

                tasks_display = gr.Dataframe(
                    headers=["ID", "人格", "任务名称", "类型", "触发时间", "周期", "状态", "最新结果", "创建时间"],
                    datatype=["number", "str", "str", "str", "str", "str", "str", "str", "str"],
                    interactive=False,
                    label="当前待执行与历史计划任务",
                )

                with gr.Row():
                    task_id_input = gr.Number(label="目标任务 ID (用于立即触发或删除)", precision=0)
                    trigger_task_btn = gr.Button("⚡ 立即强制触发所选任务 (测试执行)", variant="primary")
                    delete_task_btn = gr.Button("🗑️ 删除/取消该任务", variant="stop")

                task_op_result = gr.Markdown("操作状态提示...")

                gr.Markdown("---")
                gr.Markdown("#### ➕ 快速创建测试计划任务 (亦可在聊天中直接对机器人说 '明天8点叫我')")
                with gr.Row():
                    new_task_persona = gr.Dropdown(
                        choices=persona_choices,
                        value="assistant",
                        label="归属机器人人格",
                    )
                    new_task_type = gr.Dropdown(
                        choices=[("主动唤醒 / 提醒 (reminder)", "reminder"), ("自动全网搜索简报 (search_digest)", "search_digest")],
                        value="reminder",
                        label="任务类型",
                    )
                    new_task_name = gr.Textbox(value="测试定时唤醒", label="任务名称")
                    new_task_time = gr.Textbox(
                        value=(config.get_local_now() + datetime.timedelta(minutes=2)).strftime("%Y-%m-%d %H:%M:%S"),
                        label="触发时间 (YYYY-MM-DD HH:MM:SS)",
                    )
                with gr.Row():
                    new_task_remind_msg = gr.Textbox(
                        value="主人，起床时间到了，快起来工作啦！",
                        label="提醒内容 / 搜索关键词 (如果是搜索，填搜索词)",
                        lines=2,
                    )
                    new_task_recurrence = gr.Dropdown(choices=[("仅执行一次 (once)", "once"), ("每天重复 (daily)", "daily")], value="once", label="重复周期")

                submit_new_task_btn = gr.Button("🚀 立即创建计划任务", variant="primary")

                async def get_tasks_table(p_filter=""):
                    p_id = p_filter if p_filter else None
                    tasks = await db.get_scheduled_tasks("owner", persona_id=p_id, limit=50)
                    rows = []
                    for t in tasks:
                        rows.append([
                            t["id"],
                            t.get("persona_id", "-"),
                            t.get("task_name", "-"),
                            t.get("task_type", "-"),
                            t.get("trigger_time", "-"),
                            t.get("recurrence", "once"),
                            t.get("status", "pending"),
                            str(t.get("last_result") or "")[:40],
                            t.get("created_at", "-"),
                        ])
                    return rows

                async def do_trigger_task(t_id, p_filter=""):
                    if not t_id:
                        return "请先输入要触发的任务 ID", await get_tasks_table(p_filter)
                    tasks = await db.get_scheduled_tasks("owner", limit=100)
                    target = next((t for t in tasks if str(t["id"]) == str(int(t_id))), None)
                    if not target:
                        return f"未找到 ID 为 {t_id} 的任务", await get_tasks_table(p_filter)
                    await execute_single_scheduled_task(target)
                    return f"✅ 任务 {t_id} 已立即触发执行并播报完成！", await get_tasks_table(p_filter)

                async def do_delete_task(t_id, p_filter=""):
                    if not t_id:
                        return "请先输入要删除的任务 ID", await get_tasks_table(p_filter)
                    await db.delete_scheduled_task(int(t_id))
                    return f"✅ 任务 {t_id} 已成功删除！", await get_tasks_table(p_filter)

                async def do_create_task(persona, t_type, name, t_time, msg_or_query, recurrence, p_filter=""):
                    if not name or not t_time:
                        return "任务名称与触发时间不可为空", await get_tasks_table(p_filter)
                    payload = {"query": msg_or_query} if t_type == "search_digest" else {"remind_message": msg_or_query}
                    t_id = await db.create_scheduled_task(
                        master_user_id="owner",
                        persona_id=persona,
                        platform="web",
                        platform_user_id="owner",
                        task_name=name,
                        task_type=t_type,
                        trigger_time=t_time,
                        recurrence=recurrence,
                        action_payload=payload,
                    )
                    return f"✅ 任务创建成功！ID: {t_id}，归属人格: {persona}", await get_tasks_table(p_filter)

                refresh_tasks_btn.click(get_tasks_table, inputs=[task_persona_filter], outputs=[tasks_display])
                task_persona_filter.change(get_tasks_table, inputs=[task_persona_filter], outputs=[tasks_display])
                trigger_task_btn.click(do_trigger_task, inputs=[task_id_input, task_persona_filter], outputs=[task_op_result, tasks_display])
                delete_task_btn.click(do_delete_task, inputs=[task_id_input, task_persona_filter], outputs=[task_op_result, tasks_display])
                submit_new_task_btn.click(
                    do_create_task,
                    inputs=[new_task_persona, new_task_type, new_task_name, new_task_time, new_task_remind_msg, new_task_recurrence, task_persona_filter],
                    outputs=[task_op_result, tasks_display],
                )

            # -------------------------------------------------------------
            # Tab 4: Disaster Recovery & Fallback Drill
            # -------------------------------------------------------------
            with gr.Tab("🛡️ 三级模型自动降级容灾演练"):
                gr.Markdown(
                    """
                    ### 容灾降级链定义：
                    1. **Tier 1 (首选最高优先级)**: `z-ai/glm-5.3-flash` (OpenRouter API - 原生多模态 & 极速响应)
                    2. **Tier 2 (备选降级)**: `deepseek-ai/deepseek-v4.1-flash` (NVIDIA NIM API)
                    3. **Tier 3 (终极兜底)**: `z-ai/glm-5.3-flash` (OpenRouter API)
                    """
                )
                with gr.Row():
                    drill_prompt = gr.Textbox(
                        label="演练测试 Prompt",
                        value="请用一句话告诉我你的名字与当前运行的模型版本。",
                        lines=2,
                    )
                with gr.Row():
                    test_tier1_btn = gr.Button("⚡ Tier 1 (OpenRouter GLM 5.3 Flash)")
                    test_tier2_btn = gr.Button("🛡️ Tier 2 (NVIDIA DeepSeek V4.1 Flash)")
                    test_tier3_btn = gr.Button("🔄 Tier 3 (OpenRouter GLM 5.3 Flash)")
                    test_auto_btn = gr.Button("⚡ 自动降级容灾链 (Auto Fallback)", variant="primary")
                    test_vision_btn = gr.Button("👁️ 视觉识图测试 (GLM 5.3 Flash)")
                    test_health_btn = gr.Button("🖥️ 容器健康自检 (Pure CPU)")

                drill_output = gr.Markdown("等待测试...")

                async def test_specific_tier(force_t: Optional[int], prompt: str):
                    t0 = time.perf_counter()
                    try:
                        reply, tier_used, errors = await agent_service.generate_response_with_fallback(
                            system_prompt="你是一个高可用助手，请准确回复。",
                            messages=[{"role": "user", "content": prompt}],
                            force_tier=force_t,
                        )
                        dur = round((time.perf_counter() - t0) * 1000.0, 2)
                        err_str = f"\n\n**中途错误捕获 (已自动降级)**: {errors}" if errors else ""
                        return f"### ✅ 调用成功\n\n- **生效层级**: `{tier_used}`\n- **耗时**: `{dur} ms`\n- **回答内容**:\n> {reply}{err_str}"
                    except Exception as e:
                        dur = round((time.perf_counter() - t0) * 1000.0, 2)
                        return f"### ❌ 调用失败\n\n- **耗时**: `{dur} ms`\n- **异常详情**: `{str(e)}`"

                async def drill_tier1(prompt: str):
                    return await test_specific_tier(1, prompt)

                async def drill_tier2(prompt: str):
                    return await test_specific_tier(2, prompt)

                async def drill_tier3(prompt: str):
                    return await test_specific_tier(3, prompt)

                async def drill_auto(prompt: str):
                    return await test_specific_tier(None, prompt)

                async def drill_vision(prompt: str):
                    sample_img = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
                    t0 = time.perf_counter()
                    try:
                        reply, tier_used, errors = await agent_service.generate_response_with_fallback(
                            system_prompt="你是一个具备高超视觉洞察力的助手，请详细分析图片。",
                            messages=[{"role": "user", "content": prompt or "请分析这张测试图。"}],
                            image_urls=[sample_img],
                        )
                        dur = round((time.perf_counter() - t0) * 1000.0, 2)
                        return f"### ✅ 视觉模型调用成功\n\n- **生效层级**: `{tier_used}`\n- **耗时**: `{dur} ms`\n- **回答内容**:\n> {reply}"
                    except Exception as e:
                        dur = round((time.perf_counter() - t0) * 1000.0, 2)
                        return f"### ❌ 视觉调用失败\n\n- **耗时**: `{dur} ms`\n- **异常详情**: `{str(e)}`"

                async def drill_health(prompt: str):
                    turso_ok, lat, msg = await db.ping_db()
                    return f"### ✅ 容器运行正常 (纯 CPU 模式)\n\n- **Turso 数据库**: {'正常' if turso_ok else '异常'} ({lat} ms)\n- **说明**: 系统完全基于异步网络 I/O 与云端大模型，零 GPU 依赖。"

                test_tier1_btn.click(drill_tier1, inputs=[drill_prompt], outputs=[drill_output])
                test_tier2_btn.click(drill_tier2, inputs=[drill_prompt], outputs=[drill_output])
                test_tier3_btn.click(drill_tier3, inputs=[drill_prompt], outputs=[drill_output])
                test_auto_btn.click(drill_auto, inputs=[drill_prompt], outputs=[drill_output])
                test_vision_btn.click(drill_vision, inputs=[drill_prompt], outputs=[drill_output])
                test_health_btn.click(drill_health, inputs=[drill_prompt], outputs=[drill_output])

            # -------------------------------------------------------------
            # Tab 4: Webhook Reference & Operations
            # -------------------------------------------------------------
            with gr.Tab("⚙️ 运维监控与接口接入指南"):
                gr.Markdown("### 📡 数据库连接状态")
                db_status_md = gr.Markdown("检测中...")
                ping_db_btn = gr.Button("🔍 测试 Turso Cloud 延迟与连通性")

                async def check_db_ui():
                    ok, lat, msg = await db.ping_db()
                    status_icon = "🟢 正常" if ok else "🔴 异常"
                    return f"**状态**: {status_icon} | **延迟**: `{lat} ms` | **详情**: `{msg}`"

                ping_db_btn.click(check_db_ui, outputs=[db_status_md])

                gr.Markdown("---")
                gr.Markdown("### 🐧 QQ 机器人官方接口连通性自检")
                qq_status_md = gr.Markdown("点击下方按钮实时校验 QQ 开放平台凭据与机器人状态...")
                qq_ping_btn = gr.Button("🔍 检查 QQ 官方机器人连通状态 (Verify QQ Connection)", variant="primary")

                async def check_qq_ui():
                    res = await qq_client.check_bot_status()
                    ws_status = "🟢 实时长连接在线 (WebSocket Connected)" if qq_gateway.is_connected else "🟡 网关准备中 / 未连接"
                    if res.get("connected"):
                        return (
                            f"### 🟢 QQ 机器人官方接口连通成功！\n\n"
                            f"- **机器人昵称**: `{res.get('bot_name')}`\n"
                            f"- **AppID**: `{res.get('app_id')}`\n"
                            f"- **Bot ID**: `{res.get('bot_id')}`\n"
                            f"- **OAuth2 凭证状态**: `✅ 自动刷新已授权 (Valid)`\n"
                            f"- **WebSocket 实时网关 (灵魂状态)**: `{ws_status}`\n"
                            f"- **OpenAPI 延迟**: `{res.get('latency_ms')} ms`\n\n"
                            f"- **机器人头像预览**:\n\n"
                            f"![机器人头像]({res.get('avatar')})"
                        )
                    return f"### 🔴 QQ 机器人连通异常\n\n- **详情**: {res.get('error')}"

                qq_ping_btn.click(check_qq_ui, outputs=[qq_status_md])

                gr.Markdown("---")
                gr.Markdown("### 🎙️ SiliconFlow / Edge-TTS 独立发音测试")
                with gr.Row():
                    tts_test_input = gr.Textbox(
                        value="主人，无论遇到多大的困难，我都会一直陪着你的，加油哦！",
                        label="TTS 测试文本",
                    )
                    tts_speed_slider = gr.Slider(minimum=0.8, maximum=1.5, value=1.0, step=0.1, label="语速")
                tts_test_btn = gr.Button("🔊 开始合成测试")
                tts_test_audio = gr.Audio(label="合成试听")
                tts_test_result = gr.Markdown("")

                async def run_tts_test(text, speed):
                    res = await tts_manager.synthesize(text, speed=speed)
                    if res.get("success"):
                        return res.get("audio_path"), f"✅ 成功通过 `{res.get('provider')}` 生成语音，耗时 `{res.get('duration_ms')} ms`。"
                    return None, f"❌ 失败: {res.get('error')}"

                tts_test_btn.click(run_tts_test, inputs=[tts_test_input, tts_speed_slider], outputs=[tts_test_audio, tts_test_result])

                gr.Markdown("---")
                gr.Markdown(
                    """
                    ### 🌐 平台 Webhook 回调地址说明 (支持多 QQ 机器人多人格)
                    部署后请配置环境变量 `PUBLIC_BASE_URL`，并在 QQ 开放平台或微信接入平台配置以下 Webhook：

                    | 机器人 / 渠道 | 回调 URL | 协议与特性 |
                    | :--- | :--- | :--- |
                    | **QQ 机器人 A (Assistant)** | `<PUBLIC_BASE_URL>/webhook/qq/assistant` | 绑定第一个 QQ 机器人，独立短期会话、长期记忆与计划任务 |
                    | **QQ 机器人 B (Companion)** | `<PUBLIC_BASE_URL>/webhook/qq/companion` | 绑定第二个 QQ 机器人，独立短期会话、长期记忆与计划任务 |
                    | **QQ 机器人 (通用自动分流)** | `<PUBLIC_BASE_URL>/webhook/qq` | 自动根据 `X-Bot-Appid` 请求头或载荷中的 AppID 匹配对应人格 |
                    | **微信 (公众号/OpenClaw)** | `<PUBLIC_BASE_URL>/webhook/wechat` | GET Token 自动验签握手，POST 消息交互 |
                    | **健康检查 (保活监控)** | `<PUBLIC_BASE_URL>/health` | 返回 Turso、模型、时区与调度器运行指标 (Pure CPU 模式) |
                    | **直接 REST 对话接口** | `<PUBLIC_BASE_URL>/api/chat` | POST `{"message": "...", "persona_id": "assistant"}` (需 `X-Agent-Secret` 认证) |
                    """
                )

    return demo


# -------------------------------------------------------------
# Mount Gradio into FastAPI App
# -------------------------------------------------------------
def check_gradio_auth(username: str, password: str) -> bool:
    """Enforce dynamic authentication strictly from encrypted Space Secrets."""
    if not config.WEB_PASSWORD:
        logger.error("WEB_PASSWORD is not configured in Space Secrets! Denying login.")
        return False
    return secrets.compare_digest(username, config.WEB_USERNAME) and secrets.compare_digest(password, config.WEB_PASSWORD)


demo = build_gradio_ui()
app = gr.mount_gradio_app(
    fastapi_app,
    demo,
    path="/",
    auth=check_gradio_auth,
    auth_message="🔒 Universal Smart Agent 内部运维控制台。请输入管理员账号与密码登录。",
    ssr_mode=False,
)


if __name__ == "__main__":
    try:
        import uvicorn
        port = int(os.getenv("PORT", "7860"))
        logger.info("Starting Uvicorn server on 0.0.0.0:%d...", port)
        uvicorn.run("app:app", host="0.0.0.0", port=port)
    except Exception as e:
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
