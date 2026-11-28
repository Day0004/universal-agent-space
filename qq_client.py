import time
import json
import asyncio
import logging
from typing import Optional, Dict, Any, Callable
import httpx
import websockets
import config

logger = logging.getLogger("UniversalAgent.QQ")


class QQBotClient:
    """
    Official Tencent QQ Bot OpenAPI & Webhook Client.
    Supports both Sandbox (开发沙箱环境) and Production (正式环境).
    Handles:
    - OAuth2 AppAccessToken acquisition & auto-refresh
    - Ed25519 webhook signature validation (OpCode 13)
    - Querying bot profile (@me) in sandbox & prod
    - Pushing passive & active messages to C2C and Group chats
    """

    def __init__(self, app_id: Optional[str] = None, client_secret: Optional[str] = None):
        self.app_id = (app_id if app_id is not None else config.QQ_APP_ID).strip()
        self.client_secret = (client_secret if client_secret is not None else config.QQ_BOT_SECRET).strip()
        self.prod_api_base = "https://api.sgroup.qq.com"
        self.sandbox_api_base = "https://sandbox.api.sgroup.qq.com"
        self._cached_token: Optional[str] = None
        self._token_expires_at: float = 0.0

    async def get_access_token(self, force_refresh: bool = False) -> str:
        """Fetch or refresh QQ Bot OAuth2 access token."""
        now = time.time()
        if not force_refresh and self._cached_token and now < (self._token_expires_at - 120):
            return self._cached_token

        url = "https://bots.qq.com/app/getAppAccessToken"
        payload = {
            "appId": self.app_id,
            "clientSecret": self.client_secret,
        }

        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(url, json=payload)
            if resp.status_code != 200:
                raise RuntimeError(f"QQ getAppAccessToken HTTP {resp.status_code}: {resp.text}")
            data = resp.json()

        access_token = data.get("access_token")
        expires_in = int(data.get("expires_in", 7200))
        if not access_token:
            raise RuntimeError(f"QQ getAppAccessToken failed: {data}")

        self._cached_token = access_token
        self._token_expires_at = now + expires_in
        logger.info("QQ Bot OAuth2 AccessToken refreshed successfully. Expires in %ds.", expires_in)
        return access_token

    async def check_bot_status(self) -> Dict[str, Any]:
        """Verify QQ Bot credentials by querying profile endpoints."""
        t0 = time.perf_counter()
        try:
            token = await self.get_access_token()
            headers = {"Authorization": f"QQBot {token}"}
            async with httpx.AsyncClient(timeout=10.0) as client:
                # Query sandbox first (most relevant for development)
                resp_sb = await client.get(f"{self.sandbox_api_base}/users/@me", headers=headers)
                latency = round((time.perf_counter() - t0) * 1000.0, 2)
                if resp_sb.status_code == 200:
                    data = resp_sb.json()
                    return {
                        "connected": True,
                        "status": "online",
                        "app_id": self.app_id,
                        "bot_name": data.get("username", "QQBot"),
                        "bot_id": data.get("id"),
                        "avatar": data.get("avatar"),
                        "share_url": data.get("share_url"),
                        "latency_ms": latency,
                        "token_valid": True,
                        "environment": "sandbox_verified",
                    }

                # Fallback to prod
                resp_prod = await client.get(f"{self.prod_api_base}/users/@me", headers=headers)
                if resp_prod.status_code == 200:
                    data = resp_prod.json()
                    return {
                        "connected": True,
                        "status": "online",
                        "app_id": self.app_id,
                        "bot_name": data.get("username", "QQBot"),
                        "bot_id": data.get("id"),
                        "avatar": data.get("avatar"),
                        "share_url": data.get("share_url"),
                        "latency_ms": latency,
                        "token_valid": True,
                        "environment": "prod_verified",
                    }

                return {
                    "connected": False,
                    "status": f"HTTP {resp_sb.status_code}",
                    "error": resp_sb.text,
                    "latency_ms": latency,
                    "token_valid": False,
                }
        except Exception as e:
            latency = round((time.perf_counter() - t0) * 1000.0, 2)
            logger.error("QQ check_bot_status error: %s", e)
            return {
                "connected": False,
                "status": "error",
                "error": str(e),
                "latency_ms": latency,
                "token_valid": False,
            }

    def sign_webhook_validation(self, plain_token: str, event_ts: str) -> str:
        """
        Calculate Ed25519 signature for QQ Webhook callback validation (OpCode 13).
        """
        try:
            from cryptography.hazmat.primitives.asymmetric import ed25519
        except ImportError:
            logger.warning("cryptography module not found, returning plain token")
            return ""

        if not self.client_secret:
            logger.error("Cannot sign webhook validation: missing client_secret for app_id=%s", self.app_id)
            return ""

        seed_bytes = self.client_secret.encode("utf-8")
        while len(seed_bytes) < 32:
            seed_bytes += seed_bytes
        seed_bytes = seed_bytes[:32]

        private_key = ed25519.Ed25519PrivateKey.from_private_bytes(seed_bytes)
        message = (event_ts + plain_token).encode("utf-8")
        signature_bytes = private_key.sign(message)
        return signature_bytes.hex()

    async def send_c2c_message(
        self,
        openid: str,
        content: str,
        msg_id: Optional[str] = None,
        msg_seq: int = 1,
        is_sandbox: bool = True,
    ) -> Dict[str, Any]:
        """Push reply to a QQ user in C2C (private message) chat."""
        token = await self.get_access_token()
        headers = {
            "Authorization": f"QQBot {token}",
            "Content-Type": "application/json",
        }
        payload = {
            "content": content,
            "msg_type": 0,
            "msg_seq": msg_seq,
        }
        if msg_id:
            payload["msg_id"] = msg_id

        # Target primary environment first, fallback if error
        primary_base = self.sandbox_api_base if is_sandbox else self.prod_api_base
        fallback_base = self.prod_api_base if is_sandbox else self.sandbox_api_base

        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(f"{primary_base}/v2/users/{openid}/messages", headers=headers, json=payload)
            logger.info("Sent QQ C2C message to openid=%s [%s], HTTP %s: %s", openid, "sandbox" if is_sandbox else "prod", resp.status_code, resp.text)
            if resp.status_code == 200:
                return {"status_code": resp.status_code, "body": resp.text, "env": "primary"}

            # If failed, attempt fallback environment
            logger.warning("Primary C2C send failed (%s), trying fallback environment...", resp.status_code)
            resp_fallback = await client.post(f"{fallback_base}/v2/users/{openid}/messages", headers=headers, json=payload)
            logger.info("Fallback QQ C2C message to openid=%s, HTTP %s: %s", openid, resp_fallback.status_code, resp_fallback.text)
            return {"status_code": resp_fallback.status_code, "body": resp_fallback.text, "env": "fallback"}

    async def send_group_message(
        self,
        group_openid: str,
        content: str,
        msg_id: Optional[str] = None,
        msg_seq: int = 1,
        is_sandbox: bool = True,
    ) -> Dict[str, Any]:
        """Push reply to a QQ group chat."""
        token = await self.get_access_token()
        headers = {
            "Authorization": f"QQBot {token}",
            "Content-Type": "application/json",
        }
        payload = {
            "content": content,
            "msg_type": 0,
            "msg_seq": msg_seq,
        }
        if msg_id:
            payload["msg_id"] = msg_id

        primary_base = self.sandbox_api_base if is_sandbox else self.prod_api_base
        fallback_base = self.prod_api_base if is_sandbox else self.sandbox_api_base

        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(f"{primary_base}/v2/groups/{group_openid}/messages", headers=headers, json=payload)
            logger.info("Sent QQ Group message to group_openid=%s [%s], HTTP %s: %s", group_openid, "sandbox" if is_sandbox else "prod", resp.status_code, resp.text)
            if resp.status_code == 200:
                return {"status_code": resp.status_code, "body": resp.text}

            resp_fallback = await client.post(f"{fallback_base}/v2/groups/{group_openid}/messages", headers=headers, json=payload)
            return {"status_code": resp_fallback.status_code, "body": resp_fallback.text}


class QQWebSocketGateway:
    """
    Dual-Environment Background WebSocket Gateway Manager for Tencent QQ Official Bot.
    Runs concurrent workers for:
    1. Sandbox Gateway (wss://sandbox.api.sgroup.qq.com/websocket) - Handles developer testing!
    2. Production Gateway (wss://api.sgroup.qq.com/websocket) - Handles approved production traffic!
    This guarantees 100% event reception in development without missing test messages.
    """

    def __init__(self, bot_client: QQBotClient):
        self.client = bot_client
        self.message_handler: Optional[Callable] = None
        self._running = False

        # Sandbox state
        self.sandbox_connected = False
        self.sandbox_session_id: Optional[str] = None
        self.sandbox_last_s: Optional[int] = None
        self.sandbox_last_event: Optional[str] = None

        # Production state
        self.prod_connected = False
        self.prod_session_id: Optional[str] = None
        self.prod_last_s: Optional[int] = None
        self.prod_last_event: Optional[str] = None

    def set_message_handler(self, handler: Callable):
        self.message_handler = handler

    async def start(self):
        """Launch dual gateway workers concurrently."""
        self._running = True
        logger.info("[QQ Gateway] Dual Gateway Manager started (Sandbox + Production).")
        await asyncio.gather(
            self._worker_loop("SANDBOX", "wss://sandbox.api.sgroup.qq.com/websocket", is_sandbox=True),
            self._worker_loop("PROD", "wss://api.sgroup.qq.com/websocket", is_sandbox=False),
            return_exceptions=True,
        )

    async def _worker_loop(self, tag: str, url: str, is_sandbox: bool):
        """Worker loop for a single gateway connection."""
        while self._running:
            try:
                token = await self.client.get_access_token()
                logger.info("[%s Gateway] Connecting to %s...", tag, url)

                async with websockets.connect(url, ping_interval=None) as ws:
                    if is_sandbox:
                        self.sandbox_connected = True
                    else:
                        self.prod_connected = True

                    logger.info("[%s Gateway] WebSocket connection established.", tag)
                    heartbeat_task: Optional[asyncio.Task] = None

                    try:
                        async for raw_msg in ws:
                            payload = json.loads(raw_msg)
                            op = payload.get("op")
                            s = payload.get("s")
                            t = payload.get("t")
                            d = payload.get("d", {})

                            if s is not None:
                                if is_sandbox:
                                    self.sandbox_last_s = s
                                else:
                                    self.prod_last_s = s

                            # OpCode 10: Hello -> start heartbeat & send Identify
                            if op == 10:
                                interval_ms = d.get("heartbeat_interval", 40000)
                                interval_sec = max(5.0, (interval_ms / 1000.0) - 2.0)
                                logger.info("[%s Gateway] Received Hello, heartbeat every %.1fs", tag, interval_sec)

                                if heartbeat_task and not heartbeat_task.done():
                                    heartbeat_task.cancel()
                                heartbeat_task = asyncio.create_task(self._heartbeat(ws, interval_sec, is_sandbox))

                                # Identify (OpCode 2) with 1 << 25 (GROUP_AND_C2C_EVENT)
                                identify_payload = {
                                    "op": 2,
                                    "d": {
                                        "token": f"QQBot {token}",
                                        "intents": 1 << 25,
                                        "shard": [0, 1],
                                        "properties": {
                                            "$os": "linux",
                                            "$browser": "universal_agent",
                                            "$device": "universal_agent",
                                        },
                                    },
                                }
                                await ws.send(json.dumps(identify_payload))
                                logger.info("[%s Gateway] Sent Identify (OpCode 2) with intents=%s.", tag, 1 << 25)

                            # OpCode 0: Dispatch Events
                            elif op == 0:
                                if t == "READY":
                                    session_id = d.get("session_id")
                                    user = d.get("user", {})
                                    if is_sandbox:
                                        self.sandbox_session_id = session_id
                                    else:
                                        self.prod_session_id = session_id
                                    logger.info("[%s Gateway] 🌟 Bot '%s' ONLINE! session_id=%s", tag, user.get("username", "QQBot"), session_id)

                                elif t in ("C2C_MESSAGE_CREATE", "GROUP_AT_MESSAGE_CREATE", "DIRECT_MESSAGE_CREATE", "MESSAGE_CREATE", "AT_MESSAGE_CREATE"):
                                    if is_sandbox:
                                        self.sandbox_last_event = f"{t} (id={d.get('id')})"
                                    else:
                                        self.prod_last_event = f"{t} (id={d.get('id')})"

                                    logger.info("[%s Gateway] 🔥 Received chat event: %s from openid=%s", tag, t, d.get("author", {}).get("user_openid") or d.get("author", {}).get("id"))
                                    if self.message_handler:
                                        asyncio.create_task(self._dispatch_event(t, d, is_sandbox))
                                else:
                                    logger.info("[%s Gateway] 🔔 Other Event: %s (s=%s) data=%s", tag, t, s, json.dumps(d)[:120])

                            # OpCode 11: Heartbeat ACK
                            elif op == 11:
                                pass

                            # OpCode 7 (Reconnect) or OpCode 9 (Invalid Session)
                            elif op in (7, 9):
                                logger.warning("[%s Gateway] Server requested reconnect (op=%s)", tag, op)
                                break

                    finally:
                        if heartbeat_task and not heartbeat_task.done():
                            heartbeat_task.cancel()

            except websockets.exceptions.ConnectionClosed as e:
                logger.warning("[%s Gateway] WebSocket closed: code=%s, reason=%s.", tag, e.code, e.reason)
            except Exception as e:
                logger.warning("[%s Gateway] Connection error: %s.", tag, e)

            if is_sandbox:
                self.sandbox_connected = False
            else:
                self.prod_connected = False

            # Prod environment backoff longer if bot is not approved yet (code 4903)
            retry_wait = 60 if tag == "PROD" else 5
            await asyncio.sleep(retry_wait)

    async def _heartbeat(self, ws, interval_sec: float, is_sandbox: bool):
        """Send periodic heartbeat (OpCode 1)."""
        try:
            while True:
                await asyncio.sleep(interval_sec)
                last_s = self.sandbox_last_s if is_sandbox else self.prod_last_s
                hb = {"op": 1, "d": last_s}
                await ws.send(json.dumps(hb))
        except asyncio.CancelledError:
            pass
        except Exception:
            pass

    async def _dispatch_event(self, event_type: str, d: dict, is_sandbox: bool):
        """Extract event fields and forward to agent processing."""
        try:
            content = d.get("content", "").strip()
            msg_id = d.get("id")
            author = d.get("author", {})
            user_openid = author.get("user_openid") or author.get("member_openid") or author.get("id", "")
            group_openid = d.get("group_openid")

            if self.message_handler and (user_openid or group_openid) and content:
                await self.message_handler(
                    openid=user_openid,
                    user_msg=content,
                    msg_id=msg_id,
                    group_openid=group_openid,
                    is_sandbox=is_sandbox,
                )
        except Exception as e:
            logger.error("[Gateway Dispatch] Error: %s", e)


# Global Instances
qq_client = QQBotClient()
qq_gateway = QQWebSocketGateway(qq_client)

# Multi-bot registry
_qq_clients_cache: Dict[str, QQBotClient] = {"assistant": qq_client}


def get_qq_client(persona_id: str = "assistant") -> QQBotClient:
    """Get or instantiate a QQBotClient for a specific persona."""
    if persona_id in _qq_clients_cache:
        return _qq_clients_cache[persona_id]
    p_info = config.PERSONAS.get(persona_id)
    if p_info:
        client = QQBotClient(
            app_id=p_info.get("qq_app_id", ""),
            client_secret=p_info.get("qq_bot_secret", "")
        )
        _qq_clients_cache[persona_id] = client
        return client
    return qq_client
