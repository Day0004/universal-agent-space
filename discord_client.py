import logging
import json
import asyncio
import re
from typing import Optional, Dict, Any, List
import httpx
import websockets
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.exceptions import InvalidSignature

import config

logger = logging.getLogger("UniversalAgent.DiscordClient")

DISCORD_API_BASE = "https://discord.com/api/v10"


class DiscordClient:
    """
    Discord HTTP Interactions & REST API Client.
    Handles Ed25519 webhook signature verification and interaction response callbacks.
    """

    def __init__(self):
        self.app_id = config.DISCORD_APP_ID
        self.public_key = config.DISCORD_PUBLIC_KEY
        self.bot_token = config.DISCORD_BOT_TOKEN

    @property
    def current_app_id(self) -> str:
        return (self.app_id or config.DISCORD_APP_ID or "").strip()

    @property
    def current_public_key(self) -> str:
        return (self.public_key or config.DISCORD_PUBLIC_KEY or "").strip().lower()

    @property
    def current_bot_token(self) -> str:
        return (self.bot_token or config.DISCORD_BOT_TOKEN or "").strip()

    def verify_key(
        self,
        raw_body: bytes,
        signature: Optional[str],
        timestamp: Optional[str],
        public_key_hex: Optional[str] = None,
    ) -> bool:
        """
        Verifies that an incoming HTTP request is genuinely from Discord using Ed25519.
        """
        pub_key = (public_key_hex or self.current_public_key).strip().lower()
        if not pub_key or not signature or not timestamp:
            return False

        try:
            verify_key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(pub_key))
            verify_key.verify(
                bytes.fromhex(signature),
                timestamp.encode("utf-8") + raw_body,
            )
            return True
        except (InvalidSignature, ValueError, Exception) as e:
            logger.warning("Discord signature verification failed: %s", e)
            return False

    async def edit_original_response(
        self,
        app_id: str,
        interaction_token: str,
        content: str,
    ) -> bool:
        """
        Edits the initial deferred response message using the interaction token webhook.
        Endpoint: PATCH /webhooks/{application.id}/{interaction.token}/messages/@original
        """
        url = f"{DISCORD_API_BASE}/webhooks/{app_id}/{interaction_token}/messages/@original"
        payload = {"content": content[:2000]}

        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.patch(url, json=payload)
                if resp.status_code in (200, 204):
                    logger.info("Successfully edited Discord original interaction response.")
                    return True
                else:
                    logger.error(
                        "Discord edit original response failed HTTP %d: %s",
                        resp.status_code,
                        resp.text,
                    )
                    return False
        except Exception as e:
            logger.error("Exception editing Discord original response: %s", e)
            return False

    async def send_followup_message(
        self,
        app_id: str,
        interaction_token: str,
        content: str,
    ) -> bool:
        """
        Sends a follow-up message when the reply exceeds Discord's 2000-character limit.
        Endpoint: POST /webhooks/{application.id}/{interaction.token}
        """
        url = f"{DISCORD_API_BASE}/webhooks/{app_id}/{interaction_token}"
        payload = {"content": content[:2000]}

        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(url, json=payload)
                return resp.status_code in (200, 201)
        except Exception as e:
            logger.error("Exception sending Discord followup message: %s", e)
            return False

    async def register_commands(
        self,
        app_id: Optional[str] = None,
        bot_token: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Bulk overwrites global application commands with /chat, /status, /help.
        Endpoint: PUT /applications/{application.id}/commands
        """
        aid = app_id or self.current_app_id
        token = bot_token or self.current_bot_token

        if not aid or not token:
            return {"success": False, "error": "DISCORD_APP_ID or DISCORD_BOT_TOKEN missing"}

        url = f"{DISCORD_API_BASE}/applications/{aid}/commands"
        headers = {
            "Authorization": f"Bot {token}",
            "Content-Type": "application/json",
        }

        commands = [
            {
                "name": "chat",
                "description": "与 Universal AI Agent 进行深度智能对话",
                "options": [
                    {
                        "name": "message",
                        "description": "想对 Agent 说的话或提问",
                        "type": 3,  # STRING
                        "required": True,
                    }
                ],
            },
            {
                "name": "status",
                "description": "查看 Agent 系统的实时健康度与三级模型容灾状态",
            },
            {
                "name": "help",
                "description": "查看 Discord 机器人的使用指南与交互方式",
            },
        ]

        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.put(url, headers=headers, json=commands)
                if resp.status_code in (200, 201):
                    logger.info("Successfully registered Discord global commands.")
                    return {"success": True, "data": resp.json()}
                else:
                    return {"success": False, "status": resp.status_code, "error": resp.text}
        except Exception as e:
            logger.error("Error registering Discord commands: %s", e)
            return {"success": False, "error": str(e)}

    async def send_channel_message(
        self,
        channel_id: str,
        content: str,
        reply_to_msg_id: Optional[str] = None,
    ) -> bool:
        """Send a message to a Discord channel or DM."""
        url = f"{DISCORD_API_BASE}/channels/{channel_id}/messages"
        headers = {
            "Authorization": f"Bot {self.current_bot_token}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {"content": content[:2000]}
        if reply_to_msg_id:
            payload["message_reference"] = {"message_id": reply_to_msg_id}

        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(url, headers=headers, json=payload)
                if resp.status_code in (200, 201):
                    return True
                else:
                    logger.error("Failed to send Discord message: HTTP %d %s", resp.status_code, resp.text)
                    return False
        except Exception as e:
            logger.error("Error sending Discord channel message: %s", e)
            return False

    async def trigger_typing_indicator(self, channel_id: str):
        """Trigger typing... indicator in a Discord channel or DM."""
        url = f"{DISCORD_API_BASE}/channels/{channel_id}/typing"
        headers = {"Authorization": f"Bot {self.current_bot_token}"}
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                await client.post(url, headers=headers)
        except Exception:
            pass


class DiscordGateway:
    """
    Discord WebSocket Gateway Client.
    Connects to wss://gateway.discord.gg/?v=10&encoding=json.
    Supports:
    - Direct Messaging (DM) without slash commands!
    - Server @mentions
    - Natural multi-bubble chat flow
    """

    def __init__(self, client: DiscordClient):
        self.client = client
        self.is_connected = False
        self.bot_user_id = ""
        self.bot_username = ""
        self.last_s = None
        self.use_privileged_intents = True
        self.message_handler = None

    def set_message_handler(self, handler):
        self.message_handler = handler

    async def start(self):
        """Persistent gateway connection loop with auto-reconnect."""
        gateway_url = "wss://gateway.discord.gg/?v=10&encoding=json"

        while True:
            token = self.client.current_bot_token
            if not token:
                logger.info("[Discord Gateway] DISCORD_BOT_TOKEN not configured, waiting...")
                await asyncio.sleep(15)
                continue

            # Intents:
            # 1: GUILDS
            # 512: GUILD_MESSAGES
            # 4096: DIRECT_MESSAGES
            # 32768: MESSAGE_CONTENT (Privileged)
            if self.use_privileged_intents:
                intents = 1 | 512 | 4096 | 32768
            else:
                intents = 1 | 4096  # Basic non-privileged fallback

            logger.info("[Discord Gateway] Connecting to Discord Gateway with intents=%d...", intents)
            heartbeat_task = None

            try:
                async with websockets.connect(gateway_url, max_size=10_000_000) as ws:
                    self.is_connected = True
                    try:
                        async for raw_msg in ws:
                            payload = json.loads(raw_msg)
                            op = payload.get("op")
                            s = payload.get("s")
                            t = payload.get("t")
                            d = payload.get("d", {})

                            if s is not None:
                                self.last_s = s

                            # OpCode 10: Hello -> start heartbeat & identify
                            if op == 10:
                                interval_ms = d.get("heartbeat_interval", 41250)
                                interval_sec = max(5.0, (interval_ms / 1000.0) - 2.0)
                                logger.info("[Discord Gateway] Received Hello, heartbeat every %.1fs", interval_sec)

                                if heartbeat_task and not heartbeat_task.done():
                                    heartbeat_task.cancel()
                                heartbeat_task = asyncio.create_task(self._heartbeat(ws, interval_sec))

                                identify_payload = {
                                    "op": 2,
                                    "d": {
                                        "token": token,
                                        "intents": intents,
                                        "properties": {
                                            "os": "linux",
                                            "browser": "UniversalAgent",
                                            "device": "UniversalAgent",
                                        },
                                    },
                                }
                                await ws.send(json.dumps(identify_payload))
                                logger.info("[Discord Gateway] Sent Identify (OpCode 2).")

                            # OpCode 0: Dispatch Events
                            elif op == 0:
                                if t == "READY":
                                    user_info = d.get("user", {})
                                    self.bot_user_id = user_info.get("id", "")
                                    self.bot_username = user_info.get("username", "")
                                    logger.info(
                                        "[Discord Gateway] 🌟 Bot '%s#%s' (ID: %s) ONLINE & READY!",
                                        self.bot_username,
                                        user_info.get("discriminator", "0"),
                                        self.bot_user_id,
                                    )

                                elif t == "MESSAGE_CREATE":
                                    if self.message_handler:
                                        asyncio.create_task(self._handle_message_create(d))

                            # OpCode 11: Heartbeat ACK
                            elif op == 11:
                                pass

                            # OpCode 7 (Reconnect) or OpCode 9 (Invalid Session)
                            elif op in (7, 9):
                                logger.warning("[Discord Gateway] Server requested reconnect (op=%s)", op)
                                break

                    finally:
                        if heartbeat_task and not heartbeat_task.done():
                            heartbeat_task.cancel()

            except websockets.exceptions.ConnectionClosed as e:
                logger.warning("[Discord Gateway] WebSocket closed: code=%s, reason=%s", e.code, e.reason)
                # Code 4014: Disallowed intent(s) - Fallback to non-privileged
                if e.code == 4014 and self.use_privileged_intents:
                    logger.warning("[Discord Gateway] ⚠️ Disallowed intent 4014: Retrying with basic intents. (Please enable 'Message Content Intent' in Discord Dev Portal -> Bot -> Privileged Gateway Intents)")
                    self.use_privileged_intents = False
            except Exception as e:
                logger.warning("[Discord Gateway] Connection error: %s", e)

            self.is_connected = False
            await asyncio.sleep(5)

    async def _heartbeat(self, ws, interval_sec: float):
        try:
            while True:
                await asyncio.sleep(interval_sec)
                hb = {"op": 1, "d": self.last_s}
                await ws.send(json.dumps(hb))
        except asyncio.CancelledError:
            pass
        except Exception:
            pass

    async def _handle_message_create(self, d: dict):
        author = d.get("author", {})
        if author.get("bot") or author.get("id") == self.bot_user_id:
            return

        user_id = str(author.get("id", ""))
        username = author.get("username", "DiscordUser")
        channel_id = str(d.get("channel_id", ""))
        content = d.get("content", "").strip()
        guild_id = d.get("guild_id")
        msg_id = str(d.get("id", ""))

        is_dm = guild_id is None
        is_mention = (
            f"<@{self.bot_user_id}>" in content
            or f"<@!{self.bot_user_id}>" in content
            or any(u.get("id") == self.bot_user_id for u in d.get("mentions", []))
        )

        if not is_dm and not is_mention:
            return

        # Strip mention from content
        clean_msg = re.sub(r"<@!?" + re.escape(self.bot_user_id) + r">", "", content).strip()
        if not clean_msg and is_mention:
            clean_msg = "在吗？"

        if not clean_msg:
            return

        logger.info("[Discord Gateway] 📩 Received chat from %s (DM=%s): %s", username, is_dm, clean_msg)
        if self.message_handler:
            await self.message_handler(
                channel_id=channel_id,
                user_id=user_id,
                username=username,
                content=clean_msg,
                reply_to_msg_id=msg_id,
            )


# Global Instances
discord_client = DiscordClient()
discord_gateway = DiscordGateway(discord_client)
