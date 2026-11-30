import os
import re
import json
import time
import datetime
import base64
import asyncio
import logging
from typing import List, Dict, Any, Tuple, Optional
import httpx
import config
from db import db, cosine_similarity
from tts import tts_manager

logger = logging.getLogger("UniversalAgent.Core")


def sanitize_log_text(text: str) -> str:
    """Redact sensitive API keys or authorization credentials from strings/logs."""
    if not text:
        return ""
    text = re.sub(r"sk-or-v1-[a-zA-Z0-9_\-]{20,}", "sk-or-v1-[REDACTED]", text)
    text = re.sub(r"AQ\.[a-zA-Z0-9_\-]{20,}", "AQ.[REDACTED]", text)
    text = re.sub(r"nvapi-[a-zA-Z0-9_\-]{20,}", "nvapi-[REDACTED]", text)
    text = re.sub(r"(key=|Bearer\s+)[a-zA-Z0-9_\-\.]{20,}", r"\1[REDACTED]", text)
    return text


class AgentService:
    """
    Core Agent Orchestrator:
    - 3-tier model automatic fallback disaster recovery chain
    - Emotion perception & voice trigger detection
    - Long-term fact extraction beyond 10-round sliding window
    - Unified cross-platform context memory management
    """

    def __init__(self):
        self.nvidia_key = config.NVIDIA_API_KEY.strip()
        self.nvidia_base = config.NVIDIA_BASE_URL.rstrip("/")
        self.google_key = config.GOOGLE_API_KEY.strip()
        self.openrouter_key = config.OPENROUTER_API_KEY.strip()
        self.openrouter_base = config.OPENROUTER_BASE_URL.rstrip("/")
        self.last_provider_used: str = ""

    @staticmethod
    def _build_openrouter_provider_config(model_name: str) -> Optional[Dict[str, Any]]:
        """Lock OpenRouter to the configured provider (e.g. relace) for GLM 5.3 Flash models."""
        provider = (config.OPENROUTER_PROVIDER or "").strip()
        if provider and "glm-5.3" in model_name.lower():
            return {
                "order": [provider],
                "only": [provider],
                "allow_fallbacks": config.OPENROUTER_ALLOW_FALLBACKS,
            }
        return None

    # -------------------------------------------------------------
    # 1. Three-tier LLM Fallback & Multimodal Vision Chain
    # -------------------------------------------------------------

    async def _call_nvidia_deepseek(
        self,
        model_name: str,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        temperature: float = config.MODEL_TEMPERATURE,
        max_tokens: int = config.MAX_OUTPUT_TOKENS,
    ) -> str:
        """Call NVIDIA NIM API (DeepSeek-V4.1-Flash) with SSE streaming."""
        if not self.nvidia_key:
            raise RuntimeError("NVIDIA_API_KEY is not configured")

        url = f"{self.nvidia_base}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.nvidia_key}",
            "Accept": "text/event-stream",
            "Content-Type": "application/json",
        }

        formatted_messages = [{"role": "system", "content": system_prompt}]
        for msg in messages:
            formatted_messages.append({
                "role": msg.get("role", "user"),
                "content": str(msg.get("content", ""))
            })

        payload = {
            "model": model_name,
            "messages": formatted_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }

        collected_text = []
        # Fast failover: if NVIDIA NIM is congested (>10s), degrade immediately
        timeout = httpx.Timeout(connect=5.0, read=10.0, write=5.0, pool=5.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream("POST", url, headers=headers, json=payload) as resp:
                if resp.status_code != 200:
                    error_text = await resp.aread()
                    raise RuntimeError(f"NVIDIA NIM HTTP {resp.status_code}: {error_text.decode('utf-8', errors='ignore')}")

                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    line = line.strip()
                    if line.startswith("data:"):
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                            delta = chunk.get("choices", [{}])[0].get("delta", {})
                            content = delta.get("content", "")
                            if content:
                                collected_text.append(content)
                        except Exception:
                            continue

        result = "".join(collected_text).strip()
        if not result:
            raise RuntimeError("NVIDIA NIM returned empty streaming content")
        return result

    async def _call_google_gemini(
        self,
        model_name: str,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        temperature: float = config.MODEL_TEMPERATURE,
        max_tokens: int = config.MAX_OUTPUT_TOKENS,
    ) -> str:
        """Call Google AI Studio REST API."""
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.google_key,
        }
        
        contents = []
        for msg in messages:
            role = "user" if msg.get("role") == "user" else "model"
            contents.append({
                "role": role,
                "parts": [{"text": str(msg.get("content", ""))}]
            })

        payload = {
            "system_instruction": {
                "parts": [{"text": system_prompt}]
            },
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            }
        }

        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(url, json=payload, headers=headers)
            if resp.status_code != 200:
                raise RuntimeError(f"Google Gemini HTTP {resp.status_code}: {sanitize_log_text(resp.text)}")
            data = resp.json()

        candidates = data.get("candidates", [])
        if not candidates:
            raise RuntimeError("Google Gemini returned no candidates")

        parts = candidates[0].get("content", {}).get("parts", [])
        if not parts:
            raise RuntimeError("Google Gemini returned empty parts")

        return parts[0].get("text", "").strip()

    async def _call_openrouter_deepseek(
        self,
        model_name: str,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        temperature: float = config.MODEL_TEMPERATURE,
        max_tokens: int = config.MAX_OUTPUT_TOKENS,
    ) -> str:
        """Call OpenRouter API."""
        url = f"{self.openrouter_base}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.openrouter_key}",
            "HTTP-Referer": f"https://huggingface.co/spaces/{config.SPACE_ID}",
            "X-Title": "UniversalAgentSpace",
            "Content-Type": "application/json",
        }

        formatted_messages = [{"role": "system", "content": system_prompt}]
        for msg in messages:
            formatted_messages.append({
                "role": msg.get("role", "user"),
                "content": str(msg.get("content", ""))
            })

        payload = {
            "model": model_name,
            "messages": formatted_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "reasoning": {"effort": "low"},
        }
        provider_cfg = self._build_openrouter_provider_config(model_name)
        if provider_cfg:
            payload["provider"] = provider_cfg

        async with httpx.AsyncClient(timeout=35.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code != 200:
                raise RuntimeError(f"OpenRouter HTTP {resp.status_code}: {resp.text}")
            data = resp.json()

        actual_provider = data.get("provider", "")
        if actual_provider:
            self.last_provider_used = str(actual_provider)
            logger.info("OpenRouter responded via provider=%s (model=%s)", actual_provider, model_name)

        choices = data.get("choices", [])
        if not choices:
            raise RuntimeError("OpenRouter returned no choices")

        msg_obj = choices[0].get("message", {})
        content = msg_obj.get("content") or ""
        if not content and msg_obj.get("reasoning"):
            content = msg_obj.get("reasoning")
        return content.strip()

    async def _call_openrouter_vision(
        self,
        model_name: str,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        image_urls: List[str],
        temperature: float = config.MODEL_TEMPERATURE,
        max_tokens: int = config.MAX_OUTPUT_TOKENS,
    ) -> str:
        """Call multimodal vision model (e.g. Qwen-2.5-VL / Gemini) on OpenRouter."""
        if not self.openrouter_key:
            raise RuntimeError("OPENROUTER_API_KEY is not configured")

        url = f"{self.openrouter_base}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.openrouter_key}",
            "HTTP-Referer": f"https://huggingface.co/spaces/{config.SPACE_ID}",
            "X-Title": "UniversalAgentSpace",
            "Content-Type": "application/json",
        }

        formatted_messages = [{"role": "system", "content": system_prompt}]
        
        # Add history messages
        history_msgs = messages[:-1] if messages else []
        for msg in history_msgs:
            formatted_messages.append({
                "role": msg.get("role", "user"),
                "content": str(msg.get("content", ""))
            })

        # Format latest message with image payload
        last_msg = messages[-1] if messages else {"role": "user", "content": ""}
        last_text = str(last_msg.get("content", "")).strip()
        clean_prompt = re.sub(r"\[(?:\d+张)?图片(?::\s*[^\]]*)?\]", "", last_text).strip()
        if clean_prompt in ("（发送了一张图片）", "[图片]"):
            clean_prompt = ""

        # Disabled forced image analysis prompt per user request:
        # Do NOT force "请观察并详细分析解读这张图片中的内容与细节。"
        user_content = []
        if clean_prompt:
            user_content.append({"type": "text", "text": clean_prompt})

        for img in image_urls:
            img = img.strip()
            if img:
                user_content.append({"type": "image_url", "image_url": {"url": img}})

        if not user_content:
            user_content = [{"type": "text", "text": " "}]

        formatted_messages.append({
            "role": last_msg.get("role", "user"),
            "content": user_content
        })

        payload = {
            "model": model_name,
            "messages": formatted_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "reasoning": {"effort": "low"},
        }
        provider_cfg = self._build_openrouter_provider_config(model_name)
        if provider_cfg:
            payload["provider"] = provider_cfg

        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code != 200:
                raise RuntimeError(f"OpenRouter Vision HTTP {resp.status_code}: {resp.text}")
            data = resp.json()

        actual_provider = data.get("provider", "")
        if actual_provider:
            self.last_provider_used = str(actual_provider)
            logger.info("OpenRouter Vision responded via provider=%s (model=%s)", actual_provider, model_name)

        choices = data.get("choices", [])
        if not choices:
            raise RuntimeError("OpenRouter Vision returned no choices")

        msg_obj = choices[0].get("message", {})
        content = msg_obj.get("content") or ""
        if not content and msg_obj.get("reasoning"):
            content = msg_obj.get("reasoning")
        return content.strip()

    async def _call_google_gemini_vision(
        self,
        model_name: str,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        image_urls: List[str],
        temperature: float = config.MODEL_TEMPERATURE,
        max_tokens: int = config.MAX_OUTPUT_TOKENS,
    ) -> str:
        """Call Google Gemini multimodal REST API with image inline data or URL."""
        if not self.google_key:
            raise RuntimeError("GOOGLE_API_KEY is not configured")

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.google_key,
        }

        contents = []
        history_msgs = messages[:-1] if messages else []
        for msg in history_msgs:
            role = "user" if msg.get("role") == "user" else "model"
            contents.append({
                "role": role,
                "parts": [{"text": str(msg.get("content", ""))}]
            })

        last_msg = messages[-1] if messages else {"role": "user", "content": ""}
        last_text = str(last_msg.get("content", "")).strip()
        clean_prompt = re.sub(r"\[(?:\d+张)?图片(?::\s*[^\]]*)?\]", "", last_text).strip()
        if clean_prompt in ("（发送了一张图片）", "[图片]"):
            clean_prompt = ""

        user_parts = []
        if clean_prompt:
            user_parts.append({"text": clean_prompt})

        for img in image_urls:
            img = img.strip()
            if not img:
                continue
            if img.startswith("data:image/"):
                try:
                    header, b64_str = img.split(";base64,", 1)
                    mime = header.replace("data:", "")
                    user_parts.append({"inline_data": {"mime_type": mime, "data": b64_str}})
                except Exception as e:
                    logger.warning("Failed parsing base64 image data URL: %s", e)
            else:
                try:
                    async with httpx.AsyncClient(timeout=12.0) as client:
                        img_resp = await client.get(img)
                        if img_resp.status_code == 200:
                            mime = img_resp.headers.get("content-type", "image/jpeg").split(";")[0]
                            b64_str = base64.b64encode(img_resp.content).decode("utf-8")
                            user_parts.append({"inline_data": {"mime_type": mime, "data": b64_str}})
                except Exception as e:
                    logger.warning("Failed downloading image URL for Gemini Vision: %s", e)

        contents.append({"role": "user", "parts": user_parts})

        payload = {
            "system_instruction": {
                "parts": [{"text": system_prompt}]
            },
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            }
        }

        async with httpx.AsyncClient(timeout=35.0) as client:
            resp = await client.post(url, json=payload, headers=headers)
            if resp.status_code != 200:
                raise RuntimeError(f"Google Gemini Vision HTTP {resp.status_code}: {sanitize_log_text(resp.text)}")
            data = resp.json()

        candidates = data.get("candidates", [])
        if not candidates:
            raise RuntimeError("Google Gemini Vision returned no candidates")

        parts = candidates[0].get("content", {}).get("parts", [])
        if not parts:
            raise RuntimeError("Google Gemini Vision returned empty parts")

        return parts[0].get("text", "").strip()

    async def generate_response_with_fallback(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        image_urls: Optional[List[str]] = None,
        force_tier: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> Tuple[str, str, List[str]]:
        """
        Automatic fallback generation with multimodal vision capability:
        - When image_urls is present:
            Vision Tier 1: Qwen-2.5-VL 72B Instruct via OpenRouter
            Vision Tier 2: Gemini 2.0 Flash via OpenRouter
            Vision Tier 3: Direct Google Gemini 2.5 Flash
        - When image_urls is empty (text-only):
            Tier 1: DeepSeek V4.1 Flash 1017 via OpenRouter (Primary - Ultra-fast & zero-wait)
            Tier 2: DeepSeek V4.1 Flash via NVIDIA NIM (Backup)
            Tier 3: DeepSeek V4.1 Flash via OpenRouter (Disaster recovery)
        Returns: (raw_reply, tier_used, error_log)
        """
        temp = temperature if temperature is not None else config.MODEL_TEMPERATURE
        errors = []

        # -------------------------------------------------------------
        # A. Multimodal Vision Route (when images are attached)
        # -------------------------------------------------------------
        if image_urls and len(image_urls) > 0:
            logger.info("Multimodal images detected (%d images). Routing to Vision Pipeline.", len(image_urls))
            # Vision models: DeepSeek supports native temp (1.1), non-DeepSeek models capped at 0.75
            vision_temp = temp if "deepseek" in config.VISION_MODEL.lower() else min(temp, 0.75)

            # Vision Tier 1: OpenRouter Primary Vision Model (DeepSeek V4.1 Flash 1017)
            try:
                logger.info("Attempting Vision Tier 1: %s", config.VISION_MODEL)
                reply = await self._call_openrouter_vision(
                    config.VISION_MODEL,
                    system_prompt,
                    messages,
                    image_urls,
                    temperature=vision_temp,
                )
                return reply, f"Vision Tier 1 ({config.VISION_MODEL})", errors
            except Exception as e:
                err_msg = f"Vision Tier 1 ({config.VISION_MODEL}) failed: {str(e) or repr(e)}"
                logger.warning(err_msg)
                errors.append(err_msg)

            # Vision Tier 2: OpenRouter Secondary Vision Model (Gemini 2.5 Flash)
            try:
                logger.info("Attempting Vision Tier 2: %s", config.VISION_FALLBACK_MODEL)
                reply = await self._call_openrouter_vision(
                    config.VISION_FALLBACK_MODEL,
                    system_prompt,
                    messages,
                    image_urls,
                    temperature=vision_temp,
                )
                return reply, f"Vision Tier 2 ({config.VISION_FALLBACK_MODEL})", errors
            except Exception as e:
                err_msg = f"Vision Tier 2 ({config.VISION_FALLBACK_MODEL}) failed: {str(e) or repr(e)}"
                logger.warning(err_msg)
                errors.append(err_msg)

            # Vision Tier 3: Direct Google Gemini API
            if self.google_key:
                try:
                    logger.info("Attempting Vision Tier 3: Direct Google Gemini 2.0 Flash")
                    reply = await self._call_google_gemini_vision(
                        "gemini-2.0-flash",
                        system_prompt,
                        messages,
                        image_urls,
                        temperature=vision_temp,
                    )
                    return reply, "Vision Tier 3 (Google Gemini)", errors
                except Exception as e:
                    err_msg = sanitize_log_text(f"Vision Tier 3 (Google Gemini) failed: {str(e) or repr(e)}")
                    logger.warning(err_msg)
                    errors.append(err_msg)

            raise RuntimeError(f"All multimodal vision models failed! Errors: {'; '.join(errors)}")

        # -------------------------------------------------------------
        # B. Text-Only Route: Three-tier automatic fallback
        # -------------------------------------------------------------
        # Tier 1: OpenRouter DeepSeek V4.1 Flash 1017 (Highest Priority - Ultra-fast)
        if force_tier in (None, 1):
            try:
                logger.info("Attempting Tier 1 (OpenRouter): %s", config.TIER1_MODEL)
                reply = await self._call_openrouter_deepseek(
                    config.TIER1_MODEL,
                    system_prompt,
                    messages,
                    temperature=temp,
                )
                return reply, f"Tier 1 ({config.TIER1_MODEL})", errors
            except Exception as e:
                err_msg = sanitize_log_text(f"Tier 1 ({config.TIER1_MODEL}) failed: {str(e) or repr(e)}")
                logger.warning(err_msg)
                errors.append(err_msg)
                if force_tier == 1:
                    raise RuntimeError(err_msg)

        # Tier 2: NVIDIA NIM DeepSeek V4.1 Flash (Backup)
        if force_tier in (None, 2):
            try:
                logger.info("Attempting Tier 2 Fallback (NVIDIA NIM): %s", config.TIER2_MODEL)
                reply = await self._call_nvidia_deepseek(
                    config.TIER2_MODEL,
                    system_prompt,
                    messages,
                    temperature=temp,
                )
                return reply, f"Tier 2 ({config.TIER2_MODEL})", errors
            except Exception as e:
                err_msg = sanitize_log_text(f"Tier 2 ({config.TIER2_MODEL}) failed: {str(e) or repr(e)}")
                logger.warning(err_msg)
                errors.append(err_msg)
                if force_tier == 2:
                    raise RuntimeError(err_msg)

        # Tier 3: OpenRouter DeepSeek V4.1 Flash Ultimate Fallback
        if force_tier in (None, 3):
            try:
                logger.info("Attempting Tier 3 Ultimate Fallback (OpenRouter): %s", config.TIER3_MODEL)
                reply = await self._call_openrouter_deepseek(
                    config.TIER3_MODEL,
                    system_prompt,
                    messages,
                    temperature=temp,
                )
                return reply, f"Tier 3 ({config.TIER3_MODEL})", errors
            except Exception as e:
                err_msg = sanitize_log_text(f"Tier 3 ({config.TIER3_MODEL}) failed: {str(e) or repr(e)}")
                logger.warning(err_msg)
                errors.append(err_msg)

                # If Google API Key is configured and alive, optional emergency backup
                if self.google_key:
                    try:
                        logger.info("Attempting Emergency Backup: Google Gemini")
                        gemini_reply = await self._call_google_gemini(
                            "gemini-2.5-flash",
                            system_prompt,
                            messages,
                            temperature=temp,
                        )
                        return gemini_reply, "Emergency Backup (Google Gemini)", errors
                    except Exception as e_gemini:
                        errors.append(sanitize_log_text(f"Emergency Backup Google Gemini failed: {str(e_gemini)}"))

                if force_tier == 3:
                    raise RuntimeError(err_msg)

        raise RuntimeError(f"All model tiers failed! Errors: {'; '.join(errors)}")

    # -------------------------------------------------------------
    # 2. Emotion Perception & Tag Extraction
    # -------------------------------------------------------------

    def parse_emotion_output(self, raw_text: str) -> Tuple[str, bool]:
        """
        Extract emotion / voice trigger instruction from model response.
        Recognizes [VOICE: true/false], [EMOTION: high | voice=true], or JSON format.
        Returns: (cleaned_text, should_trigger_voice)
        """
        if not raw_text:
            return "", False

        text = re.sub(r"<think>[\s\S]*?</think>", "", raw_text, flags=re.IGNORECASE).strip()
        should_voice = False

        # Pattern 1: [VOICE: true/false]
        voice_match = re.search(r"\[VOICE:\s*(true|false|1|0|yes|no)\]", text, re.IGNORECASE)
        if voice_match:
            val = voice_match.group(1).lower()
            if val in ("true", "1", "yes"):
                should_voice = True
            text = re.sub(r"\[VOICE:\s*(true|false|1|0|yes|no)\]", "", text, flags=re.IGNORECASE)

        # Pattern 2: [EMOTION: ... voice=true ...]
        emotion_match = re.search(r"\[EMOTION:[^\]]*voice\s*=\s*(true|false|1|0)[^\]]*\]", text, re.IGNORECASE)
        if emotion_match:
            val = emotion_match.group(1).lower()
            if val in ("true", "1"):
                should_voice = True
            text = re.sub(r"\[EMOTION:[^\]]*\]", "", text, flags=re.IGNORECASE)

        # Pattern 3: JSON format
        json_match = re.search(r"\{[^{}]*\"send_voice\"\s*:\s*(true|false)[^{}]*\}", text, re.IGNORECASE)
        if json_match:
            val = json_match.group(1).lower()
            if val == "true":
                should_voice = True
            text = re.sub(r"\{[^{}]*\"send_voice\"\s*:\s*(true|false)[^{}]*\}", "", text, flags=re.IGNORECASE)

        # Clean trailing artifacts and whitespace
        clean_text = text.strip()
        return clean_text, should_voice

    # -------------------------------------------------------------
    # 2b. Embedding Client (OpenRouter baai/bge-m3, 1024-dim)
    # -------------------------------------------------------------

    async def get_embedding(self, text: str) -> Optional[List[float]]:
        """
        Compute 1024-dim float vector via OpenRouter baai/bge-m3.
        Gracefully degrades to None on timeout or error without blocking chat.
        """
        clean = (text or "").strip()
        if not clean or not self.openrouter_key:
            return None

        url = f"{self.openrouter_base}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.openrouter_key}",
            "HTTP-Referer": f"https://huggingface.co/spaces/{config.SPACE_ID}",
            "X-Title": "UniversalAgentSpace",
            "Content-Type": "application/json",
        }
        payload = {
            "model": "baai/bge-m3",
            "input": clean[:4000],
        }
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.post(url, headers=headers, json=payload)
                if resp.status_code != 200:
                    logger.warning("OpenRouter Embedding HTTP %s: %s", resp.status_code, resp.text[:200])
                    return None
                data = resp.json()
            items = data.get("data", [])
            if not items or not isinstance(items[0].get("embedding"), list):
                return None
            return [float(x) for x in items[0]["embedding"]]
        except Exception as e:
            logger.warning("Embedding fetch degraded gracefully (%s): %s", type(e).__name__, e)
            return None

    async def backfill_missing_embeddings(self, batch_size: int = 25):
        """Smoothly backfill float32 embeddings for historical user_facts where embedding IS NULL."""
        try:
            consecutive_failures = 0
            while True:
                rows = await db.get_facts_missing_embedding(limit=batch_size)
                if not rows:
                    break
                logger.info("Backfilling embeddings for %d historical user_facts...", len(rows))
                updated_in_batch = 0
                for r in rows:
                    vec = await self.get_embedding(r.get("fact", ""))
                    if not vec:
                        await asyncio.sleep(1.5)
                        vec = await self.get_embedding(r.get("fact", ""))
                    if vec:
                        await db.update_fact_embedding(int(r["id"]), vec)
                        consecutive_failures = 0
                        updated_in_batch += 1
                    else:
                        consecutive_failures += 1
                        if consecutive_failures >= 5:
                            logger.warning("Embedding backfill paused after 5 consecutive failures.")
                            return
                    await asyncio.sleep(0.15)
                if len(rows) < batch_size or updated_in_batch == 0:
                    break
            logger.info("Historical user_facts embedding backfill completed.")
        except Exception as e:
            logger.warning("Embedding backfill notice: %s", e)

    async def retrieve_hybrid_facts(
        self,
        master_user_id: str,
        persona_id: str,
        query_text: str,
        semantic_k: int = 7,
        recent_k: int = 4,
    ) -> List[Dict[str, Any]]:
        """
        Layer 2 hybrid retrieval: top 6~8 cosine-similar facts + newest 3~4 facts, deduplicated by id.
        Falls back to latest ORDER BY id DESC if embedding fails.
        """
        all_facts = await db.get_user_facts_with_embeddings(master_user_id, persona_id=persona_id, limit=200)
        if not all_facts:
            return []

        q_vec = await self.get_embedding(query_text)
        if not q_vec:
            return all_facts[:12]

        scored = []
        for f in all_facts:
            f_vec = f.get("embedding_vec")
            if f_vec:
                sim = cosine_similarity(q_vec, f_vec)
                scored.append((sim, f))

        if not scored:
            return all_facts[:12]

        scored.sort(key=lambda x: x[0], reverse=True)
        top_semantic = [item[1] for item in scored[:semantic_k]]
        top_recent = all_facts[:recent_k]

        merged: List[Dict[str, Any]] = []
        seen_ids = set()
        for f in top_semantic + top_recent:
            fid = f.get("id")
            if fid not in seen_ids:
                seen_ids.add(fid)
                merged.append(f)
        return merged

    # -------------------------------------------------------------
    # 3. Long-term Fact Extraction, Semantic Merge & Rolling Summary
    # -------------------------------------------------------------

    async def extract_facts_from_overflow(self, messages: List[Dict[str, Any]]) -> List[str]:
        """
        Distill ONLY permanent, high-value objective facts from overflow messages.
        Strictly filters out greetings, transient emotions, jokes, and prompt traits.
        """
        if not messages:
            return []

        dialogue_snippets = []
        for m in messages:
            role = "用户" if m.get("role") == "user" else "AI助手"
            dialogue_snippets.append(f"{role}: {m.get('content', '')}")
        dialogue_text = "\n".join(dialogue_snippets)

        prompt = (
            "你是一个严谨的长期记忆事实提炼专家。请仔细阅读以下历史对话片段，仅提取真正具备长期参考价值的客观信息。\n\n"
            "严格提炼规则：\n"
            "1. 仅允许提取：用户的客观背景（学历/职业/所在城市/签证/纪念日等）、稳定长期偏好、真实人际关系以及重大生活近况。\n"
            "2. 严禁提取以下内容：\n"
            "   - 纯粹的日常寒暄（如早安、晚安、在吗）\n"
            "   - 瞬时情绪发泄（如“好累”“好烦”“困死了”“气死了”）\n"
            "   - 明显的玩笑、戏言、反话或假设性讨论\n"
            "   - System Prompt 中已经写明的机器人固有设定或双方称呼规则\n"
            "3. 每条事实提炼为一句简明客观陈述（每行一条，以“- ”开头）。\n"
            "4. 若本批对话中没有任何值得长期沉淀的信息，请只回复：NONE\n\n"
            f"【历史对话片段】：\n{dialogue_text}"
        )

        try:
            distill_result, _, _ = await self.generate_response_with_fallback(
                system_prompt="你是一个严格的事实提取助手，只提取长期客观事实，无有效信息时仅输出 NONE。",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
            )
            distill_result = distill_result.strip()
            if not distill_result or distill_result.upper() == "NONE" or distill_result.upper().startswith("NONE\n"):
                return []

            facts = []
            for line in distill_result.split("\n"):
                line = line.strip().lstrip("-*• 123456789.").strip()
                if line and len(line) >= 4 and line.upper() != "NONE":
                    facts.append(line)
            return facts
        except Exception as e:
            logger.warning("Fact extraction failed: %s", e)
            return []

    async def _merge_two_facts(self, old_fact: str, new_fact: str) -> str:
        """Ask GLM 5.3 Flash to merge an existing fact and a new similar/updated fact."""
        prompt = (
            "请将以下“旧事实”与“新事实”合并成一条最新、最准确、不重复的一句话客观陈述。\n"
            "如果两者反映的是状态变更（如搬家、换工作、签证剩余时间变化、待办已完成），请以“新事实”的最新状态为准覆盖旧状态；"
            "如果是补充细节，请自然融合成一句精炼的话。仅输出合并后的一句话，不要有多余解释。\n\n"
            f"旧事实：{old_fact}\n"
            f"新事实：{new_fact}"
        )
        try:
            merged, _, _ = await self.generate_response_with_fallback(
                system_prompt="你是记忆合并助手，只输出合并后的单句事实。",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
            )
            cleaned = merged.strip().lstrip("-*• ").strip()
            return cleaned if cleaned else new_fact
        except Exception as e:
            logger.warning("Fact merge fallback to new fact: %s", e)
            return new_fact

    async def _refresh_dynamic_impression(self, persona_id: str, old_impression: str, recent_facts: List[Dict[str, Any]]):
        """Rewrite <= 200-char dynamic_impression for this persona and reset fact_counter."""
        facts_text = "\n".join(f"- {f['fact']}" for f in recent_facts[:10] if f.get("fact"))
        prompt = (
            "请站在当前智能体角色的视角，结合“旧印象”与“最近新增/更新的10条事实”，重写一段不超过 200 字的【动态活印象】。\n"
            "内容包含：用户性格侧写、近期生活状态与忙闲压力、当前双方关系温度。\n"
            "要求：自然凝练、不超过200字、不要分点列表，直接输出一段话。\n\n"
            f"旧动态印象：{old_impression or '（暂无）'}\n"
            f"最近事实：\n{facts_text}"
        )
        try:
            new_imp, _, _ = await self.generate_response_with_fallback(
                system_prompt="你是角色记忆整理助手，输出不超过200字的连贯自然段。",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.5,
            )
            clean_imp = new_imp.strip()[:220]
            if clean_imp:
                await db.upsert_user_impression(persona_id, dynamic_impression=clean_imp, fact_counter=0)
                logger.info("Refreshed dynamic_impression for persona=%s (%d chars).", persona_id, len(clean_imp))
        except Exception as e:
            logger.warning("Dynamic impression refresh notice: %s", e)

    async def _process_overflow_facts_and_impressions(
        self,
        master_user_id: str,
        persona_id: str,
        overflow_msgs: List[Dict[str, Any]],
    ):
        """Task A: Distill long-term facts, deduplicate/merge via bge-m3 cosine >= 0.82, and refresh impressions."""
        extracted_facts = await self.extract_facts_from_overflow(overflow_msgs)
        if not extracted_facts:
            return

        existing_facts = await db.get_user_facts_with_embeddings(master_user_id, persona_id=persona_id, limit=200)
        existing_lower = {f["fact"].strip().lower() for f in existing_facts}
        changed_count = 0

        for new_fact in extracted_facts:
            new_vec = await self.get_embedding(new_fact)
            best_match = None
            best_sim = 0.0

            if new_vec:
                for ef in existing_facts:
                    ef_vec = ef.get("embedding_vec")
                    if ef_vec:
                        sim = cosine_similarity(new_vec, ef_vec)
                        if sim > best_sim:
                            best_sim = sim
                            best_match = ef

            if best_match and best_sim >= 0.82:
                merged_text = await self._merge_two_facts(best_match["fact"], new_fact)
                merged_vec = (await self.get_embedding(merged_text)) or new_vec
                await db.update_user_fact_with_embedding(int(best_match["id"]), merged_text, merged_vec)
                best_match["fact"] = merged_text
                best_match["embedding_vec"] = merged_vec
                changed_count += 1
                logger.info("Merged similar fact [id=%s, sim=%.3f, persona=%s]: %s", best_match["id"], best_sim, persona_id, merged_text)
            else:
                if new_fact.strip().lower() in existing_lower:
                    continue
                new_id = await db.save_user_fact_with_embedding(
                    master_user_id=master_user_id,
                    persona_id=persona_id,
                    fact=new_fact,
                    embedding_vec=new_vec,
                    category="general",
                    source="auto_extracted",
                )
                existing_lower.add(new_fact.strip().lower())
                existing_facts.insert(0, {"id": new_id, "fact": new_fact, "embedding_vec": new_vec})
                changed_count += 1

        if changed_count > 0:
            new_counter = await db.increment_fact_counter(persona_id, delta=changed_count)
            if new_counter >= 10:
                imp = await db.get_user_impression(persona_id)
                old_dyn = imp.get("dynamic_impression", "") if imp else ""
                await self._refresh_dynamic_impression(persona_id, old_dyn, existing_facts[:10])

    async def _update_rolling_session_summary(self, persona_id: str, overflow_msgs: List[Dict[str, Any]]):
        """Task B: Indepently weave expired sliding-window messages into a 150~200 char rolling summary."""
        old_row = await db.get_session_summary(persona_id)
        old_summary = ""
        if old_row and (old_row.get("summary_text") or "").strip():
            if not self._is_timestamp_expired(old_row.get("updated_at"), hours=12):
                old_summary = old_row["summary_text"].strip()

        dialogue_text = "\n".join(
            f"{'用户' if m.get('role') == 'user' else 'AI'}: {m.get('content', '')}"
            for m in overflow_msgs
        )
        prompt = (
            "请将【旧过渡摘要】与【刚滑出窗口的对话记录】揉合覆盖，重写为一段 **150~200 字以内** 的最新中期过渡摘要。\n"
            "要求：保留正在进行的话题脉络、约定事项与当前情绪基调，防止话题断片；绝不要分点列表，直接输出一段精炼摘要。\n\n"
            f"旧过渡摘要：{old_summary or '（无）'}\n\n"
            f"刚滑出的对话：\n{dialogue_text}"
        )
        try:
            summary_res, _, _ = await self.generate_response_with_fallback(
                system_prompt="你是对话上下文衔接摘要助手，输出严格控制在150~200字以内。",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
            )
            clean_summary = summary_res.strip()[:220]
            if clean_summary:
                await db.upsert_session_summary(persona_id, clean_summary)
                logger.info("Updated rolling session_summary for persona=%s (%d chars).", persona_id, len(clean_summary))
        except Exception as e:
            logger.warning("Rolling session summary update notice: %s", e)

    @staticmethod
    def _is_timestamp_expired(ts_utc_str: Optional[str], hours: int = 12) -> bool:
        """Check whether a UTC SQLite timestamp string is older than `hours` hours."""
        if not ts_utc_str:
            return True
        try:
            clean = str(ts_utc_str).strip().replace("T", " ")[:19]
            dt_utc = datetime.datetime.strptime(clean, "%Y-%m-%d %H:%M:%S").replace(tzinfo=datetime.timezone.utc)
            age_sec = (datetime.datetime.now(datetime.timezone.utc) - dt_utc).total_seconds()
            return age_sec > (hours * 3600)
        except Exception:
            return True

    async def run_background_fact_extraction(self, master_user_id: str, persona_id: str = "assistant"):
        """Run overflow fact extraction/merging and independent rolling summary in parallel."""
        try:
            overflow_msgs = await db.get_unextracted_overflow_messages(
                master_user_id,
                keep_rounds=config.MAX_SLIDING_WINDOW_ROUNDS,
                persona_id=persona_id,
            )
            if len(overflow_msgs) < 2:
                return

            logger.info("Processing %d overflow messages (facts + rolling summary) for persona=%s", len(overflow_msgs), persona_id)
            results = await asyncio.gather(
                self._process_overflow_facts_and_impressions(master_user_id, persona_id, overflow_msgs),
                self._update_rolling_session_summary(persona_id, overflow_msgs),
                return_exceptions=True,
            )
            for idx, r in enumerate(results):
                if isinstance(r, Exception):
                    logger.warning("Overflow sub-task %d notice for persona=%s: %s", idx, persona_id, r)

            msg_ids = [m["id"] for m in overflow_msgs]
            await db.mark_messages_extracted(msg_ids)
        except Exception as e:
            logger.error("Error in background overflow processing: %s", e)

    # -------------------------------------------------------------
    # 4. System Prompt Assembly with Dynamic Facts
    # -------------------------------------------------------------

    @staticmethod
    def _format_time_elapsed_hint(last_created_at_utc: Optional[str]) -> str:
        """Compute a concise, natural time-lapse hint from the previous turn's UTC timestamp."""
        if not last_created_at_utc:
            return "（当前尚未记录更早的跨轮互动时间）"
        try:
            clean_ts = str(last_created_at_utc).strip().replace("T", " ")[:19]
            prev_utc = datetime.datetime.strptime(clean_ts, "%Y-%m-%d %H:%M:%S").replace(tzinfo=datetime.timezone.utc)
            now_utc = datetime.datetime.now(datetime.timezone.utc)
            delta_sec = max(0, int((now_utc - prev_utc).total_seconds()))
            prev_local = prev_utc.astimezone(config.APP_TZ)

            if delta_sec < 600:
                return "（正在连续对话中，距上一条消息仅数秒至数分钟）"
            if delta_sec < 3600:
                return f"（距你与主人上一条互动已过去：约 {delta_sec // 60} 分钟；请自然承接，勿生硬报数）"
            if delta_sec < 86400:
                hrs = delta_sec // 3600
                mins = (delta_sec % 3600) // 60
                return f"（上次互动时间：{prev_local.strftime('%m-%d %H:%M')}，距今已过去约 {hrs} 小时 {mins} 分钟；仅自然感知时间流逝，勿生硬报数）"
            days = delta_sec // 86400
            hrs = (delta_sec % 86400) // 3600
            return f"（上次互动时间：{prev_local.strftime('%Y-%m-%d %H:%M')}，距今已过去 {days} 天 {hrs} 小时；仅自然感知久别重逢，勿生硬报数）"
        except Exception:
            return ""

    def build_system_prompt_with_facts(
        self,
        base_prompt: str,
        facts: List[Dict[str, Any]],
        persona_id: str = "assistant",
        last_interaction_at: Optional[str] = None,
        impression: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Assemble 3-layer System Prompt:
        - Base persona + Tokyo time & time-lapse awareness
        - Layer 1: Pinned user impressions (core_profile + dynamic_impression)
        - Layer 2: Hybrid-retrieved long-term facts (semantic + newest, no 25-cap)
        """
        prompt_parts = [base_prompt.strip()]

        # 0. Real-world Local Time Injection (UTC+9 Tokyo) + Per-persona Time-Lapse Hint
        local_now = config.get_local_now()
        now_str = local_now.strftime("%Y-%m-%d %H:%M:%S")
        weekday_map = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
        weekday_str = weekday_map[local_now.weekday()]
        elapsed_hint = self._format_time_elapsed_hint(last_interaction_at) if last_interaction_at is not None else ""
        elapsed_line = f"\n{elapsed_hint}" if elapsed_hint else ""
        time_section = (
            f"\n\n【现实世界当前基准时间（日本东京时间 UTC+{config.APP_TIMEZONE_OFFSET_HOURS}）】：\n"
            f"{now_str} ({weekday_str}){elapsed_line}\n"
            f"当主人提及“明天”、“后天”、“早上X点”、“X分钟后”等时间意图时，必须基于此基准时间进行精确换算。"
        )
        prompt_parts.append(time_section)

        # Layer 1: Pinned User Impressions (Core Profile + Dynamic Impression)
        if impression:
            core_prof = (impression.get("core_profile") or "").strip()
            dyn_imp = (impression.get("dynamic_impression") or "").strip()
            if core_prof:
                prompt_parts.append(f"\n\n【置顶核心档案（永久底线记忆）】：\n{core_prof}")
            if dyn_imp:
                prompt_parts.append(f"\n\n【当前动态活印象与关系温度】：\n{dyn_imp}")

        # Layer 2: Hybrid-Retrieved Long-Term Facts (Vector Semantic + Recent)
        if facts:
            fact_lines = [f"- {f['fact']}" for f in facts if f.get("fact")]
            if fact_lines:
                facts_section = (
                    "\n\n【关联检索与近期长期记忆（请自然融入日常对话，不要生硬背诵）】：\n"
                    + "\n".join(fact_lines)
                )
                prompt_parts.append(facts_section)

        # 3. Scheduled task & proactive wake-up instructions
        task_instruction = (
            "\n\n【自主定时任务调度与唤醒规范】：\n"
            "当你检测到主人明确要求你设定定时提醒、定时唤醒、定时搜索或周期任务（例如：“明天早上8点提醒我写代码”、“每天自己挑时间给我发两条消息”、“10分钟后叫我”）时：\n"
            "1. 先用符合你当前性格的真实口吻答应主人，让主人安心；\n"
            "2. 紧接着在回答内容的最下方输出专属任务动作代码块（系统后台会自动解析并写入定时数据库，不会显示给主人）：\n"
            "⚠️ 极其重要：`trigger_time` 的年月日必须严格基于上面的【现实世界当前基准时间】换算，绝对禁止使用过往聊天记录中的旧日期！\n"
            "⚠️ 如果主人一次要求设定**多条**定时任务（例如“每天上午一条、傍晚一条”或“每天发两条消息”），你**必须**在下面用 JSON 数组 `[{...}, {...}]` 完整列出**全部条数**的任务，绝不能嘴上答应两条却只写一条！\n"
            "```json:schedule_task\n"
            "[\n"
            "  {\n"
            '    "task_name": "任务简短名称（如：上午催进度消息）",\n'
            '    "task_type": "reminder" 或 "search_digest",\n'
            '    "trigger_time": "YYYY-MM-DD HH:MM:SS（严格按24小时制计算的未来目标触发时间）",\n'
            '    "recurrence": "once" 或 "daily",\n'
            '    "action_payload": {\n'
            '      "remind_message": "到点时你打算对主人说的话或唤醒语",\n'
            '      "query": "如果要搜索请填写搜索词，否则留空字符串"\n'
            "    }\n"
            "  }\n"
            "]\n"
            "```\n"
            "如果主人明确要求关闭、取消或删除之前设定的定时提醒，请用当前人设口吻安抚并答应，并在回答末尾单独输出：\n"
            "```json:cancel_task\n"
            '{"action": "cancel_all", "keyword": ""}\n'
            "```"
        )
        prompt_parts.append(task_instruction)

        # 4. Emotion trigger instructions
        trigger_instruction = (
            "\n\n【情绪感知与语音触发机制规范】：\n"
            "当你感到强烈的情感共鸣、情绪波动（如特别开心、激动、深情、安慰、撒娇、感动等），"
            "或当主人感到疲惫、失落需要温柔声音陪伴时，请在回答的最末尾另起一行单独输出：\n"
            "[VOICE: true]\n"
            "若只是普通日常技术回答、客观事实说明或平静闲聊，请在回答的最末尾另起一行单独输出：\n"
            "[VOICE: false]\n"
            "（注意：该标记必须严格位于回答的最后一行！）"
        )
        prompt_parts.append(trigger_instruction)

        return "\n".join(prompt_parts)

    # -------------------------------------------------------------
    # 5. Full Chat Pipeline Orchestration
    # -------------------------------------------------------------

    async def handle_message(
        self,
        platform: str,
        platform_user_id: str,
        message: str,
        nickname: Optional[str] = None,
        image_urls: Optional[List[str]] = None,
        image_url: Optional[str] = None,
        force_tier: Optional[int] = None,
        force_voice: Optional[bool] = None,
        temperature: Optional[float] = None,
        persona_id: str = "assistant",
    ) -> Dict[str, Any]:
        """
        Main entry point for incoming messages from QQ, WeChat, or Web UI.
        Supports multimodal image inputs, flexible temperature adjustment,
        automatic scheduled task creation, and strict multi-persona memory isolation.
        """
        # Normalize attached images
        final_images: List[str] = list(image_urls or [])
        if image_url and image_url not in final_images:
            final_images.append(image_url)

        # 1. Identity normalization (All platforms map to master 'owner')
        master_user_id = await db.get_or_create_master_user(
            platform,
            platform_user_id,
            nickname=nickname,
        )

        # 2. Save user message to chat_sessions (strictly tagged with persona_id)
        stored_content = message
        if final_images:
            img_tag = f"[图片: {final_images[0]}]" if len(final_images) == 1 else f"[{len(final_images)}张图片: {', '.join(final_images)}]"
            stored_content = f"{img_tag} {message}".strip() if message else img_tag

        await db.save_chat_message(
            master_user_id=master_user_id,
            platform=platform,
            platform_user_id=platform_user_id,
            role="user",
            content=stored_content,
            persona_id=persona_id,
        )

        # 3. Layer 1 + Layer 2: Pinned impressions & hybrid vector/recent long-term facts
        impression = await db.get_user_impression(persona_id)
        facts = await self.retrieve_hybrid_facts(
            master_user_id,
            persona_id=persona_id,
            query_text=stored_content,
            semantic_k=7,
            recent_k=4,
        )

        # 4. Layer 3: Rolling mid-term summary (valid <= 12h) + 20-message sliding window
        history = await db.get_sliding_window_history(
            master_user_id,
            rounds=config.MAX_SLIDING_WINDOW_ROUNDS,
            persona_id=persona_id,
        )
        prev_interaction_ts = history[-2].get("created_at") if len(history) >= 2 else ""

        messages_for_llm = list(history)
        summary_row = await db.get_session_summary(persona_id)
        if summary_row and (summary_row.get("summary_text") or "").strip():
            if self._is_timestamp_expired(summary_row.get("updated_at"), hours=12):
                # Clear expired mid-term summary only; never touch raw chat_sessions
                await db.clear_session_summary(persona_id)
            else:
                messages_for_llm.insert(
                    0,
                    {
                        "role": "system",
                        "content": f"【近期对话过渡摘要（12小时内有效上下文缓冲）】：\n{summary_row['summary_text'].strip()}",
                    },
                )

        # 5. Build 3-layer dynamic system prompt
        base_prompt = config.get_system_prompt(persona_id=persona_id)
        final_system_prompt = self.build_system_prompt_with_facts(
            base_prompt,
            facts,
            persona_id=persona_id,
            last_interaction_at=prev_interaction_ts,
            impression=impression,
        )

        # 6. Call LLM chain (with Multimodal Vision routing if images present)
        effective_temp = temperature if temperature is not None else config.PERSONAS.get(persona_id, {}).get("temperature", config.MODEL_TEMPERATURE)
        raw_reply, model_tier, fallback_errors = await self.generate_response_with_fallback(
            system_prompt=final_system_prompt,
            messages=messages_for_llm,
            image_urls=final_images if final_images else None,
            force_tier=force_tier,
            temperature=effective_temp,
        )

        # 7. Check and parse scheduled task creation intent (supports single dict, JSON array, or multiple code blocks)
        scheduled_task_info = None
        created_tasks_list: List[Dict[str, Any]] = []
        raw_task_blocks = re.findall(r"```json:schedule_task\s*([\s\S]*?)\s*```", raw_reply, re.IGNORECASE)
        if not raw_task_blocks:
            raw_task_blocks = re.findall(r"```json\s*([\{\[][\s\S]*?\"task_name\"[\s\S]*?[\}\]])\s*```", raw_reply, re.IGNORECASE)

        for block in raw_task_blocks:
            try:
                parsed = json.loads(block.strip())
                task_items = parsed if isinstance(parsed, list) else ([parsed] if isinstance(parsed, dict) else [])
                for task_data in task_items:
                    if not isinstance(task_data, dict):
                        continue
                    trigger_t = task_data.get("trigger_time")
                    if not trigger_t:
                        continue
                    task_name = task_data.get("task_name", "定时任务")
                    task_type = task_data.get("task_type", "reminder")
                    recurrence = task_data.get("recurrence", "once")
                    action_payload = task_data.get("action_payload", {})
                    t_id = await db.create_scheduled_task(
                        master_user_id=master_user_id,
                        persona_id=persona_id,
                        platform=platform,
                        platform_user_id=platform_user_id,
                        task_name=task_name,
                        task_type=task_type,
                        trigger_time=trigger_t,
                        recurrence=recurrence,
                        action_payload=action_payload,
                    )
                    info = {
                        "id": t_id,
                        "persona_id": persona_id,
                        "task_name": task_name,
                        "trigger_time": trigger_t,
                        "task_type": task_type,
                    }
                    created_tasks_list.append(info)
                    logger.info("Created scheduled task [id=%d, persona=%s]: %s at %s", t_id, persona_id, task_name, trigger_t)
            except Exception as e:
                logger.warning("Error parsing schedule_task JSON: %s", e)

        if created_tasks_list:
            scheduled_task_info = created_tasks_list[0] if len(created_tasks_list) == 1 else created_tasks_list

        # 7b. Check and parse scheduled task cancellation intent
        cancel_match = re.search(r"```json:cancel_task\s*(\{[\s\S]*?\})\s*```", raw_reply, re.IGNORECASE)
        if cancel_match:
            try:
                cancel_data = json.loads(cancel_match.group(1).strip())
                kw = cancel_data.get("keyword") or None
                cancelled_cnt = await db.cancel_scheduled_tasks(master_user_id, persona_id, keyword=kw)
                logger.info("Cancelled %d scheduled tasks for persona=%s (keyword=%s)", cancelled_cnt, persona_id, kw)
            except Exception as e:
                logger.warning("Error parsing cancel_task JSON: %s", e)

        # Strip task JSON blocks from conversational reply
        clean_reply = re.sub(r"```json:schedule_task[\s\S]*?```", "", raw_reply, flags=re.IGNORECASE)
        clean_reply = re.sub(r"```json:cancel_task[\s\S]*?```", "", clean_reply, flags=re.IGNORECASE)
        clean_reply = re.sub(r"```json\s*[\{\[][\s\S]*?\"task_name\"[\s\S]*?```", "", clean_reply, flags=re.IGNORECASE)

        # 8. Parse emotion & TTS trigger
        clean_reply, should_send_voice = self.parse_emotion_output(clean_reply)
        if force_voice is not None:
            should_send_voice = force_voice

        # 9. Synthesize speech (disabled per user configuration)
        tts_result = None
        should_send_voice = False

        # 10. Save assistant reply to chat_sessions (strictly tagged with persona_id)
        await db.save_chat_message(
            master_user_id=master_user_id,
            platform=platform,
            platform_user_id=platform_user_id,
            role="assistant",
            content=clean_reply,
            emotion_voice=should_send_voice,
            model_tier=model_tier,
            persona_id=persona_id,
        )

        # 11. Asynchronously trigger overflow fact extraction in background for this persona
        asyncio.create_task(self.run_background_fact_extraction(master_user_id, persona_id=persona_id))

        return {
            "master_user_id": master_user_id,
            "persona_id": persona_id,
            "platform": platform,
            "platform_user_id": platform_user_id,
            "reply_text": clean_reply,
            "send_voice": should_send_voice,
            "model_tier": model_tier,
            "provider_used": self.last_provider_used,
            "fallback_errors": fallback_errors,
            "tts_result": tts_result,
            "facts_injected_count": len(facts),
            "history_window_size": len(history),
            "images_processed": len(final_images),
            "scheduled_task_created": scheduled_task_info,
            "time_elapsed_hint": self._format_time_elapsed_hint(prev_interaction_ts),
        }


# Global Agent Service Instance
agent_service = AgentService()
