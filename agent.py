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
from db import db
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
            "HTTP-Referer": config.PUBLIC_BASE_URL,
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

        async with httpx.AsyncClient(timeout=35.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code != 200:
                raise RuntimeError(f"OpenRouter HTTP {resp.status_code}: {resp.text}")
            data = resp.json()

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
            "HTTP-Referer": config.PUBLIC_BASE_URL,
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

        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code != 200:
                raise RuntimeError(f"OpenRouter Vision HTTP {resp.status_code}: {resp.text}")
            data = resp.json()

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
    # 3. Long-term Fact Extraction (>10 rounds)
    # -------------------------------------------------------------

    async def extract_facts_from_overflow(self, messages: List[Dict[str, Any]]) -> List[str]:
        """
        Distill permanent facts, preferences, habits, or personal details
        from older conversations that slid out of the 10-round window.
        """
        if not messages:
            return []

        dialogue_snippets = []
        for m in messages:
            role = "用户" if m.get("role") == "user" else "AI助手"
            dialogue_snippets.append(f"{role}: {m.get('content', '')}")
        dialogue_text = "\n".join(dialogue_snippets)

        prompt = (
            "你是一个长期记忆事实提炼专家。请仔细阅读以下历史对话片段，提取关于用户的长期事实、偏好、生活习惯、个人背景或重要信息。\n\n"
            "提炼规则：\n"
            "1. 每条事实提炼为一句话客观陈述（每行一条，以“- ”开头）。\n"
            "2. 仅保留长期有价值的客观事实（例如：“主人是一名Python开发者”、“主人喜欢在晚上喝乌龙茶”、“主人生日是10月24日”）。\n"
            "3. 忽略日常寒暄、临时对话、无意义的闲聊。\n"
            "4. 如果没有任何值得沉淀的长期事实，请仅回复：NONE\n\n"
            f"【历史对话片段】：\n{dialogue_text}"
        )

        try:
            # Use Tier 1 or Tier 2 to distill facts
            distill_result, _, _ = await self.generate_response_with_fallback(
                system_prompt="你是一个专业的事实提取智能助手，必须严格按格式输出事实列表或NONE。",
                messages=[{"role": "user", "content": prompt}],
            )
            distill_result = distill_result.strip()
            if not distill_result or "NONE" in distill_result.upper():
                return []

            facts = []
            for line in distill_result.split("\n"):
                line = line.strip().lstrip("-*• 123456789.").strip()
                if line and len(line) >= 4 and "NONE" not in line.upper():
                    facts.append(line)
            return facts
        except Exception as e:
            logger.warning("Fact extraction failed: %s", e)
            return []

    async def run_background_fact_extraction(self, master_user_id: str, persona_id: str = "assistant"):
        """Asynchronous background worker to process overflow messages strictly for this persona."""
        try:
            overflow_msgs = await db.get_unextracted_overflow_messages(
                master_user_id,
                keep_rounds=config.MAX_SLIDING_WINDOW_ROUNDS,
                persona_id=persona_id,
            )
            if len(overflow_msgs) < 2:
                return

            logger.info("Found %d overflow messages to distill into long-term facts for user: %s (persona: %s)", len(overflow_msgs), master_user_id, persona_id)
            extracted_facts = await self.extract_facts_from_overflow(overflow_msgs)
            if extracted_facts:
                await db.save_user_facts(master_user_id, extracted_facts, category="general", persona_id=persona_id)
                logger.info("Distilled and saved %d new long-term facts for %s: %s", len(extracted_facts), persona_id, extracted_facts)

            # Mark processed
            msg_ids = [m["id"] for m in overflow_msgs]
            await db.mark_messages_extracted(msg_ids)
        except Exception as e:
            logger.error("Error in background fact extraction: %s", e)

    # -------------------------------------------------------------
    # 4. System Prompt Assembly with Dynamic Facts
    # -------------------------------------------------------------

    def build_system_prompt_with_facts(
        self,
        base_prompt: str,
        facts: List[Dict[str, Any]],
        persona_id: str = "assistant",
    ) -> str:
        """
        Dynamically injects real-world time, long-term facts, scheduled task rules,
        and emotion trigger rules into system prompt.
        """
        prompt_parts = [base_prompt.strip()]

        # 1. Real-world Local Time Injection (UTC+9 Tokyo)
        local_now = config.get_local_now()
        now_str = local_now.strftime("%Y-%m-%d %H:%M:%S")
        weekday_map = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
        weekday_str = weekday_map[local_now.weekday()]
        time_section = (
            f"\n\n【现实世界当前基准时间（日本东京时间 UTC+{config.APP_TIMEZONE_OFFSET_HOURS}）】：\n"
            f"{now_str} ({weekday_str})\n"
            f"当主人提及“明天”、“后天”、“早上X点”、“X分钟后”等时间意图时，必须基于此基准时间进行精确换算。"
        )
        prompt_parts.append(time_section)

        # 2. Inject long-term facts (isolated to this persona)
        if facts:
            fact_lines = [f"- {f['fact']}" for f in facts if f.get("fact")]
            if fact_lines:
                facts_section = (
                    "\n\n【已沉淀的主人长期记忆与生活偏好（请自然融入日常对话，不要生硬背诵）】：\n"
                    + "\n".join(fact_lines[:25])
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

        # 3. Retrieve long-term facts strictly isolated to this persona
        facts = await db.get_user_facts(master_user_id, persona_id=persona_id, limit=30)

        # 4. Retrieve exact 10-round sliding window strictly isolated to this persona
        history = await db.get_sliding_window_history(
            master_user_id,
            rounds=config.MAX_SLIDING_WINDOW_ROUNDS,
            persona_id=persona_id,
        )

        # 5. Build dynamic system prompt with persona-specific prompt and facts
        base_prompt = config.get_system_prompt(persona_id=persona_id)
        final_system_prompt = self.build_system_prompt_with_facts(base_prompt, facts, persona_id=persona_id)

        # 6. Call LLM chain (with Multimodal Vision routing if images present)
        effective_temp = temperature if temperature is not None else config.PERSONAS.get(persona_id, {}).get("temperature", config.MODEL_TEMPERATURE)
        raw_reply, model_tier, fallback_errors = await self.generate_response_with_fallback(
            system_prompt=final_system_prompt,
            messages=history,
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
            "fallback_errors": fallback_errors,
            "tts_result": tts_result,
            "facts_injected_count": len(facts),
            "history_window_size": len(history),
            "images_processed": len(final_images),
            "scheduled_task_created": scheduled_task_info,
        }


# Global Agent Service Instance
agent_service = AgentService()
