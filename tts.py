import os
import uuid
import time
import base64
import logging
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
import httpx
import config

logger = logging.getLogger("UniversalAgent.TTS")

# Ensure audio directory exists
config.AUDIO_DIR.mkdir(parents=True, exist_ok=True)


class TTSManager:
    """
    Dual-engine TTS synthesis manager:
    1. Primary: SiliconFlow (硅基流动) Cloud TTS (CosyVoice2 / Fish-Audio)
    2. Fallback: Edge-TTS (Neural Voice, Zero-key required, 100% free high-availability)
    """

    def __init__(self):
        self.api_key = config.SILICONFLOW_API_KEY.strip()
        self.api_url = config.SILICONFLOW_API_URL.strip()
        self.model = config.SILICONFLOW_TTS_MODEL.strip()
        self.voice = config.SILICONFLOW_TTS_VOICE.strip()
        self.edge_voice = config.EDGE_TTS_VOICE.strip()

    async def synthesize(
        self,
        text: str,
        custom_voice: Optional[str] = None,
        speed: float = 1.0,
    ) -> Dict[str, Any]:
        """
        Synthesize speech from text.
        Returns:
            {
                "success": bool,
                "provider": str,
                "audio_path": str,
                "audio_url": str,
                "audio_base64": str,
                "duration_ms": float,
                "error": Optional[str]
            }
        """
        clean_text = text.strip()
        if not clean_text:
            return {"success": False, "error": "Empty text"}

        # Limit text length to prevent excessive billing or timeout
        if len(clean_text) > 300:
            clean_text = clean_text[:300] + "..."

        audio_filename = f"tts_{int(time.time())}_{uuid.uuid4().hex[:8]}.mp3"
        local_path = config.AUDIO_DIR / audio_filename
        relative_url = f"/static/audio/{audio_filename}"

        t0 = time.perf_counter()

        # Step 1: Try SiliconFlow TTS if API key is provided
        if self.api_key:
            try:
                logger.info("Attempting SiliconFlow TTS synthesis: model=%s voice=%s", self.model, custom_voice or self.voice)
                audio_bytes = await self._call_siliconflow(clean_text, custom_voice, speed)
                if audio_bytes:
                    with open(local_path, "wb") as f:
                        f.write(audio_bytes)
                    duration_ms = (time.perf_counter() - t0) * 1000.0
                    return {
                        "success": True,
                        "provider": f"SiliconFlow ({self.model})",
                        "audio_path": str(local_path),
                        "audio_url": relative_url,
                        "audio_base64": base64.b64encode(audio_bytes).decode("utf-8"),
                        "duration_ms": round(duration_ms, 2),
                        "error": None,
                    }
            except Exception as e:
                logger.warning("SiliconFlow TTS failed (%s). Triggering Edge-TTS fallback...", e)

        # Step 2: High-Availability Edge-TTS Fallback (Zero-key required)
        try:
            logger.info("Using Edge-TTS fallback engine: voice=%s", self.edge_voice)
            audio_bytes = await self._call_edge_tts(clean_text, self.edge_voice)
            with open(local_path, "wb") as f:
                f.write(audio_bytes)
            duration_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "success": True,
                "provider": f"Edge-TTS ({self.edge_voice})",
                "audio_path": str(local_path),
                "audio_url": relative_url,
                "audio_base64": base64.b64encode(audio_bytes).decode("utf-8"),
                "duration_ms": round(duration_ms, 2),
                "error": None,
            }
        except Exception as e:
            logger.error("All TTS engines failed: %s", e)
            return {
                "success": False,
                "provider": "None",
                "audio_path": None,
                "audio_url": None,
                "audio_base64": None,
                "duration_ms": 0.0,
                "error": str(e),
            }

    async def _call_siliconflow(
        self,
        text: str,
        custom_voice: Optional[str] = None,
        speed: float = 1.0,
    ) -> bytes:
        """Call SiliconFlow /v1/audio/speech REST API."""
        voice_to_use = custom_voice or self.voice
        payload = {
            "model": self.model,
            "input": text,
            "voice": voice_to_use,
            "response_format": "mp3",
            "sample_rate": 24000,
            "stream": False,
            "speed": speed,
            "gain": 0.0,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient(timeout=25.0) as client:
            resp = await client.post(self.api_url, headers=headers, json=payload)
            if resp.status_code != 200:
                raise RuntimeError(f"SiliconFlow HTTP {resp.status_code}: {resp.text}")
            return resp.content

    async def _call_edge_tts(self, text: str, voice: str) -> bytes:
        """Use edge-tts library to synthesize audio asynchronously."""
        import edge_tts
        communicate = edge_tts.Communicate(text, voice=voice)
        audio_chunks = []
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_chunks.append(chunk["data"])
        if not audio_chunks:
            raise RuntimeError("Edge-TTS returned no audio data")
        return b"".join(audio_chunks)


# Global TTS Instance
tts_manager = TTSManager()
