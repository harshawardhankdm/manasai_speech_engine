from __future__ import annotations

import logging
from pathlib import Path

from config import TTS_PROVIDER
from tts_base import TTS

log = logging.getLogger("manas.tts.factory")


def create_tts(model_dir: Path, voice: str = "", **kwargs) -> TTS:
    provider = TTS_PROVIDER.lower()
    if provider == "qwen":
        from tts_qwen import QwenTTS
        log.info("Creating Qwen3-TTS")
        return QwenTTS(voice=voice or kwargs.get("voice", ""), **kwargs)
    elif provider == "kokoro":
        from tts_kokoro import KokoroTTS, DEFAULT_VOICE
        log.info("Creating Kokoro TTS")
        return KokoroTTS(model_dir, voice=voice or DEFAULT_VOICE)
    else:
        raise ValueError(f"Unknown TTS provider: {TTS_PROVIDER}. Use 'kokoro' or 'qwen'")