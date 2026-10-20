from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Optional

import numpy as np

from config import QWEN_TTS_VARIANT, QWEN_TTS_DEVICE, QWEN_TTS_PRECISION, QWEN_TTS_DEFAULT_VOICE, TTS_SAMPLE_RATE
from tts_base import TTS

log = logging.getLogger("manas.tts.qwen")


class QwenTTS:
    def __init__(
        self,
        model_variant: str = QWEN_TTS_VARIANT,
        device: str = QWEN_TTS_DEVICE,
        precision: str = QWEN_TTS_PRECISION,
        voice: str = QWEN_TTS_DEFAULT_VOICE,
        cache_dir: Optional[Path] = None,
    ):
        self.model_variant = model_variant
        self.device = device if cache_dir is None else device
        self.precision = precision
        self._voice = voice
        self._cache_dir = cache_dir
        self._model = None
        self._lock = threading.Lock()

        self._model_name = f"Qwen/Qwen3-TTS-{model_variant}-CustomVoice"
        self._supported_voices_cache: Optional[list[str]] = None

    def load(self) -> None:
        if self._model is not None:
            return

        try:
            from qwen_tts import QwenTTS as QwenTTSModel
        except ImportError as exc:
            raise RuntimeError("Install qwen-tts package for Qwen3-TTS support") from exc

        log.info("Loading Qwen3-TTS %s on %s (%s)", self.model_variant, self.device, self.precision)

        self._model = QwenTTSModel.from_pretrained(
            self._model_name,
            device=self.device,
            torch_dtype="bfloat16" if self.precision == "bf16" else "float16" if self.precision == "fp16" else "float32",
            cache_dir=str(self._cache_dir) if self._cache_dir else None,
        )

        if hasattr(self._model, "enable_flash_attention"):
            try:
                self._model.enable_flash_attention()
                log.info("Flash attention enabled")
            except Exception:
                log.debug("Flash attention not available")

        self._model.eval()
        self._supported_voices_cache = self._model.get_supported_speakers()
        log.info("Qwen3-TTS loaded. Supported voices: %s", self._supported_voices_cache)

        if self._voice not in self._supported_voices_cache:
            fallback = self._supported_voices_cache[0] if self._supported_voices_cache else self._voice
            log.warning("Voice %r not available, falling back to %r", self._voice, fallback)
            self._voice = fallback

    def warmup(self) -> None:
        self.load()
        _ = list(self.synthesize_streaming("Ready."))[:1]
        log.info("Qwen3-TTS warmup complete")

    def synthesize(self, text: str) -> np.ndarray:
        self.load()
        chunks = list(self.synthesize_streaming(text))
        if not chunks:
            return np.zeros(1, dtype=np.float32)
        audio = np.concatenate(chunks)
        return audio.astype(np.float32)

    def synthesize_streaming(self, text: str):
        self.load()
        if not text.strip():
            return
        try:
            for chunk in self._model.generate(text=text, speaker=self._voice, stream=True):
                yield np.asarray(chunk, dtype=np.float32)
        except Exception as exc:
            log.error("Qwen3-TTS streaming failed: %s", exc)
            raise

    def set_voice(self, voice: str) -> bool:
        self.load()
        if voice not in self.supported_voices:
            log.warning("Unknown TTS voice %r; keeping %r", voice, self._voice)
            return False
        with self._lock:
            self._voice = voice
        return True

    @property
    def voice(self) -> str:
        return self._voice

    @property
    def sample_rate(self) -> int:
        return TTS_SAMPLE_RATE

    @property
    def supported_voices(self) -> list[str]:
        if self._supported_voices_cache is None:
            self.load()
        return self._supported_voices_cache or []