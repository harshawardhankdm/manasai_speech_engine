from __future__ import annotations

import logging
import threading
from pathlib import Path

import numpy as np

from tts_base import TTS

log = logging.getLogger("manas.tts.kokoro")

DEFAULT_VOICE = "am_michael"


class KokoroTTS:
    def __init__(self, model_dir: Path, voice: str = DEFAULT_VOICE) -> None:
        try:
            from kokoro_onnx import Kokoro
        except ImportError as exc:
            raise RuntimeError("Install kokoro-onnx in the project virtual environment.") from exc
        model = next(model_dir.glob("*.onnx"), None)
        voices = next(model_dir.glob("*voices*.bin"), None) or next(model_dir.glob("*.bin"), None)
        if model is None or voices is None:
            raise FileNotFoundError(f"Kokoro ONNX model and voice pack are required in {model_dir}")
        self.kokoro = Kokoro(str(model), str(voices))
        self._voice_lock = threading.Lock()
        self._voice = self._fallback_voice(voice)

    def _fallback_voice(self, voice: str) -> str:
        available = self.kokoro.get_voices()
        if voice in available:
            return voice
        fallback = available[0] if available else voice
        log.warning("TTS voice %r is not available; falling back to %r", voice, fallback)
        return fallback

    def set_voice(self, voice: str) -> bool:
        """Switch voice at runtime. Keeps the current voice and returns False if unknown."""
        if voice not in self.kokoro.get_voices():
            log.warning("Unknown TTS voice %r; keeping %r", voice, self._voice)
            return False
        with self._voice_lock:
            self._voice = voice
        return True

    def warmup(self) -> None:
        self.synthesize("Ready.")

    def synthesize(self, text: str) -> np.ndarray:
        with self._voice_lock:
            voice = self._voice
        audio, sample_rate = self.kokoro.create(text, voice)
        if sample_rate != 24000:
            raise RuntimeError(f"Expected Kokoro output at 24 kHz, got {sample_rate}")
        return np.asarray(audio, dtype=np.float32)

    def synthesize_streaming(self, text: str):
        yield self.synthesize(text)

    @property
    def voice(self) -> str:
        return self._voice

    @property
    def sample_rate(self) -> int:
        return 24000

    @property
    def supported_voices(self) -> list[str]:
        return self.kokoro.get_voices()
