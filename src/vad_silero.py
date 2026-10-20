from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

from config import VAD_CHUNK_MS, VAD_SILENCE_MS, VAD_PRE_ROLL_MS
from stt_base import VAD

log = logging.getLogger("manas.vad")


class SileroVAD:
    def __init__(
        self,
        sample_rate: int = 16000,
        silence_ms: int = VAD_SILENCE_MS,
        pre_roll_ms: int = VAD_PRE_ROLL_MS,
        chunk_ms: int = VAD_CHUNK_MS,
        threshold: float = 0.5,
        device: str = "cuda",
    ):
        self.sample_rate = sample_rate
        self.silence_ms = silence_ms
        self.pre_roll_ms = pre_roll_ms
        self.chunk_ms = chunk_ms
        self.threshold = threshold
        self.device = device if torch.cuda.is_available() else "cpu"

        self.chunk_size = int(sample_rate * chunk_ms / 1000)
        self.silence_chunks = max(1, int(silence_ms / chunk_ms))
        self.pre_roll_chunks = max(1, int(pre_roll_ms / chunk_ms))

        self._model = None
        self._utils = None
        self._state = None
        self._silence_count = 0
        self._triggered = False
        self._pre_roll_buffer: list[np.ndarray] = []

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            model, utils = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                trust_repo=True,
                verbose=False,
            )
            self._model = model.to(self.device).eval()
            self._utils = utils
            self._state = torch.zeros(2, 1, 128, device=self.device)
            log.info("Silero VAD loaded on %s", self.device)
        except Exception as exc:
            log.error("Failed to load Silero VAD: %s", exc)
            raise

    def reset(self) -> None:
        self._silence_count = 0
        self._triggered = False
        self._pre_roll_buffer.clear()
        if self._state is not None:
            self._state.zero_()

    def is_speech(self, audio: np.ndarray, sample_rate: int) -> bool:
        if self._model is None:
            self.load()

        if sample_rate != self.sample_rate:
            raise ValueError(f"Expected {self.sample_rate} Hz, got {sample_rate}")

        if audio.size == 0:
            return False

        if audio.size < self.chunk_size:
            audio = np.pad(audio, (0, self.chunk_size - audio.size))
        elif audio.size > self.chunk_size:
            audio = audio[:self.chunk_size]

        tensor = torch.from_numpy(audio.astype(np.float32)).unsqueeze(0).to(self.device)

        with torch.no_grad():
            speech_prob, self._state = self._model(tensor, self.sample_rate, self._state)

        is_speech = speech_prob.item() > self.threshold

        if is_speech:
            self._silence_count = 0
            self._triggered = True
        elif self._triggered:
            self._silence_count += 1

        self._pre_roll_buffer.append(audio.copy())
        if len(self._pre_roll_buffer) > self.pre_roll_chunks:
            self._pre_roll_buffer.pop(0)

        return is_speech

    def get_pre_roll(self) -> list[np.ndarray]:
        return self._pre_roll_buffer.copy()

    def end_of_speech_detected(self) -> bool:
        return self._triggered and self._silence_count >= self.silence_chunks

    @property
    def triggered(self) -> bool:
        return self._triggered