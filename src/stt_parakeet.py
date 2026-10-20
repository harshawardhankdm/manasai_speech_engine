from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from config import PARAKEET_MODEL, PARAKEET_DEVICE, PARAKEET_PRECISION
from stt_base import STT

log = logging.getLogger("manas.stt.parakeet")


class ParakeetSTT:
    def __init__(
        self,
        model_name: str = PARAKEET_MODEL,
        device: str = PARAKEET_DEVICE,
        precision: str = PARAKEET_PRECISION,
        cache_dir: Optional[Path] = None,
    ):
        self.model_name = model_name
        self.device = device if torch.cuda.is_available() else "cpu"
        self.precision = precision
        self.cache_dir = cache_dir
        self._model = None
        self._tokenizer = None

    def load(self) -> None:
        if self._model is not None:
            return

        try:
            import nemo.collections.asr as nemo_asr
        except ImportError as exc:
            raise RuntimeError("Install nemo-toolkit[asr] for Parakeet support") from exc

        log.info("Loading Parakeet TDT model: %s on %s (%s)", self.model_name, self.device, self.precision)

        self._model = nemo_asr.models.ASRModel.from_pretrained(
            model_name=self.model_name,
            map_location=self.device,
        )

        if self.precision == "fp16" and self.device == "cuda":
            self._model = self._model.half()
        elif self.precision == "bf16" and self.device == "cuda" and torch.cuda.is_bf16_supported():
            self._model = self._model.to(dtype=torch.bfloat16)

        self._model.eval()
        self._model.freeze()
        log.info("Parakeet TDT model loaded")

    def warmup(self) -> None:
        self.load()
        dummy = np.zeros(16000, dtype=np.float32)
        _ = self.transcribe(dummy)
        log.info("Parakeet TDT warmup complete")

    def transcribe(self, audio: np.ndarray) -> str:
        self.load()

        if audio.size == 0:
            return ""

        audio_tensor = torch.from_numpy(audio.astype(np.float32)).unsqueeze(0).to(self.device)

        with torch.no_grad():
            if self.precision in ("fp16", "bf16") and self.device == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16 if self.precision == "fp16" else torch.bfloat16):
                    logits = self._model.forward(input_signal=audio_tensor, input_signal_length=torch.tensor([audio.size], device=self.device))
            else:
                logits = self._model.forward(input_signal=audio_tensor, input_signal_length=torch.tensor([audio.size], device=self.device))

        predictions = torch.argmax(logits, dim=-1)
        decoded = self._model.tokenizer.ids_to_text(predictions[0].cpu().numpy().tolist())

        return decoded.strip()

    def transcribe_partial(self, audio: np.ndarray) -> str:
        return self.transcribe(audio)

    @property
    def sample_rate(self) -> int:
        return 16000