from __future__ import annotations

from pathlib import Path

import numpy as np

from stt_base import STT


class MoonshineSTT:
    def __init__(self, model_dir: Path, model_name: str = "moonshine-tiny") -> None:
        try:
            from moonshine_onnx import MoonshineOnnxModel
        except ImportError as exc:
            raise RuntimeError("Install useful-moonshine-onnx in the project virtual environment.") from exc
        self.model_dir = model_dir
        self.model = MoonshineOnnxModel(str(model_dir), model_name=model_name)

    def warmup(self) -> None:
        self.transcribe(np.zeros(1600, dtype=np.float32))

    def transcribe(self, audio: np.ndarray) -> str:
        if audio.size == 0:
            return ""
        from moonshine_onnx import load_tokenizer
        tokens = self.model.generate(audio.astype(np.float32, copy=False)[None, :])
        return load_tokenizer().decode_batch(tokens)[0].strip()

    def transcribe_partial(self, audio: np.ndarray) -> str:
        return self.transcribe(audio)

    @property
    def sample_rate(self) -> int:
        return 16000
