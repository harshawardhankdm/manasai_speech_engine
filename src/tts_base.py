from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np


class TTS(Protocol):
    def warmup(self) -> None: ...

    def synthesize(self, text: str) -> np.ndarray: ...

    def synthesize_streaming(self, text: str): ...

    def set_voice(self, voice: str) -> bool: ...

    @property
    def voice(self) -> str: ...

    @property
    def sample_rate(self) -> int: ...

    @property
    def supported_voices(self) -> list[str]: ...