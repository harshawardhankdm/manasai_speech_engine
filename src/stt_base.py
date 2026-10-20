from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np


class STT(Protocol):
    def warmup(self) -> None: ...

    def transcribe(self, audio: np.ndarray) -> str: ...

    def transcribe_partial(self, audio: np.ndarray) -> str: ...

    @property
    def sample_rate(self) -> int: ...


class VAD(Protocol):
    def is_speech(self, audio: np.ndarray, sample_rate: int) -> bool: ...

    def reset(self) -> None: ...