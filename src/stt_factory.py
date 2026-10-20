from __future__ import annotations

import logging
from pathlib import Path

from config import STT_PROVIDER
from stt_base import STT

log = logging.getLogger("manas.stt.factory")


def create_stt(model_dir: Path, **kwargs) -> STT:
    provider = STT_PROVIDER.lower()
    if provider == "parakeet":
        from stt_parakeet import ParakeetSTT
        log.info("Creating Parakeet TDT STT")
        return ParakeetSTT(**kwargs)
    elif provider == "moonshine":
        from stt_moonshine import MoonshineSTT
        log.info("Creating Moonshine STT")
        # Only pass model_name which MoonshineSTT accepts
        model_name = kwargs.get("model_name", "moonshine-tiny")
        return MoonshineSTT(model_dir, model_name=model_name)
    else:
        raise ValueError(f"Unknown STT provider: {STT_PROVIDER}. Use 'moonshine' or 'parakeet'")