from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Optional

from config import LATENCY_LOGGING

log = logging.getLogger("manas.latency")


@dataclass
class TurnTimings:
    turn_id: int
    end_of_speech: float = 0.0
    stt_start: float = 0.0
    stt_final: float = 0.0
    llm_start: float = 0.0
    llm_first_token: float = 0.0
    first_sentence_ready: float = 0.0
    tts_start: float = 0.0
    tts_first_chunk: float = 0.0
    playback_started: float = 0.0

    def log_summary(self) -> None:
        if not LATENCY_LOGGING:
            return
        stt_ms = (self.stt_final - self.stt_start) * 1000 if self.stt_final and self.stt_start else -1
        llm_ttft_ms = (self.llm_first_token - self.llm_start) * 1000 if self.llm_first_token and self.llm_start else -1
        sentence_ms = (self.first_sentence_ready - self.llm_first_token) * 1000 if self.first_sentence_ready and self.llm_first_token else -1
        tts_ms = (self.tts_first_chunk - self.tts_start) * 1000 if self.tts_first_chunk and self.tts_start else -1
        playback_ms = (self.playback_started - self.tts_first_chunk) * 1000 if self.playback_started and self.tts_first_chunk else -1
        total_ms = (self.playback_started - self.end_of_speech) * 1000 if self.playback_started and self.end_of_speech else -1

        log.info(
            "LATENCY turn=%d | eos->stt=%.1f stt=%.1f llm_ttft=%.1f sentence=%.1f tts=%.1f playback=%.1f | TOTAL=%.1f ms",
            self.turn_id,
            (self.stt_start - self.end_of_speech) * 1000 if self.stt_start and self.end_of_speech else -1,
            stt_ms,
            llm_ttft_ms,
            sentence_ms,
            tts_ms,
            playback_ms,
            total_ms,
        )


class TurnTimer:
    _turn_counter = 0

    def __init__(self):
        TurnTimer._turn_counter += 1
        self.timings = TurnTimings(turn_id=TurnTimer._turn_counter)
        self._stt_started = False
        self._llm_started = False
        self._tts_started = False

    def mark_end_of_speech(self) -> None:
        self.timings.end_of_speech = time.perf_counter()

    def mark_stt_start(self) -> None:
        if not self._stt_started:
            self.timings.stt_start = time.perf_counter()
            self._stt_started = True

    def mark_stt_final(self) -> None:
        self.timings.stt_final = time.perf_counter()

    def mark_llm_start(self) -> None:
        if not self._llm_started:
            self.timings.llm_start = time.perf_counter()
            self._llm_started = True

    def mark_llm_first_token(self) -> None:
        if self.timings.llm_first_token == 0.0:
            self.timings.llm_first_token = time.perf_counter()

    def mark_first_sentence_ready(self) -> None:
        if self.timings.first_sentence_ready == 0.0:
            self.timings.first_sentence_ready = time.perf_counter()

    def mark_tts_start(self) -> None:
        if not self._tts_started:
            self.timings.tts_start = time.perf_counter()
            self._tts_started = True

    def mark_tts_first_chunk(self) -> None:
        if self.timings.tts_first_chunk == 0.0:
            self.timings.tts_first_chunk = time.perf_counter()

    def mark_playback_started(self) -> None:
        if self.timings.playback_started == 0.0:
            self.timings.playback_started = time.perf_counter()

    def log(self) -> None:
        self.timings.log_summary()


@contextmanager
def measure_stage(timer: TurnTimer, stage: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = (time.perf_counter() - start) * 1000
        if LATENCY_LOGGING:
            log.debug("STAGE turn=%d %s=%.1f ms", timer.timings.turn_id, stage, elapsed)