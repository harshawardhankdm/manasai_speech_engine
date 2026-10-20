from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np

from config import (
    LLM_MAX_TOKENS,
    LLM_TEMPERATURE,
    LLM_TOP_P,
    LLM_HISTORY_TURNS,
    TTS_SAMPLE_RATE,
    TTS_FIRST_CHUNK_MAX_CHARS,
)
from timing import TurnTimer

log = logging.getLogger("manas.pipeline")


class PipelineState(Enum):
    IDLE = "idle"
    LISTENING = "listening"
    PROCESSING_STT = "processing_stt"
    THINKING = "thinking"
    STREAMING_LLM = "streaming_llm"
    SPEAKING = "speaking"
    PAUSED = "paused"
    ERROR = "error"


@dataclass
class PipelineTurn:
    turn_id: str
    audio: np.ndarray
    start_time: float = field(default_factory=time.perf_counter)
    stt_text: str = ""
    stt_done: bool = False
    llm_sentences: list[str] = field(default_factory=list)
    llm_done: bool = False
    cancelled: bool = False


class PipelineWorker:
    def __init__(
        self,
        stt,
        llm,
        tts,
        audio,
        knowledge,
        state_callback,
        partial_callback,
        final_callback,
        token_callback,
        done_callback,
        tts_started_callback,
        progress_callback,
        level_callback,
        error_callback,
    ):
        self.stt = stt
        self.llm = llm
        self.tts = tts
        self.audio = audio
        self.knowledge = knowledge
        self._state_callback = state_callback
        self._partial_callback = partial_callback
        self._final_callback = final_callback
        self._token_callback = token_callback
        self._done_callback = done_callback
        self._tts_started_callback = tts_started_callback
        self._progress_callback = progress_callback
        self._level_callback = level_callback
        self._error_callback = error_callback

        self._state = PipelineState.IDLE
        self._current_turn: Optional[PipelineTurn] = None
        self._turn_lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._pause_event = threading.Event()
        self._stop_event = threading.Event()
        self._stt_queue: asyncio.Queue = asyncio.Queue(maxsize=1)
        self._llm_queue: asyncio.Queue = asyncio.Queue(maxsize=4)
        self._tts_queue: asyncio.Queue = asyncio.Queue(maxsize=4)
        self._worker_tasks: list[asyncio.Task] = []

    @property
    def state(self) -> PipelineState:
        return self._state

    def _set_state(self, state: PipelineState) -> None:
        self._state = state
        self._state_callback(state.value, state.value.capitalize())

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._worker_tasks = [
            loop.create_task(self._stt_worker()),
            loop.create_task(self._llm_worker()),
            loop.create_task(self._tts_worker()),
            loop.create_task(self._playback_worker()),
        ]

    async def stop(self) -> None:
        self._stop_event.set()
        self._cancel_event.set()
        for task in self._worker_tasks:
            task.cancel()
        await asyncio.gather(*self._worker_tasks, return_exceptions=True)

    def cancel_current(self) -> None:
        self._cancel_event.set()
        with self._turn_lock:
            if self._current_turn:
                self._current_turn.cancelled = True

    def pause(self) -> None:
        self._pause_event.set()
        self._set_state(PipelineState.PAUSED)

    def resume(self) -> None:
        self._pause_event.clear()
        self._cancel_event.clear()
        self._set_state(PipelineState.LISTENING)

    async def _stt_worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                turn = await asyncio.wait_for(self._stt_queue.get(), timeout=0.1)
            except asyncio.TimeoutError:
                continue

            if turn.cancelled:
                continue

            self._set_state(PipelineState.PROCESSING_STT)
            timer = TurnTimer()
            timer.mark_end_of_speech()
            timer.mark_stt_start()

            try:
                text = self.stt.transcribe(turn.audio)
            except Exception as exc:
                log.error("STT failed: %s", exc)
                self._error_callback(str(exc))
                continue

            timer.mark_stt_final()
            turn.stt_text = text
            turn.stt_done = True

            if not text or turn.cancelled:
                self._stt_queue.task_done()
                continue

            self._final_callback(text)
            self._set_state(PipelineState.THINKING)
            timer.mark_llm_start()
            await self._llm_queue.put((turn, timer))

    async def _llm_worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = await asyncio.wait_for(self._llm_queue.get(), timeout=0.1)
            except asyncio.TimeoutError:
                continue

            turn, timer = item
            if turn.cancelled:
                self._llm_queue.task_done()
                continue

            self._set_state(PipelineState.STREAMING_LLM)
            first_sentence = True
            full_reply: list[str] = []

            try:
                system_prompt = self.knowledge.system_prompt(turn.stt_text)
                for sentence in self.llm.stream(turn.stt_text, system_prompt=system_prompt):
                    if turn.cancelled or self._cancel_event.is_set():
                        break

                    if first_sentence:
                        timer.mark_llm_first_token()
                        timer.mark_first_sentence_ready()
                        first_sentence = False

                    turn.llm_sentences.append(sentence)
                    full_reply.append(sentence)

                    for word in sentence.split():
                        if turn.cancelled or self._cancel_event.is_set():
                            break
                        self._token_callback(word + " ")

                    if turn.cancelled or self._cancel_event.is_set():
                        break

                    await self._tts_queue.put((turn, sentence, timer))
                    self._llm_queue.task_done()

            except Exception as exc:
                log.error("LLM failed: %s", exc)
                self._error_callback(str(exc))

            turn.llm_done = True

    async def _tts_worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = await asyncio.wait_for(self._tts_queue.get(), timeout=0.1)
            except asyncio.TimeoutError:
                continue

            turn, sentence, timer = item
            if turn.cancelled or self._cancel_event.is_set():
                self._tts_queue.task_done()
                continue

            self._set_state(PipelineState.SPEAKING)

            try:
                timer.mark_tts_start()
                audio = self.tts.synthesize(sentence)
                timer.mark_tts_first_chunk()

                if turn.cancelled or self._cancel_event.is_set():
                    self._tts_queue.task_done()
                    continue

                if not hasattr(self, '_first_chunk_played'):
                    self._first_chunk_played = True
                    timer.mark_playback_started()
                    timer.log()

                await self.audio.queue_async(audio)
                self._tts_queue.task_done()
                self._progress_callback(len(" ".join(turn.llm_sentences).split()))

            except Exception as exc:
                log.error("TTS failed: %s", exc)
                self._error_callback(str(exc))

    async def _playback_worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                await asyncio.sleep(0.05)
                if self.audio:
                    self._level_callback(self.audio.input_level, self.audio.output_level)
            except Exception:
                pass

    async def process_utterance(self, audio: np.ndarray) -> None:
        if self._pause_event.is_set():
            return

        turn = PipelineTurn(
            turn_id=str(uuid.uuid4())[:8],
            audio=audio,
        )
        self._current_turn = turn
        self._cancel_event.clear()
        await self._stt_queue.put(turn)


class AudioQueueWrapper:
    def __init__(self, audio_io):
        self.audio_io = audio_io
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=8)
        self._playback_task: Optional[asyncio.Task] = None

    async def start(self) -> None:
        self._playback_task = asyncio.create_task(self._playback_loop())

    async def stop(self) -> None:
        if self._playback_task:
            self._playback_task.cancel()
            try:
                await self._playback_task
            except asyncio.CancelledError:
                pass

    async def queue_async(self, audio: np.ndarray) -> None:
        await self._queue.put(audio)

    def flush_playback(self) -> None:
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        self.audio_io.flush_playback()

    async def _playback_loop(self) -> None:
        while True:
            audio = await self._queue.get()
            self.audio_io.queue_audio(audio)
            self._queue.task_done()