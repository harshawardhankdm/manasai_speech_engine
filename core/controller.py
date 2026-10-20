from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
import uuid
from pathlib import Path

from PyQt6.QtCore import QObject, QThread, pyqtSignal, pyqtSlot

from config import (
    STT_PROVIDER,
    TTS_PROVIDER,
    PARAKEET_MODEL,
    PARAKEET_DEVICE,
    PARAKEET_PRECISION,
    QWEN_TTS_VARIANT,
    QWEN_TTS_DEVICE,
    QWEN_TTS_PRECISION,
    VAD_SILENCE_MS,
    VAD_PRE_ROLL_MS,
    VAD_CHUNK_MS,
    LLM_MAX_TOKENS,
)
from timing import TurnTimer

ROOT = Path(os.environ.get("MANAS_ROOT", Path.home() / "manasai")).expanduser().resolve()

log = logging.getLogger("manas.controller")


class PipelineState:
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    PAUSED = "paused"
    ERROR = "error"


class AssistantWorker(QObject):
    state_changed = pyqtSignal(str, str)
    stt_partial = pyqtSignal(str)
    stt_final = pyqtSignal(str)
    llm_token = pyqtSignal(str)
    llm_done = pyqtSignal(str)
    tts_started = pyqtSignal()
    tts_progress = pyqtSignal(int)
    audio_level = pyqtSignal(float, float)
    voice_changed = pyqtSignal(str)
    error = pyqtSignal(str)
    stopped = pyqtSignal()

    def __init__(
        self,
        name: str = "",
        voice: str = "",
        input_device: int | str | None = None,
        output_device: int | str | None = None,
    ) -> None:
        super().__init__()
        self.name = name.strip()
        self.voice = voice
        self.input_device = input_device
        self.output_device = output_device
        self._stop = threading.Event()
        self._cancel = threading.Event()
        self._paused = threading.Event()
        self._turn_id = 0
        self._current_turn_id = ""
        self.audio = None
        self.tts = None
        self.stt = None
        self.llm = None
        self.vad = None
        self._knowledge = None

    @pyqtSlot()
    def run(self) -> None:
        asyncio.run(self._run())

    async def _run(self) -> None:
        try:
            from audio_io import AudioConfig, AudioIO
            from llm_qwen import QwenLLM
            from core.knowledge import KnowledgeBase
            from stt_factory import create_stt
            from tts_factory import create_tts
            from vad_silero import SileroVAD

            self.state_changed.emit(PipelineState.THINKING, "Warming up…")
            self._knowledge = KnowledgeBase.load(ROOT / "data" / "knowledge")

            # Create STT
            stt_model_name = PARAKEET_MODEL if STT_PROVIDER.lower() == "parakeet" else "moonshine-tiny"
            self.stt = create_stt(
                ROOT / "models" / "moonshine",
                model_name=stt_model_name,
                device=PARAKEET_DEVICE,
                precision=PARAKEET_PRECISION,
            )

            # Create VAD for Parakeet
            if STT_PROVIDER.lower() == "parakeet":
                self.vad = SileroVAD(
                    sample_rate=self.stt.sample_rate,
                    silence_ms=VAD_SILENCE_MS,
                    pre_roll_ms=VAD_PRE_ROLL_MS,
                    chunk_ms=VAD_CHUNK_MS,
                    device=PARAKEET_DEVICE,
                )
                self.vad.load()

            # Create LLM
            qwen_file = next(
                (p for p in (ROOT / "models" / "qwen").glob("*.gguf")
                 if p.name.lower().endswith("q4_k_m.gguf")),
                None,
            )
            if qwen_file is None:
                raise FileNotFoundError(f"No Q4_K_M model found in {ROOT / 'models' / 'qwen'}")
            self.llm = QwenLLM(
                qwen_file,
                system_prompt=self._knowledge.system_prompt(),
                max_tokens=LLM_MAX_TOKENS,
            )

            # Create TTS
            self.tts = create_tts(
                ROOT / "models" / "kokoro",
                voice=self.voice,
                model_variant=QWEN_TTS_VARIANT,
                device=QWEN_TTS_DEVICE,
                precision=QWEN_TTS_PRECISION,
            )
            self.voice = self.tts.voice

            # Warmup
            self.stt.warmup()
            self.llm.warmup()
            self.tts.warmup()

            # Create AudioIO with VAD if available
            audio_config = AudioConfig(
                input_device=self.input_device,
                output_device=self.output_device,
                vad=self.vad,
            )
            self.audio = AudioIO(audio_config)
            self.audio.start()

            self._listen_message()

            while not self._stop.is_set():
                if self._paused.is_set():
                    await asyncio.sleep(0.05)
                    self._emit_level()
                    continue

                capture = asyncio.create_task(self.audio.capture_utterance())
                while not capture.done() and not self._stop.is_set():
                    self._emit_level()
                    await asyncio.sleep(0.05)
                if self._stop.is_set():
                    capture.cancel()
                    break

                utterance = await capture
                if utterance.size == 0:
                    continue

                # New turn with unique ID
                self._turn_id += 1
                self._current_turn_id = f"{self._turn_id}-{uuid.uuid4().hex[:6]}"
                timer = TurnTimer()
                timer.mark_end_of_speech()

                self.state_changed.emit(PipelineState.THINKING, "Thinking…")

                # STT
                timer.mark_stt_start()
                text = self.stt.transcribe(utterance)
                timer.mark_stt_final()

                if not text:
                    self._listen_message()
                    continue

                self.stt_final.emit(text)
                self._cancel.clear()

                # LLM streaming with sentence-level TTS pipeline
                self.state_changed.emit(PipelineState.SPEAKING, "Speaking…")
                self.tts_started.emit()

                full_reply: list[str] = []
                first_sentence = True
                timer.mark_llm_start()

                system_prompt = self._knowledge.system_prompt(text)
                for sentence in self.llm.stream(text, system_prompt=system_prompt):
                    if self._cancelled():
                        break
                    full_reply.append(sentence)

                    if first_sentence:
                        timer.mark_llm_first_token()
                        timer.mark_first_sentence_ready()
                        first_sentence = False

                    for word in sentence.split():
                        if self._cancelled():
                            break
                        self.llm_token.emit(word + " ")

                    if self._cancelled():
                        break

                    timer.mark_tts_start()
                    audio = self.tts.synthesize(sentence)
                    timer.mark_tts_first_chunk()

                    if self._cancelled():
                        break

                    self.audio.queue_audio(audio)
                    self.tts_progress.emit(len(" ".join(full_reply).split()))
                    self._emit_level()

                timer.mark_playback_started()
                timer.log()

                reply = " ".join(full_reply).strip()
                if reply:
                    self.llm_done.emit(reply)
                self._listen_message()

        except Exception as exc:
            log.exception("Worker error")
            self.error.emit(str(exc))
        finally:
            if self.audio is not None:
                self.audio.stop()
            self.stopped.emit()

    def _listen_message(self) -> None:
        greeting = f"I'm listening, {self.name}…" if self.name else "I'm listening…"
        self.state_changed.emit(PipelineState.LISTENING, greeting)

    def _cancelled(self) -> bool:
        return self._stop.is_set() or self._cancel.is_set()

    def _emit_level(self) -> None:
        if self.audio is not None:
            self.audio_level.emit(self.audio.input_level, self.audio.output_level)

    @pyqtSlot()
    def cancel_llm(self) -> None:
        self._cancel.set()

    @pyqtSlot()
    def stop_tts(self) -> None:
        self._cancel.set()
        if self.audio is not None:
            self.audio.flush_playback()

    @pyqtSlot()
    def restart_listening(self) -> None:
        self._paused.clear()
        self._cancel.clear()
        self.stop_tts()

    @pyqtSlot(bool)
    def set_paused(self, paused: bool) -> None:
        self._paused.set() if paused else self._paused.clear()
        if paused:
            self.state_changed.emit(PipelineState.PAUSED, "Paused")
        else:
            self._listen_message()

    @pyqtSlot(str)
    def set_voice(self, voice: str) -> None:
        if self.tts is None:
            self.voice = voice
            return
        if self.tts.set_voice(voice):
            self.voice = self.tts.voice
            self.voice_changed.emit(self.voice)
        else:
            self.error.emit(f"Unknown TTS voice '{voice}'. Keeping '{self.tts.voice}'.")

    @pyqtSlot()
    def stop(self) -> None:
        self._stop.set()
        self._cancel.set()
        self.stop_tts()


class AssistantController(QObject):
    state_changed = pyqtSignal(str, str)
    stt_partial = pyqtSignal(str)
    stt_final = pyqtSignal(str)
    llm_token = pyqtSignal(str)
    llm_done = pyqtSignal(str)
    tts_started = pyqtSignal()
    tts_progress = pyqtSignal(int)
    audio_level = pyqtSignal(float, float)
    voice_changed = pyqtSignal(str)
    error = pyqtSignal(str)
    finished = pyqtSignal()

    def __init__(self, **settings) -> None:
        super().__init__()
        self.thread = QThread(self)
        self.worker = AssistantWorker(**settings)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        for name in ("state_changed", "stt_partial", "stt_final", "llm_token",
                     "llm_done", "tts_started", "tts_progress", "audio_level",
                     "voice_changed", "error"):
            getattr(self.worker, name).connect(getattr(self, name))
        self.worker.stopped.connect(self.finished)

    def start(self) -> None:
        self.thread.start()

    def interrupt(self) -> None:
        self.worker.stop_tts()
        self.worker.cancel_llm()

    def set_paused(self, paused: bool) -> None:
        self.worker.set_paused(paused)

    def set_voice(self, voice: str) -> None:
        self.worker.set_voice(voice)

    def restart_listening(self) -> None:
        self.worker.restart_listening()

    def stop(self) -> None:
        self.worker.stop()
        self.thread.quit()
        self.thread.wait()