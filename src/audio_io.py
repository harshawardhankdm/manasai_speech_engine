from __future__ import annotations

import asyncio
import collections
import threading
from dataclasses import dataclass
from typing import Optional

import numpy as np
import sounddevice as sd

from stt_base import VAD


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    block_size: int = 512
    start_rms: float = 0.012
    stop_rms: float = 0.008
    silence_seconds: float = 0.55
    max_seconds: float = 15.0
    input_device: int | str | None = None
    output_device: int | str | None = None
    vad: Optional[VAD] = None


class AudioIO:
    """Microphone capture, VAD-based endpointing, and interruptible speaker playback."""

    def __init__(self, config: Optional[AudioConfig] = None) -> None:
        self.config = config or AudioConfig()
        self._input: "asyncio.Queue[np.ndarray]" = asyncio.Queue(maxsize=32)
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._playback: "collections.deque[np.ndarray]" = collections.deque()
        self._playback_lock = threading.Lock()
        self._speaking = threading.Event()
        self._input_level = 0.0
        self._output_level = 0.0
        self._input_stream: Optional[sd.InputStream] = None
        self._output_stream: Optional[sd.OutputStream] = None
        self._vad = self.config.vad

    @property
    def user_is_speaking(self) -> bool:
        return self._speaking.is_set()

    def _input_callback(self, data: np.ndarray, frames: int, _time, _status) -> None:
        chunk = np.asarray(data[:, 0], dtype=np.float32).copy()
        level = float(np.sqrt(np.mean(np.square(chunk)) + 1e-12))
        self._input_level = min(1.0, level * 8.0)
        if level >= self.config.start_rms:
            self.flush_playback()
        if self._loop is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._enqueue_input, chunk)

    def _enqueue_input(self, chunk: np.ndarray) -> None:
        try:
            self._input.put_nowait(chunk)
        except asyncio.QueueFull:
            pass

    def _output_callback(self, outdata: np.ndarray, frames: int, _time, _status) -> None:
        outdata.fill(0)
        with self._playback_lock:
            remaining = frames
            offset = 0
            while remaining and self._playback:
                chunk = self._playback[0]
                take = min(remaining, len(chunk))
                outdata[offset:offset + take, 0] = chunk[:take]
                offset += take
                remaining -= take
                if take == len(chunk):
                    self._playback.popleft()
                else:
                    self._playback[0] = chunk[take:]
            self._output_level = min(1.0, float(np.sqrt(np.mean(np.square(outdata)) + 1e-12)) * 8.0)

    def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._input_stream = sd.InputStream(
            samplerate=self.config.sample_rate, channels=1,
            blocksize=self.config.block_size, dtype="float32",
            device=self.config.input_device,
            callback=self._input_callback,
        )
        self._output_stream = sd.OutputStream(
            samplerate=24000, channels=1, blocksize=0, dtype="float32",
            device=self.config.output_device,
            callback=self._output_callback,
        )
        self._input_stream.start()
        self._output_stream.start()

    def stop(self) -> None:
        for stream in (self._input_stream, self._output_stream):
            if stream is not None:
                stream.stop()
                stream.close()
        self._input_stream = self._output_stream = None
        self._loop = None
        self._input_level = self._output_level = 0.0

    @property
    def input_level(self) -> float:
        return self._input_level

    @property
    def output_level(self) -> float:
        return self._output_level

    def flush_playback(self) -> None:
        with self._playback_lock:
            self._playback.clear()

    def queue_audio(self, audio: np.ndarray) -> None:
        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        with self._playback_lock:
            self._playback.append(samples)

    async def capture_utterance(self) -> np.ndarray:
        if self._vad is not None:
            return await self._capture_with_vad()
        return await self._capture_with_rms_vad()

    async def _capture_with_vad(self) -> np.ndarray:
        self._vad.reset()
        pre_roll: list[np.ndarray] = []
        captured: list[np.ndarray] = []
        active = False
        elapsed = 0.0

        while elapsed < self.config.max_seconds:
            chunk = await self._input.get()
            duration = len(chunk) / self.config.sample_rate
            elapsed += duration

            is_speech = self._vad.is_speech(chunk, self.config.sample_rate)

            if not active:
                pre_roll = self._vad.get_pre_roll()
                if is_speech:
                    active = True
                    self._speaking.set()
                    captured.extend(pre_roll)
            else:
                captured.append(chunk)

            if active and self._vad.end_of_speech_detected():
                break

        self._speaking.clear()
        if not captured:
            return np.empty(0, dtype=np.float32)
        return np.concatenate(captured)

    async def _capture_with_rms_vad(self) -> np.ndarray:
        pre_roll: collections.deque[np.ndarray] = collections.deque(maxlen=4)
        captured: list[np.ndarray] = []
        active = False
        silent_for = 0.0
        elapsed = 0.0
        while elapsed < self.config.max_seconds:
            chunk = await self._input.get()
            duration = len(chunk) / self.config.sample_rate
            elapsed += duration
            rms = float(np.sqrt(np.mean(np.square(chunk)) + 1e-12))
            if not active:
                pre_roll.append(chunk)
                if rms >= self.config.start_rms:
                    active = True
                    self._speaking.set()
                    captured.extend(pre_roll)
            else:
                captured.append(chunk)
                silent_for = silent_for + duration if rms < self.config.stop_rms else 0.0
                if silent_for >= self.config.silence_seconds:
                    break
        self._speaking.clear()
        if not captured:
            return np.empty(0, dtype=np.float32)
        return np.concatenate(captured)
