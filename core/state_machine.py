from __future__ import annotations

import logging
import threading
import time
from enum import Enum
from typing import Callable, Optional

log = logging.getLogger("manas.state_machine")


class AppState(Enum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    PAUSED = "paused"
    ERROR = "error"


class StateMachine:
    TRANSITIONS = {
        AppState.IDLE: {AppState.LISTENING, AppState.ERROR},
        AppState.LISTENING: {AppState.PAUSED, AppState.THINKING, AppState.ERROR, AppState.IDLE},
        AppState.THINKING: {AppState.LISTENING, AppState.SPEAKING, AppState.ERROR},
        AppState.SPEAKING: {AppState.LISTENING, AppState.ERROR},
        AppState.PAUSED: {AppState.LISTENING, AppState.ERROR},
        AppState.ERROR: {AppState.LISTENING, AppState.IDLE},
    }

    def __init__(
        self,
        initial_state: AppState = AppState.IDLE,
        on_state_change: Optional[Callable[[AppState, AppState], None]] = None,
    ):
        self._state = initial_state
        self._previous_state = initial_state
        self._lock = threading.RLock()
        self._on_state_change = on_state_change
        self._turn_id = 0
        self._last_click_time = 0.0
        self._click_debounce_ms = 250
        self._transitioning = False

    @property
    def state(self) -> AppState:
        with self._lock:
            return self._state

    @property
    def previous_state(self) -> AppState:
        with self._lock:
            return self._previous_state

    def _set_state(self, new_state: AppState, source: str = "") -> bool:
        with self._lock:
            if new_state == self._state:
                return True

            allowed = self.TRANSITIONS.get(self._state, set())
            if new_state not in allowed:
                log.warning(
                    "Invalid transition %s -> %s (source: %s)", self._state.value, new_state.value, source
                )
                return False

            self._previous_state = self._state
            self._state = new_state
            log.debug("State transition: %s -> %s (source: %s)", self._previous_state.value, self._state.value, source)

            if self._on_state_change:
                try:
                    self._on_state_change(self._previous_state, self._state)
                except Exception as exc:
                    log.error("State change callback failed: %s", exc)

            return True

    def next_turn(self) -> str:
        with self._lock:
            self._turn_id += 1
            return f"turn-{self._turn_id}"

    def current_turn(self) -> str:
        with self._lock:
            return f"turn-{self._turn_id}" if self._turn_id > 0 else "turn-0"

    def is_valid_turn(self, turn_id: str) -> bool:
        with self._lock:
            return turn_id == f"turn-{self._turn_id}"

    def debounced_click(self) -> bool:
        now = time.time() * 1000
        with self._lock:
            if now - self._last_click_time < self._click_debounce_ms:
                return False
            self._last_click_time = now
            return True

    def set_transitioning(self, transitioning: bool) -> None:
        with self._lock:
            self._transitioning = transitioning

    def is_transitioning(self) -> bool:
        with self._lock:
            return self._transitioning

    # Public transition methods
    def start_listening(self) -> bool:
        return self._set_state(AppState.LISTENING, "start_listening")

    def pause_listening(self) -> bool:
        return self._set_state(AppState.PAUSED, "pause_listening")

    def stop_speaking(self) -> bool:
        return self._set_state(AppState.LISTENING, "stop_speaking")

    def cancel_thinking(self) -> bool:
        return self._set_state(AppState.LISTENING, "cancel_thinking")

    def start_thinking(self) -> bool:
        return self._set_state(AppState.THINKING, "start_thinking")

    def start_speaking(self) -> bool:
        return self._set_state(AppState.SPEAKING, "start_speaking")

    def set_error(self) -> bool:
        return self._set_state(AppState.ERROR, "set_error")

    def reset_to_idle(self) -> bool:
        return self._set_state(AppState.IDLE, "reset_to_idle")

    # Button action handler
    def handle_button_click(self) -> AppState:
        if not self.debounced_click():
            return self._state

        with self._lock:
            current = self._state

        if current == AppState.LISTENING:
            self.pause_listening()
        elif current == AppState.SPEAKING:
            self.stop_speaking()
        elif current == AppState.THINKING:
            self.cancel_thinking()
        elif current in (AppState.PAUSED, AppState.IDLE, AppState.ERROR):
            self.start_listening()

        return self.state