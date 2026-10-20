from __future__ import annotations

import time
import threading
from core.state_machine import StateMachine, AppState


def test_valid_transitions():
    sm = StateMachine()
    assert sm.state == AppState.IDLE

    # IDLE -> LISTENING
    assert sm.start_listening()
    assert sm.state == AppState.LISTENING

    # LISTENING -> PAUSED
    assert sm.pause_listening()
    assert sm.state == AppState.PAUSED

    # PAUSED -> LISTENING
    assert sm.start_listening()
    assert sm.state == AppState.LISTENING

    # LISTENING -> THINKING
    assert sm.start_thinking()
    assert sm.state == AppState.THINKING

    # THINKING -> SPEAKING
    assert sm.start_speaking()
    assert sm.state == AppState.SPEAKING

    # SPEAKING -> LISTENING (stop)
    assert sm.stop_speaking()
    assert sm.state == AppState.LISTENING

    # LISTENING -> IDLE (reset)
    assert sm.reset_to_idle()
    assert sm.state == AppState.IDLE

    # IDLE -> ERROR
    assert sm.set_error()
    assert sm.state == AppState.ERROR

    # ERROR -> LISTENING
    assert sm.start_listening()
    assert sm.state == AppState.LISTENING


def test_invalid_transitions():
    # Can't go IDLE -> THINKING directly
    sm = StateMachine()
    assert not sm.start_thinking()
    assert sm.state == AppState.IDLE

    # Can't go IDLE -> SPEAKING directly
    sm = StateMachine()
    assert not sm.start_speaking()
    assert sm.state == AppState.IDLE

    # Can't go THINKING -> IDLE directly
    sm = StateMachine()
    sm.start_listening()
    sm.start_thinking()
    assert not sm.reset_to_idle()
    assert sm.state == AppState.THINKING

    # Can't go SPEAKING -> IDLE directly
    sm = StateMachine()
    sm.start_listening()
    sm.start_thinking()
    sm.start_speaking()
    assert not sm.reset_to_idle()
    assert sm.state == AppState.SPEAKING

    # Can't go PAUSED -> IDLE directly
    sm = StateMachine()
    sm.start_listening()
    sm.pause_listening()
    assert not sm.reset_to_idle()
    assert sm.state == AppState.PAUSED


def test_button_click_handler():
    sm = StateMachine()

    # IDLE -> LISTENING
    assert sm.handle_button_click() == AppState.LISTENING

    # LISTENING -> PAUSED
    time.sleep(0.3)  # debounce
    assert sm.handle_button_click() == AppState.PAUSED

    # PAUSED -> LISTENING
    time.sleep(0.3)
    assert sm.handle_button_click() == AppState.LISTENING

    # LISTENING -> THINKING (simulate)
    sm.start_thinking()
    time.sleep(0.3)
    assert sm.handle_button_click() == AppState.LISTENING  # cancel

    # LISTENING -> SPEAKING (simulate)
    sm.start_thinking()
    sm.start_speaking()
    time.sleep(0.3)
    assert sm.handle_button_click() == AppState.LISTENING  # stop

    # LISTENING -> ERROR (simulate)
    sm.set_error()
    time.sleep(0.3)
    assert sm.handle_button_click() == AppState.LISTENING  # retry


def test_debounce():
    sm = StateMachine()

    # First click works
    assert sm.handle_button_click() == AppState.LISTENING

    # Immediate second click ignored
    assert sm.handle_button_click() == AppState.LISTENING  # no change

    # After debounce period
    time.sleep(0.3)
    assert sm.handle_button_click() == AppState.PAUSED


def test_turn_ids():
    sm = StateMachine()

    turn1 = sm.next_turn()
    assert turn1 == "turn-1"
    assert sm.current_turn() == "turn-1"
    assert sm.is_valid_turn(turn1)

    turn2 = sm.next_turn()
    assert turn2 == "turn-2"
    assert not sm.is_valid_turn(turn1)  # old turn invalid
    assert sm.is_valid_turn(turn2)


def test_thread_safety():
    sm = StateMachine()
    errors = []

    def worker():
        try:
            for _ in range(100):
                sm.start_listening()
                sm.pause_listening()
                sm.start_listening()
                sm.start_thinking()
                sm.start_speaking()
                sm.stop_speaking()
                sm.reset_to_idle()
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"Thread safety errors: {errors}"


def test_state_change_callback():
    transitions = []

    def on_change(old, new):
        transitions.append((old, new))

    sm = StateMachine(on_state_change=on_change)
    sm.start_listening()
    sm.pause_listening()
    sm.start_listening()

    assert len(transitions) == 3
    assert transitions[0] == (AppState.IDLE, AppState.LISTENING)
    assert transitions[1] == (AppState.LISTENING, AppState.PAUSED)
    assert transitions[2] == (AppState.PAUSED, AppState.LISTENING)


if __name__ == "__main__":
    test_valid_transitions()
    print("✓ Valid transitions")
    test_invalid_transitions()
    print("✓ Invalid transitions rejected")
    test_button_click_handler()
    print("✓ Button click handler")
    test_debounce()
    print("✓ Debounce")
    test_turn_ids()
    print("✓ Turn IDs")
    test_thread_safety()
    print("✓ Thread safety")
    test_state_change_callback()
    print("✓ State change callback")
    print("\nAll tests passed!")