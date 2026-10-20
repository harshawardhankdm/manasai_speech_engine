from __future__ import annotations

import html
from pathlib import Path

import sounddevice as sd
from PyQt6.QtCore import Qt, QEvent, QTimer
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                             QFormLayout, QHBoxLayout, QLabel, QLineEdit,
                             QListWidget, QMainWindow, QPushButton, QTextBrowser,
                             QVBoxLayout, QWidget)

from core.controller import AssistantController
from ui.orb import OrbWidget


class SettingsDialog(QDialog):
    def __init__(self, current: dict, available_voices: list[str], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Manas settings")
        form = QFormLayout(self)
        self.name = QLineEdit(current["name"])
        self.voice = QComboBox()
        self.voice.addItems(available_voices)
        self.voice.setCurrentText(current["voice"])
        self.mic = QComboBox()
        self.speaker = QComboBox()
        self.mic.addItem("Default microphone", None)
        self.speaker.addItem("Default speaker", None)
        for index, device in enumerate(sd.query_devices()):
            if device["max_input_channels"]:
                self.mic.addItem(f"{index}: {device['name']}", index)
            if device["max_output_channels"]:
                self.speaker.addItem(f"{index}: {device['name']}", index)
        self.show_transcript = QCheckBox()
        self.show_transcript.setChecked(current["show_transcript"])
        self.highlight = QCheckBox()
        self.highlight.setChecked(current["highlight"])
        for label, widget in (("Your name", self.name), ("Voice", self.voice),
                              ("Microphone", self.mic), ("Speaker", self.speaker),
                              ("Show live transcript", self.show_transcript),
                              ("Word highlighting", self.highlight)):
            form.addRow(label, widget)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save |
                                   QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def values(self) -> dict:
        return {"name": self.name.text(), "voice": self.voice.currentText(),
                "input_device": self.mic.currentData(), "output_device": self.speaker.currentData(),
                "show_transcript": self.show_transcript.isChecked(),
                "highlight": self.highlight.isChecked()}


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Manas Voice Chat")
        self.resize(980, 820)
        self.settings = {"name": "", "voice": "", "input_device": None,
                         "output_device": None, "show_transcript": True, "highlight": True}
        self.controller = None
        self.state = "idle"
        self.history = []
        self.reply = ""
        self._available_voices = []
        self._build()
        self._load_voices()
        self._start()

    def _load_voices(self) -> None:
        try:
            from config import TTS_PROVIDER
            from tts_factory import create_tts
            from pathlib import Path
            import os
            ROOT = Path(os.environ.get("MANAS_ROOT", Path.home() / "manasai")).expanduser().resolve()
            if TTS_PROVIDER.lower() == "qwen":
                tts = create_tts(ROOT / "models" / "kokoro")
                self._available_voices = tts.supported_voices
            else:
                from tts_kokoro import KokoroTTS
                tts = KokoroTTS(ROOT / "models" / "kokoro")
                self._available_voices = tts.supported_voices
        except Exception:
            self._available_voices = ["am_michael", "af_heart", "af_bella", "am_adam"]
        
        if self.settings["voice"] not in self._available_voices:
            self.settings["voice"] = self._available_voices[0] if self._available_voices else ""

    def _build(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(32, 20, 32, 28)
        header = QHBoxLayout()
        title = QLabel("MANAS")
        title.setObjectName("title")
        header.addWidget(title)
        header.addStretch()
        gear = QPushButton("⚙")
        gear.setObjectName("gear")
        gear.clicked.connect(self._settings)
        header.addWidget(gear)
        outer.addLayout(header)
        rule = QWidget()
        rule.setFixedHeight(1)
        rule.setStyleSheet("background: rgba(143,177,255,35)")
        outer.addWidget(rule)
        self.history_view = QListWidget()
        self.history_view.setVisible(False)
        outer.addWidget(self.history_view)
        outer.addStretch(1)
        self.orb = OrbWidget()
        self.orb.clicked.connect(self._orb_action)
        outer.addWidget(self.orb, alignment=Qt.AlignmentFlag.AlignCenter)
        self.status = QLabel("Idle")
        self.status.setObjectName("status")
        self.status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        outer.addWidget(self.status)
        self.you_label = QLabel("YOU")
        self.you_label.setObjectName("caption")
        self.you_text = QLabel(" ")
        self.you_text.setObjectName("transcript")
        self.you_text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.you_text.setWordWrap(True)
        self.assistant_label = QLabel("ASSISTANT")
        self.assistant_label.setObjectName("caption")
        self.reply_view = QTextBrowser()
        self.reply_view.setObjectName("reply")
        self.reply_view.setMaximumHeight(84)
        self.reply_view.setOpenExternalLinks(False)
        for widget in (self.you_label, self.you_text, self.assistant_label, self.reply_view):
            outer.addWidget(widget)
        outer.addStretch(1)
        controls = QHBoxLayout()
        self.mic_button = QPushButton("●")
        self.history_button = QPushButton("☷")
        self.end_button = QPushButton("×")
        for button in (self.mic_button, self.history_button, self.end_button):
            button.setObjectName("round")
            button.setFixedSize(58, 58)
            controls.addWidget(button)
        self.mic_button.clicked.connect(self._toggle_pause)
        self.history_button.clicked.connect(lambda: self.history_view.setVisible(not self.history_view.isVisible()))
        self.end_button.clicked.connect(self._interrupt)
        pill = QWidget()
        pill.setObjectName("pill")
        pill.setLayout(controls)
        outer.addWidget(pill, alignment=Qt.AlignmentFlag.AlignCenter)
        shortcut = QShortcut(QKeySequence(Qt.Key.Key_Space), self)
        shortcut.activated.connect(self._orb_action)
        self.setStyleSheet("""
            QWidget#root { background: qlineargradient(y1:0,y2:1,stop:0 #040b21,stop:.55 #071637,stop:1 #020817); }
            QLabel#title { color:#eaf1ff; font-size:15px; font-weight:700; letter-spacing:2px; }
            QLabel#status { color:#d8e7ff; font-size:14px; font-weight:600; }
            QLabel#caption { color:#6680ae; font-size:10px; font-weight:700; letter-spacing:2px; }
            QLabel#transcript { color:#fff; font-size:19px; font-style:italic; }
            QTextBrowser#reply { background:transparent; border:0; color:#fff; font-size:19px; padding:0 20px; }
            QPushButton#gear { background:transparent; color:#d9e6ff; border:0; font-size:22px; }
            QWidget#pill { background:rgba(44,73,137,150); border:1px solid rgba(170,205,255,130); border-radius:38px; padding:8px 12px; }
            QPushButton#round { background:#2f4b83; color:white; border:0; border-radius:29px; font-size:25px; }
            QPushButton#round:hover { background:#4165aa; }
            QListWidget { background:rgba(2,8,23,180); color:#dce8ff; border:1px solid #233c70; border-radius:12px; padding:8px; }
        """)

    def _connect_controller(self, controller: AssistantController) -> None:
        controller.state_changed.connect(self._state_changed)
        controller.stt_partial.connect(lambda text: self._set_you(text, True))
        controller.stt_final.connect(lambda text: self._set_you(text, False))
        controller.llm_token.connect(self._append_reply)
        controller.llm_done.connect(self._reply_done)
        controller.tts_progress.connect(self._tts_progress)
        controller.audio_level.connect(self.orb.set_levels)
        controller.voice_changed.connect(self._voice_changed)
        controller.error.connect(self._error)

    def _start(self) -> None:
        runtime = {key: self.settings[key] for key in
                   ("name", "voice", "input_device", "output_device")}
        self.controller = AssistantController(**runtime)
        self._connect_controller(self.controller)
        self.controller.start()

    def _state_changed(self, state: str, text: str) -> None:
        self.state = state
        self.orb.set_state(state)
        self.status.setText(state.capitalize() if state != "error" else text)
        if state == "thinking":
            self.reply = ""
            self.reply_view.clear()

    def _set_you(self, text: str, partial: bool) -> None:
        if not self.settings["show_transcript"]:
            return
        self.you_text.setText(text or " ")
        self.you_text.setStyleSheet("font-style: italic; color: #8aa0c5;" if partial else "")

    def _append_reply(self, text: str) -> None:
        self.reply += text
        self._render_reply()

    def _render_reply(self, spoken_words: int | None = None) -> None:
        words = self.reply.split()
        html_words = []
        for index, word in enumerate(words):
            color = "#758bb1" if spoken_words is not None and index < spoken_words else "#f7f9ff"
            html_words.append(f'<span style="color:{color}">{html.escape(word)}</span>')
        self.reply_view.setHtml(" ".join(html_words))

    def _tts_progress(self, spoken_words: int) -> None:
        if self.settings["highlight"]:
            self._render_reply(spoken_words)

    def _reply_done(self, full_text: str) -> None:
        self.reply = full_text
        self._render_reply()
        self.history.append((self.you_text.text(), full_text))
        self.history_view.addItem(f"You: {self.you_text.text()}\nAssistant: {full_text}")

    def _error(self, message: str) -> None:
        self.state = "error"
        self.orb.set_state("error")
        self.status.setText(message)

    def _voice_changed(self, voice: str) -> None:
        self.settings["voice"] = voice

    def _interrupt(self) -> None:
        if self.controller:
            self.controller.interrupt()
            self._state_changed("listening", "Listening")

    def _toggle_pause(self) -> None:
        if self.controller:
            paused = self.state != "paused"
            self.controller.set_paused(paused)

    def _orb_action(self) -> None:
        if self.state in ("speaking", "thinking"):
            self._interrupt()
        elif self.state == "listening":
            self._toggle_pause()
        else:
            if self.controller:
                self.controller.restart_listening()

    def _settings(self) -> None:
        dialog = SettingsDialog(self.settings, self._available_voices, self)
        if not dialog.exec():
            return
        values = dialog.values()
        previous_voice = self.settings["voice"]
        restart = any(values[key] != self.settings[key]
                      for key in ("name", "input_device", "output_device"))
        self.settings.update(values)
        if restart:
            if self.controller:
                self.controller.stop()
            self._start()
        elif self.controller and values["voice"] != previous_voice:
            self.controller.set_voice(values["voice"])

    def closeEvent(self, event) -> None:
        if self.controller:
            self.controller.stop()
        event.accept()
