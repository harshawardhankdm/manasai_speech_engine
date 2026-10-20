from __future__ import annotations

import math
from enum import Enum

from PyQt6.QtCore import QPointF, QPropertyAnimation, QRectF, QTimer, Qt, pyqtProperty, pyqtSignal
from PyQt6.QtGui import QColor, QConicalGradient, QPainter, QRadialGradient
from PyQt6.QtWidgets import QToolTip, QWidget


class AppState(Enum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    PAUSED = "paused"
    ERROR = "error"


STATE_COLORS = {
    AppState.IDLE: ("#1a2a4a", "#0d1a33"),
    AppState.LISTENING: ("#00b9ff", "#005a9e"),
    AppState.THINKING: ("#7c5cff", "#3d1fd4"),
    AppState.SPEAKING: ("#00ff88", "#007a3d"),
    AppState.PAUSED: ("#6a7a9a", "#3a4a6a"),
    AppState.ERROR: ("#ff4757", "#8b1a25"),
}

STATE_ICONS = {
    AppState.IDLE: "●",
    AppState.LISTENING: "🎤",
    AppState.THINKING: "⟳",
    AppState.SPEAKING: "■",
    AppState.PAUSED: "🎤̸",
    AppState.ERROR: "!",
}

STATE_TOOLTIPS = {
    AppState.IDLE: "Click to start listening",
    AppState.LISTENING: "Click to pause",
    AppState.THINKING: "Click to cancel",
    AppState.SPEAKING: "Click to stop",
    AppState.PAUSED: "Click to resume listening",
    AppState.ERROR: "Click to retry",
}


class OrbWidget(QWidget):
    clicked = pyqtSignal()
    state_changed = pyqtSignal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._state = AppState.IDLE
        self._target_state = AppState.IDLE
        self._input = 0.0
        self._output = 0.0
        self._phase = 0.0
        self._dim = 0.62
        self._target_dim = 0.62
        self._scale = 1.0
        self._target_scale = 1.0
        self._ring_progress = 0.0
        self._pressed = False

        self.setMinimumSize(280, 280)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(STATE_TOOLTIPS[self._state])
        self.setAccessibleName("Voice control")
        self.setAccessibleDescription("Click to control voice assistant")

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(16)

        self._anim_timer = QTimer(self)
        self._anim_timer.timeout.connect(self._animate)
        self._anim_timer.start(16)

    def set_state(self, state: str) -> None:
        try:
            new_state = AppState(state)
        except ValueError:
            new_state = AppState.ERROR

        if new_state != self._target_state:
            self._target_state = new_state
            self.setToolTip(STATE_TOOLTIPS.get(new_state, "Click to listen"))
            self.setAccessibleDescription(STATE_TOOLTIPS.get(new_state, "Click to listen"))

    def set_levels(self, input_level: float, output_level: float) -> None:
        self._input, self._output = input_level, output_level

    def _tick(self) -> None:
        self._phase = (self._phase + 0.045) % math.tau
        self.update()

    def _animate(self) -> None:
        if self._state != self._target_state:
            self._state = self._target_state
            self.state_changed.emit(self._state.value)
            self._update_dim_target()
            self.update()

        self._dim += (self._target_dim - self._dim) * 0.15
        self._scale += (self._target_scale - self._scale) * 0.2

        if self._state in (AppState.LISTENING, AppState.SPEAKING):
            self._ring_progress = (self._ring_progress + 0.02) % 1.0

        self.update()

    def _update_dim_target(self) -> None:
        if self._state in (AppState.IDLE, AppState.PAUSED):
            self._target_dim = 0.55
        elif self._state == AppState.ERROR:
            self._target_dim = 0.9
        else:
            self._target_dim = 1.0

    def enterEvent(self, event) -> None:
        self._target_scale = 1.05
        QToolTip.showText(self.mapToGlobal(self.rect().center()), self.toolTip(), self)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._target_scale = 1.0
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed = True
            self._target_scale = 0.95
            self.clicked.emit()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed = False
            self._target_scale = 1.05 if self.underMouse() else 1.0
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event) -> None:
        side = min(self.width(), self.height())
        center = QPointF(self.width() / 2, self.height() / 2)

        level = self._input if self._state == AppState.LISTENING else self._output
        radius = side * (0.25 + 0.04 * math.sin(self._phase) + 0.1 * level)

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        scale_matrix = painter.transform()
        scale_matrix.translate(center.x(), center.y())
        scale_matrix.scale(self._scale, self._scale)
        scale_matrix.translate(-center.x(), -center.y())
        painter.setTransform(scale_matrix)

        # Outer glow ring
        glow_radius = radius * 2.5
        glow = QRadialGradient(center, glow_radius)
        color1, color2 = STATE_COLORS.get(self._state, STATE_COLORS[AppState.IDLE])
        glow.setColorAt(0, QColor(color1))
        glow.setColorAt(0.4, QColor(color2))
        glow.setColorAt(1, QColor(0, 0, 0, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(glow)
        painter.drawEllipse(center, glow_radius, glow_radius)

        # Progress ring (animated when active)
        if self._state in (AppState.LISTENING, AppState.SPEAKING, AppState.THINKING):
            pen_width = max(2, side * 0.015)
            painter.setPen(QColor(255, 255, 255, int(180 * self._dim)))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for i in range(3):
                prog = (self._ring_progress + i * 0.33) % 1.0
                arc_length = 90 * 16
                start_angle = int(prog * 360 * 16)
                painter.drawArc(
                    QRectF(center.x() - radius * 1.3, center.y() - radius * 1.3,
                           radius * 2.6, radius * 2.6),
                    start_angle, arc_length
                )

        # Main orb
        if self._state == AppState.ERROR:
            gradient = QRadialGradient(center, radius)
            gradient.setColorAt(0, QColor("#ff7390"))
            gradient.setColorAt(1, QColor("#76173d"))
        else:
            gradient = QConicalGradient(center, self._phase * 55)
            gradient.setColorAt(0, QColor("#1724e8"))
            gradient.setColorAt(.45, QColor("#078bff"))
            gradient.setColorAt(.72, QColor("#04d5d0"))
            gradient.setColorAt(1, QColor("#1724e8"))

        painter.setOpacity(self._dim)
        painter.setBrush(gradient)
        painter.setPen(QColor(56, 163, 255, int(170 * self._dim)))
        painter.drawEllipse(center, radius, radius)

        # State icon
        self._draw_icon(painter, center, radius)

        painter.end()

    def _draw_icon(self, painter: QPainter, center: QPointF, radius: float) -> None:
        icon = STATE_ICONS.get(self._state, "●")
        font_size = max(24, int(radius * 0.5))
        font = painter.font()
        font.setPointSize(font_size)
        painter.setFont(font)
        painter.setPen(QColor(255, 255, 255, int(230 * self._dim)))

        if self._state == AppState.THINKING:
            # Animated spinner
            painter.save()
            painter.translate(center)
            painter.rotate(self._phase * 180 / math.pi)
            painter.drawText(QRectF(-radius, -radius, radius * 2, radius * 2),
                           Qt.AlignmentFlag.AlignCenter, "⟳")
            painter.restore()
        elif self._state == AppState.LISTENING:
            # Microphone icon
            painter.drawText(QRectF(center.x() - radius, center.y() - radius,
                          radius * 2, radius * 2),
                           Qt.AlignmentFlag.AlignCenter, "🎤")
        elif self._state == AppState.SPEAKING:
            # Stop square
            painter.drawText(QRectF(center.x() - radius, center.y() - radius,
                          radius * 2, radius * 2),
                           Qt.AlignmentFlag.AlignCenter, "■")
        elif self._state == AppState.PAUSED:
            # Mic with slash
            painter.drawText(QRectF(center.x() - radius, center.y() - radius,
                          radius * 2, radius * 2),
                           Qt.AlignmentFlag.AlignCenter, "🎤")
            # Draw slash
            painter.setPen(QColor(255, 100, 100, int(200 * self._dim)))
            painter.drawLine(
                QPointF(center.x() - radius * 0.5, center.y() - radius * 0.5),
                QPointF(center.x() + radius * 0.5, center.y() + radius * 0.5)
            )
        elif self._state == AppState.ERROR:
            painter.drawText(QRectF(center.x() - radius, center.y() - radius,
                          radius * 2, radius * 2),
                           Qt.AlignmentFlag.AlignCenter, "!")
        else:
            # Idle - small dot
            painter.setPen(QColor(100, 180, 255, int(150 * self._dim)))
            painter.drawText(QRectF(center.x() - radius, center.y() - radius,
                          radius * 2, radius * 2),
                           Qt.AlignmentFlag.AlignCenter, "●")