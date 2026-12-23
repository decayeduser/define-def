"""Always-on-top frameless countdown dialogs for anomaly and new-device PIN challenges."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCloseEvent, QShowEvent
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from bplock.engine.state_machine import ShowChallengePopup, ShowNewDevicePrompt
from bplock.types import ProtectionState
from bplock.ui.theme import TOKENS, build_stylesheet, format_countdown, status_label


def _dialog_copy(action: ShowChallengePopup | ShowNewDevicePrompt) -> tuple[str, str]:
    """Return explicit, punctuation-free header and body copy for a popup action."""
    if isinstance(action, ShowNewDevicePrompt):
        title = status_label(ProtectionState.NEW_DEVICE_PROMPT)
        description = (
            f"A new {action.device_class.value} ({action.device_key.device_id}) "
            "became active while armed. Enter your owner PIN to approve it."
        )
        return title, description

    title = status_label(ProtectionState.CHALLENGE_POPUP)
    description = (
        f"Unusual {action.modality.value} activity detected on {action.device_id}. "
        "Enter your owner PIN to stay unlocked."
    )
    return title, description


class CountdownChallengeDialog(QDialog):
    """Frameless always-on-top PIN challenge dialog that fails closed on dismiss or timeout."""

    def __init__(
        self,
        action: ShowChallengePopup | ShowNewDevicePrompt,
        on_submit_pin: Callable[[str], tuple[bool, int]],
        on_closed_or_timeout: Callable[[], None],
        *,
        start_timer: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._on_submit_pin = on_submit_pin
        self._on_closed_or_timeout = on_closed_or_timeout
        self._seconds_remaining = max(0, int(action.timeout_seconds))
        self._attempts_left = max(0, int(action.max_attempts))
        self._resolved = False

        title, description = _dialog_copy(action)
        self.setObjectName("countdownChallengeDialog")
        self.setWindowTitle(title)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Dialog
        )
        self.setModal(True)
        self.setMinimumWidth(420)
        self.setStyleSheet(
            build_stylesheet()
            + f"""
QDialog#countdownChallengeDialog {{
    background-color: {TOKENS["background"]};
    border: 2px solid {TOKENS["destructive"]};
    border-radius: 0px;
}}
"""
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(12)

        self.header_label = QLabel(title)
        self.header_label.setProperty("heading", True)
        self.header_label.setStyleSheet(
            f"font-size: 20px; color: {TOKENS['status_negative']};"
        )
        layout.addWidget(self.header_label)

        self.description_label = QLabel(description)
        self.description_label.setProperty("muted", True)
        self.description_label.setWordWrap(True)
        layout.addWidget(self.description_label)

        self.countdown_label = QLabel(format_countdown(self._seconds_remaining))
        self.countdown_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.countdown_label.setStyleSheet(
            f"font-family: \"JetBrains Mono\", \"DejaVu Sans Mono\", \"Courier New\", monospace;"
            f" font-size: 36px; font-weight: 700; color: {TOKENS['destructive']};"
            f" background-color: {TOKENS['surface']};"
            f" border: 1px solid {TOKENS['border']}; border-radius: 0px; padding: 10px;"
        )
        layout.addWidget(self.countdown_label)

        self.pin_input = QLineEdit()
        self.pin_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.pin_input.setPlaceholderText("Enter owner PIN")
        self.pin_input.returnPressed.connect(self.submit_pin)
        layout.addWidget(self.pin_input)

        self.attempts_label = QLabel(f"Attempts remaining: {self._attempts_left}")
        self.attempts_label.setProperty("muted", True)
        layout.addWidget(self.attempts_label)

        self.error_label = QLabel("")
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet(f"color: {TOKENS['status_negative']};")
        layout.addWidget(self.error_label)

        button_row = QHBoxLayout()
        button_row.setSpacing(8)
        button_row.addStretch(1)

        self.lock_now_button = QPushButton("Lock Now")
        self.lock_now_button.setProperty("variant", "destructive")
        self.lock_now_button.setAutoDefault(False)
        self.lock_now_button.setDefault(False)
        self.lock_now_button.clicked.connect(self.reject)

        self.submit_button = QPushButton("Verify")
        self.submit_button.setProperty("variant", "primary")
        self.submit_button.setAutoDefault(False)
        self.submit_button.setDefault(False)
        self.submit_button.clicked.connect(self.submit_pin)

        button_row.addWidget(self.lock_now_button)
        button_row.addWidget(self.submit_button)
        layout.addLayout(button_row)

        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self.on_countdown_tick)
        if start_timer:
            self._timer.start()

        self.pin_input.setFocus()

    @property
    def seconds_remaining(self) -> int:
        """Return the remaining countdown time in whole seconds."""
        return self._seconds_remaining

    @property
    def resolved(self) -> bool:
        """Return True once the challenge ended via PIN, lockout, timeout, close, or dismiss."""
        return self._resolved

    def _mark_resolved_and_stop_timer(self) -> None:
        self._resolved = True
        self._timer.stop()

    def _trigger_unresolved_close(self) -> None:
        """Invoke on_closed_or_timeout exactly once if the dialog has not yet resolved."""
        if self._resolved:
            return
        self._mark_resolved_and_stop_timer()
        self._on_closed_or_timeout()

    def dismiss_silently(self) -> None:
        """Stop the timer and close the dialog without invoking on_closed_or_timeout."""
        if self._resolved:
            return
        self._mark_resolved_and_stop_timer()
        super().reject()

    def submit_pin(self) -> bool:
        """Submit the entered PIN, closing silently on success or final failed attempt."""
        if self._resolved:
            return False

        pin = self.pin_input.text()
        if not pin:
            self.error_label.setText("Enter your owner PIN.")
            self.pin_input.setFocus()
            return False

        ok, attempts_left = self._on_submit_pin(pin)
        if ok:
            self.error_label.clear()
            self.pin_input.clear()
            if not self._resolved:
                self._mark_resolved_and_stop_timer()
                self.accept()
            return True

        self._attempts_left = max(0, int(attempts_left))
        self.attempts_label.setText(f"Attempts remaining: {self._attempts_left}")
        self.pin_input.clear()

        if self._attempts_left <= 0:
            # The orchestrator already dispatched LockOS on the final failed attempt.
            if not self._resolved:
                self._mark_resolved_and_stop_timer()
                super().reject()
            return False

        self.error_label.setText("Incorrect PIN. Try again.")
        self.pin_input.setFocus()
        return False

    def on_countdown_tick(self) -> None:
        """Decrement the countdown by one second and lock once it reaches zero."""
        if self._resolved:
            self._timer.stop()
            return

        self._seconds_remaining = max(0, self._seconds_remaining - 1)
        self.countdown_label.setText(format_countdown(self._seconds_remaining))
        if self._seconds_remaining == 0:
            self._trigger_unresolved_close()
            super().reject()

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self.raise_()
        self.activateWindow()
        self.pin_input.setFocus()

    def reject(self) -> None:
        self._trigger_unresolved_close()
        super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:
        self._trigger_unresolved_close()
        super().closeEvent(event)
