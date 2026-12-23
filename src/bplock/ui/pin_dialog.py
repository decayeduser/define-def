"""First-run owner PIN setup dialog and reusable PIN verification dialog."""

from __future__ import annotations

import math
from collections.abc import Callable

from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from bplock.ui.theme import TOKENS, build_stylesheet


def _create_header_labels(title: str, subtitle: str) -> tuple[QLabel, QLabel]:
    """Create branded heading and muted subtitle labels for a modal dialog."""
    heading = QLabel(title)
    heading.setProperty("heading", True)
    heading.setStyleSheet("font-size: 18px;")

    description = QLabel(subtitle)
    description.setProperty("muted", True)
    description.setWordWrap(True)
    return heading, description


def _create_password_input(placeholder: str) -> QLineEdit:
    """Create a masked password QLineEdit with consistent placeholder copy."""
    field = QLineEdit()
    field.setEchoMode(QLineEdit.EchoMode.Password)
    field.setPlaceholderText(placeholder)
    return field


def _create_error_label() -> QLabel:
    """Create an inline error QLabel styled with the brand negative token."""
    label = QLabel("")
    label.setWordWrap(True)
    label.setStyleSheet(f"color: {TOKENS['status_negative']};")
    return label


def _create_button_row(
    dialog: QDialog,
    primary_label: str,
    on_primary: Callable[[], object],
) -> tuple[QHBoxLayout, QPushButton, QPushButton]:
    """Create a Cancel + primary action button row with auto-default disabled."""
    row = QHBoxLayout()
    row.setSpacing(8)
    row.addStretch(1)

    cancel_button = QPushButton("Cancel")
    cancel_button.setAutoDefault(False)
    cancel_button.setDefault(False)
    cancel_button.clicked.connect(dialog.reject)

    primary_button = QPushButton(primary_label)
    primary_button.setProperty("variant", "primary")
    primary_button.setAutoDefault(False)
    primary_button.setDefault(False)
    primary_button.clicked.connect(on_primary)

    row.addWidget(cancel_button)
    row.addWidget(primary_button)
    return row, cancel_button, primary_button


class PinSetupDialog(QDialog):
    """First-run dialog to create and confirm the owner PIN."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pin_value = ""

        self.setWindowTitle("Set Owner PIN")
        self.setModal(True)
        self.setMinimumWidth(380)
        self.setStyleSheet(build_stylesheet())

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(10)

        heading, description = _create_header_labels(
            "Create Owner PIN",
            "Set a PIN of at least 4 characters to authorize lock overrides and settings.",
        )
        layout.addWidget(heading)
        layout.addWidget(description)

        layout.addWidget(QLabel("Owner PIN"))
        self.pin_input = _create_password_input("At least 4 characters")
        layout.addWidget(self.pin_input)

        layout.addWidget(QLabel("Confirm PIN"))
        self.confirm_input = _create_password_input("Re-enter PIN")
        layout.addWidget(self.confirm_input)

        self.error_label = _create_error_label()
        layout.addWidget(self.error_label)

        button_row, self.cancel_button, self.save_button = _create_button_row(
            self, "Save PIN", self.validate_and_accept
        )
        layout.addLayout(button_row)

        self.pin_input.returnPressed.connect(self._on_pin_return)
        self.confirm_input.returnPressed.connect(self.validate_and_accept)

    @property
    def pin_value(self) -> str:
        """Return the validated owner PIN once accepted, or an empty string before."""
        return self._pin_value

    def _on_pin_return(self) -> None:
        if not self.confirm_input.text():
            self.confirm_input.setFocus()
            return
        self.validate_and_accept()

    def validate_and_accept(self) -> bool:
        """Validate the entered PIN and confirmation, accepting the dialog on success."""
        pin = self.pin_input.text()
        confirm = self.confirm_input.text()

        if len(pin) < 4:
            self.error_label.setText("PIN must be at least 4 characters.")
            return False
        if any(ch.isspace() for ch in pin):
            self.error_label.setText("PIN must not contain spaces or whitespace.")
            return False
        if pin != confirm:
            self.error_label.setText("PINs do not match. Re-enter both fields.")
            return False

        self.error_label.clear()
        self._pin_value = pin
        self.accept()
        return True

    def reject(self) -> None:
        self._pin_value = ""
        super().reject()


class PinPromptDialog(QDialog):
    """Reusable modal prompt that verifies the owner PIN via a caller callback."""

    def __init__(
        self,
        title: str,
        prompt: str,
        verifier: Callable[[str], tuple[bool, float]],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._verifier = verifier
        self._entered_pin: str | None = None

        self.setWindowTitle(title)
        self.setModal(True)
        self.setMinimumWidth(360)
        self.setStyleSheet(build_stylesheet())

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(10)

        heading, self.prompt_label = _create_header_labels(title, prompt)
        layout.addWidget(heading)
        layout.addWidget(self.prompt_label)

        self.pin_input = _create_password_input("Enter owner PIN")
        layout.addWidget(self.pin_input)

        self.error_label = _create_error_label()
        layout.addWidget(self.error_label)

        button_row, self.cancel_button, self.submit_button = _create_button_row(
            self, "Verify", self.submit
        )
        layout.addLayout(button_row)

        self.pin_input.returnPressed.connect(self.submit)

    @property
    def entered_pin(self) -> str | None:
        """Return the verified PIN after acceptance, or None otherwise."""
        return self._entered_pin

    def submit(self) -> bool:
        """Submit the candidate PIN to the verifier, keeping the dialog open on failure."""
        pin = self.pin_input.text()
        if not pin:
            self.error_label.setText("Enter your owner PIN.")
            self.pin_input.setFocus()
            return False

        ok, wait_seconds = self._verifier(pin)
        if ok:
            self.error_label.clear()
            self._entered_pin = pin
            self.accept()
            return True

        self.pin_input.clear()
        self.pin_input.setFocus()
        if math.isfinite(wait_seconds) and wait_seconds > 0.0:
            remaining = max(1, math.ceil(wait_seconds))
            self.error_label.setText(
                f"Too many failed attempts. Try again in {remaining}s."
            )
        else:
            self.error_label.setText("Incorrect PIN. Try again.")
        return False

    def reject(self) -> None:
        self._entered_pin = None
        super().reject()
