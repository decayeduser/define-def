"""Tests for PinSetupDialog and PinPromptDialog."""

from __future__ import annotations

import re

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDialog, QLabel, QLineEdit, QPushButton

from bplock.ui.pin_dialog import PinPromptDialog, PinSetupDialog

_FORBIDDEN_GREEN_RE = re.compile(
    r"(?i)\b(green|lime|emerald|sage|teal)\b|#(?:b8fc64|b7da97|10b981|00ff00|008000)"
)


def _assert_dialog_brand_invariants(dlg: QDialog) -> None:
    qss = dlg.styleSheet()
    assert _FORBIDDEN_GREEN_RE.search(qss) is None
    assert "border-radius: 0px" in qss
    assert "!" not in dlg.windowTitle()
    for lbl in dlg.findChildren(QLabel):
        assert "!" not in lbl.text()
    for btn in dlg.findChildren(QPushButton):
        assert "!" not in btn.text()
    for edit in dlg.findChildren(QLineEdit):
        assert "!" not in edit.placeholderText()


def test_pin_setup_dialog_rejects_short_or_mismatched_and_accepts_valid(qapp):
    dlg = PinSetupDialog()
    dlg.pin_input.setText("12")
    dlg.confirm_input.setText("12")
    assert dlg.validate_and_accept() is False
    assert "4" in dlg.error_label.text()
    assert "!" not in dlg.error_label.text()

    dlg.pin_input.setText("4829")
    dlg.confirm_input.setText("9999")
    assert dlg.validate_and_accept() is False
    assert "match" in dlg.error_label.text().lower()
    assert "!" not in dlg.error_label.text()

    dlg.pin_input.setText("4829")
    dlg.confirm_input.setText("4829")
    assert dlg.validate_and_accept() is True
    assert dlg.result() == QDialog.DialogCode.Accepted
    assert dlg.pin_value == "4829"


def test_pin_setup_dialog_rejects_whitespace_and_masks_inputs(qapp):
    dlg = PinSetupDialog()
    assert dlg.pin_input.echoMode() == QLineEdit.EchoMode.Password
    assert dlg.confirm_input.echoMode() == QLineEdit.EchoMode.Password
    assert _FORBIDDEN_GREEN_RE.search(dlg.styleSheet()) is None

    dlg.pin_input.setText("    ")
    dlg.confirm_input.setText("    ")
    assert dlg.validate_and_accept() is False
    assert dlg.result() != QDialog.DialogCode.Accepted
    assert dlg.error_label.text().strip() != ""
    assert "!" not in dlg.error_label.text()

    dlg.pin_input.setText("48 29")
    dlg.confirm_input.setText("48 29")
    assert dlg.validate_and_accept() is False
    assert dlg.result() != QDialog.DialogCode.Accepted
    assert "!" not in dlg.error_label.text()


def test_pin_setup_dialog_enter_on_confirm_submits(qapp):
    dlg = PinSetupDialog()
    dlg.show()
    dlg.pin_input.setText("7391")
    dlg.confirm_input.setText("7391")
    QTest.keyClick(dlg.confirm_input, Qt.Key.Key_Return)
    assert dlg.result() == QDialog.DialogCode.Accepted
    assert dlg.pin_value == "7391"


def test_pin_prompt_dialog_stays_open_on_failure_and_shows_lockout(qapp):
    calls = []

    def fake_verify(pin: str) -> tuple[bool, float]:
        calls.append(pin)
        if pin == "locked":
            return (False, 25.0)
        return (pin == "4829", 0.0)

    dlg = PinPromptDialog("Pause Protection", "Enter your owner PIN to pause.", fake_verify)
    assert dlg.pin_input.echoMode() == QLineEdit.EchoMode.Password
    assert dlg.entered_pin is None

    dlg.pin_input.setText("0000")
    assert dlg.submit() is False
    assert dlg.result() != QDialog.DialogCode.Accepted
    assert dlg.pin_input.text() == ""
    assert dlg.error_label.text().strip() != ""
    assert "!" not in dlg.error_label.text()
    assert dlg.entered_pin is None

    dlg.pin_input.setText("locked")
    assert dlg.submit() is False
    assert "25" in dlg.error_label.text()
    assert "!" not in dlg.error_label.text()
    assert dlg.pin_input.text() == ""

    dlg.pin_input.setText("4829")
    assert dlg.submit() is True
    assert dlg.result() == QDialog.DialogCode.Accepted
    assert dlg.entered_pin == "4829"
    assert calls == ["0000", "locked", "4829"]


def test_pin_prompt_dialog_enter_submits_once_and_cancel_returns_none(qapp):
    calls = []

    def fake_verify(pin: str) -> tuple[bool, float]:
        calls.append(pin)
        return (pin == "4829", 0.0)

    dlg = PinPromptDialog("Quit bplock", "Enter your owner PIN to quit.", fake_verify)
    _assert_dialog_brand_invariants(dlg)
    dlg.show()

    # Empty submit stays open and does not burn a verifier attempt.
    assert dlg.submit() is False
    assert calls == []
    assert "!" not in dlg.error_label.text()

    dlg.pin_input.setText("1111")
    QTest.keyClick(dlg.pin_input, Qt.Key.Key_Return)
    assert calls == ["1111"]
    assert dlg.result() != QDialog.DialogCode.Accepted

    dlg.reject()
    assert dlg.entered_pin is None


def test_pin_setup_dialog_brand_invariants(qapp):
    dlg = PinSetupDialog()
    _assert_dialog_brand_invariants(dlg)
