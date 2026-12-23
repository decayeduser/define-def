"""Tests for the always-on-top CountdownChallengeDialog."""

from __future__ import annotations

import re

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDialog, QLabel, QLineEdit, QPushButton

from bplock.engine.state_machine import ShowChallengePopup, ShowNewDevicePrompt
from bplock.types import DeviceClass, DeviceKey, Modality
from bplock.ui.challenge_popup import CountdownChallengeDialog
from bplock.ui.theme import TOKENS

_FORBIDDEN_GREEN_RE = re.compile(
    r"(?i)\b(green|lime|emerald|sage|teal)\b|#(?:b8fc64|b7da97|10b981|00ff00|008000)"
)


def _is_green_hex(hex_color: str) -> bool:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return False
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return g > r + 20 and g > b + 20


def _anomaly_action() -> ShowChallengePopup:
    return ShowChallengePopup(
        timeout_seconds=10,
        max_attempts=3,
        score=0.84,
        modality=Modality.KEYBOARD,
        device_id="kb1",
    )


def _new_device_action(timeout_seconds: int = 3) -> ShowNewDevicePrompt:
    return ShowNewDevicePrompt(
        device_key=DeviceKey(Modality.POINTER, "pad9"),
        device_class=DeviceClass.TOUCHPAD,
        timeout_seconds=timeout_seconds,
        max_attempts=3,
    )


def test_challenge_popup_cancels_on_valid_pin_and_locks_on_3_failures(qapp):
    closed_calls = []
    attempts_left = [3]

    def submit_cb(pin: str) -> tuple[bool, int]:
        if pin == "4321":
            return (True, attempts_left[0])
        attempts_left[0] -= 1
        return (False, attempts_left[0])

    dlg = CountdownChallengeDialog(
        _anomaly_action(),
        submit_cb,
        lambda: closed_calls.append("lock"),
        start_timer=False,
    )
    assert bool(dlg.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
    assert bool(dlg.windowFlags() & Qt.WindowType.FramelessWindowHint)
    assert bool(dlg.windowFlags() & Qt.WindowType.Dialog)
    assert dlg.pin_input.echoMode() == QLineEdit.EchoMode.Password
    assert "!" not in dlg.header_label.text()

    dlg.pin_input.setText("4321")
    dlg.submit_pin()
    assert dlg.resolved is True
    assert dlg.result() == QDialog.DialogCode.Accepted
    assert closed_calls == []

    # Now verify 3 wrong attempts closes as resolved (orchestrator handles LockOS on 3rd attempt)
    attempts_left[0] = 3
    dlg2 = CountdownChallengeDialog(
        _anomaly_action(),
        submit_cb,
        lambda: closed_calls.append("lock"),
        start_timer=False,
    )
    for expected_left in (2, 1, 0):
        dlg2.pin_input.setText("0000")
        dlg2.submit_pin()
        if expected_left > 0:
            assert dlg2.resolved is False
            assert str(expected_left) in dlg2.attempts_label.text()
            assert dlg2.pin_input.text() == ""
            assert "!" not in dlg2.error_label.text()
    assert dlg2.resolved is True
    assert dlg2.result() == QDialog.DialogCode.Rejected
    assert closed_calls == []  # 3rd bad PIN already triggered LockOS via submit_cb


def test_escape_or_close_on_unresolved_popup_triggers_lock_callback(qapp):
    """Review Focus #1: pressing Esc or closing X never silently dismisses challenge."""
    closed_calls = []
    dlg = CountdownChallengeDialog(
        _anomaly_action(),
        lambda pin: (False, 2),
        lambda: closed_calls.append("closed"),
        start_timer=False,
    )
    dlg.reject()  # simulates Escape key
    assert dlg.resolved is True
    assert closed_calls == ["closed"]
    # Second close must not double-fire
    dlg.close()
    assert closed_calls == ["closed"]


def test_close_event_and_escape_key_on_shown_popup_fire_callback_once(qapp):
    closed_calls = []
    dlg = CountdownChallengeDialog(
        _anomaly_action(),
        lambda pin: (False, 2),
        lambda: closed_calls.append("close_event"),
        start_timer=True,
    )
    dlg.show()
    assert dlg.close() is True
    assert dlg.resolved is True
    assert not dlg._timer.isActive()
    assert closed_calls == ["close_event"]
    # Subsequent reject must not double-fire
    dlg.reject()
    assert closed_calls == ["close_event"]

    esc_calls = []
    dlg2 = CountdownChallengeDialog(
        _anomaly_action(),
        lambda pin: (False, 2),
        lambda: esc_calls.append("esc"),
        start_timer=True,
    )
    dlg2.show()
    QTest.keyClick(dlg2, Qt.Key.Key_Escape)
    assert dlg2.resolved is True
    assert not dlg2._timer.isActive()
    assert esc_calls == ["esc"]


def test_countdown_timeout_and_new_device_prompt_copy(qapp):
    closed_calls = []
    dlg = CountdownChallengeDialog(
        _new_device_action(timeout_seconds=3),
        lambda pin: (False, 2),
        lambda: closed_calls.append("timeout"),
        start_timer=False,
    )
    assert "touchpad" in dlg.description_label.text().lower()
    assert dlg.countdown_label.text() == "00:03"
    dlg.on_countdown_tick()
    assert dlg.seconds_remaining == 2
    assert dlg.countdown_label.text() == "00:02"
    dlg.on_countdown_tick()
    dlg.on_countdown_tick()
    assert dlg.seconds_remaining == 0
    assert dlg.countdown_label.text() == "00:00"
    assert dlg.resolved is True
    assert closed_calls == ["timeout"]
    # Extra ticks and close after timeout must never double-fire
    dlg.on_countdown_tick()
    dlg.close()
    assert closed_calls == ["timeout"]


def test_enter_submits_once_and_empty_pin_does_not_burn_attempt(qapp):
    submitted = []
    closed_calls = []

    def submit_cb(pin: str) -> tuple[bool, int]:
        submitted.append(pin)
        return (pin == "4321", 2)

    dlg = CountdownChallengeDialog(
        _anomaly_action(),
        submit_cb,
        lambda: closed_calls.append("closed"),
        start_timer=True,
    )
    dlg.show()
    assert dlg.submit_button.autoDefault() is False
    assert dlg.submit_button.isDefault() is False
    assert dlg.lock_now_button.autoDefault() is False
    assert dlg.lock_now_button.isDefault() is False

    # Empty Enter submission does not invoke callback
    QTest.keyClick(dlg.pin_input, Qt.Key.Key_Return)
    assert submitted == []
    assert dlg.resolved is False
    assert "!" not in dlg.error_label.text()

    # Non-empty wrong Enter submission invokes callback exactly once
    dlg.pin_input.setText("1111")
    QTest.keyClick(dlg.pin_input, Qt.Key.Key_Return)
    assert submitted == ["1111"]
    assert dlg.resolved is False
    assert dlg._timer.isActive()

    # Valid Enter submission resolves and stops timer without triggering lock callback
    dlg.pin_input.setText("4321")
    QTest.keyClick(dlg.pin_input, Qt.Key.Key_Return)
    assert submitted == ["1111", "4321"]
    assert dlg.resolved is True
    assert not dlg._timer.isActive()
    assert closed_calls == []


def test_dismiss_silently_stops_timer_without_triggering_lock_callback(qapp):
    closed_calls = []
    dlg = CountdownChallengeDialog(
        _anomaly_action(),
        lambda pin: (False, 2),
        lambda: closed_calls.append("lock"),
        start_timer=True,
    )
    dlg.show()
    assert dlg._timer.isActive()

    dlg.dismiss_silently()
    assert dlg.resolved is True
    assert not dlg._timer.isActive()
    assert dlg.result() == QDialog.DialogCode.Rejected
    assert closed_calls == []

    # Calling close or reject after silent dismissal must still not fire callback
    dlg.close()
    dlg.reject()
    assert closed_calls == []


def test_reentrant_callback_and_zero_green_sharp_brand_invariants(qapp):
    closed_calls = []
    dlg_holder: list[CountdownChallengeDialog] = []

    def reentrant_lock() -> None:
        closed_calls.append("lock")
        if dlg_holder:
            dlg_holder[0].reject()
            dlg_holder[0].close()

    dlg = CountdownChallengeDialog(
        _new_device_action(timeout_seconds=15),
        lambda pin: (False, 2),
        reentrant_lock,
        start_timer=False,
    )
    dlg_holder.append(dlg)

    qss = dlg.styleSheet()
    assert TOKENS["background"] in qss
    assert TOKENS["destructive"] in qss
    assert "2px solid #D9383A" in qss
    assert "border-radius: 0px" in qss
    assert _FORBIDDEN_GREEN_RE.search(qss) is None
    for m in re.finditer(r"#[0-9a-fA-F]{6}\b", qss):
        assert not _is_green_hex(m.group(0)), f"Green hex found: {m.group(0)}"
    for m in re.finditer(r"border-radius\s*:\s*([^;]+);", qss):
        assert m.group(1).strip() in ("0", "0px")
    assert "!" not in dlg.windowTitle()
    for lbl in dlg.findChildren(QLabel):
        assert "!" not in lbl.text()
        assert _FORBIDDEN_GREEN_RE.search(lbl.styleSheet()) is None
    for btn in dlg.findChildren(QPushButton):
        assert "!" not in btn.text()
    for edit in dlg.findChildren(QLineEdit):
        assert "!" not in edit.placeholderText()

    dlg.reject()
    assert dlg.resolved is True
    assert closed_calls == ["lock"]
