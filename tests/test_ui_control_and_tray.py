"""Tests for ControlWindow, TrayController, and DesktopApp (bplock-ui)."""

from __future__ import annotations

from pathlib import Path
from queue import Queue
import re

import numpy as np
from PySide6.QtWidgets import QCheckBox, QComboBox, QLabel, QMenu, QPushButton
import pytest

from bplock.config import AppConfig
from bplock.engine.orchestrator import ProtectionOrchestrator
from bplock.engine.state_machine import (
    EmitDryRunAlert,
    LockFailureAlert,
    NotifyLearningComplete,
    ShowChallengePopup,
    ShowNewDevicePrompt,
)
from bplock.platform.base import PlatformAdapter
from bplock.security import hash_pin, verify_pin
from bplock.types import (
    DeviceClass,
    DeviceKey,
    EngineStatusSnapshot,
    FeatureWindow,
    Modality,
    ProtectionState,
    SensitivityPreset,
)
from bplock.ui.app import DesktopApp, main
from bplock.ui.control_window import ControlWindow
from bplock.ui.tray import TrayController

_FORBIDDEN_GREEN_RE = re.compile(
    r"(?i)\b(green|lime|emerald|sage|teal)\b|#(?:b8fc64|b7da97|10b981|00ff00|008000)"
)


def _is_green_hex(hex_color: str) -> bool:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return False
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return g > r + 20 and g > b + 20


class DummyCapture:
    def __init__(self) -> None:
        self.started = False
        self.stopped = False
        self.q: Queue | None = None

    def start(self, q: Queue) -> None:
        self.started = True
        self.q = q

    def stop(self) -> None:
        self.stopped = True


class DummyLocker:
    def __init__(self) -> None:
        self.locks = 0

    def lock(self) -> None:
        self.locks += 1


def _make_orchestrator(tmp_path: Path) -> tuple[ProtectionOrchestrator, DummyLocker]:
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig(data_dir=tmp_path, fast_ml_min_windows=10, pin_hash=hash_pin("4321"))
    cfg.save(cfg_path)
    locker = DummyLocker()
    orch = ProtectionOrchestrator(
        cfg,
        PlatformAdapter("test", DummyCapture(), locker),
        config_path=cfg_path,
    )
    rng = np.random.default_rng(3)
    for i in range(10):
        orch.ingest_window(
            FeatureWindow(
                i,
                Modality.KEYBOARD,
                "kb1",
                DeviceClass.KEYBOARD,
                20,
                tuple(rng.normal(0.1, 0.01, 12)),
            )
        )
        orch.ingest_window(
            FeatureWindow(
                i,
                Modality.POINTER,
                "m1",
                DeviceClass.MOUSE,
                30,
                tuple(rng.normal(200.0, 10.0, 12)),
            )
        )
    return orch, locker


def _collect_all_label_texts(widget) -> list[str]:
    return [lbl.text() for lbl in widget.findChildren(QLabel)]


def test_control_window_close_hides_to_tray_and_enable_live_lock_arms(qapp, tmp_path: Path):
    """Review Focus #2: closing ControlWindow hides to tray instead of quitting."""
    orch, _ = _make_orchestrator(tmp_path)
    win = ControlWindow()
    win.show()
    win.update_snapshot(orch.get_status_snapshot())
    assert win.enable_live_lock_button.isVisibleTo(win) is True
    assert win.device_list_count() == 2

    # Closing the window must hide it, not quit or destroy protection
    win.close()
    assert win.isVisible() is False

    # Arming live lock hides the Dry-Run CTA button
    orch.enable_live_lock()
    win.update_snapshot(orch.get_status_snapshot())
    assert win.enable_live_lock_button.isVisibleTo(win) is False
    assert "Watching" in win.status_value_label.text()

    # Real close allowed only during shutdown
    win.show()
    win.allow_real_close()
    assert win.close() is True
    orch.close()


def test_tray_controller_prevents_stacked_popups_gates_quit_and_notifies(qapp, tmp_path: Path):
    """Review Focus #3: duplicate challenge actions must not stack multiple dialogs."""
    orch, _ = _make_orchestrator(tmp_path)
    orch.enable_live_lock()
    notifications = []
    quit_calls = []
    pin_responses = iter([None, "4321"])  # first cancel/fail, then valid PIN

    tray = TrayController(
        orch,
        on_quit=lambda: quit_calls.append(True),
        pin_prompter=lambda title, prompt, verifier: next(pin_responses),
        notifier=lambda title, body: notifications.append((title, body)),
        start_timer=False,
    )
    action = ShowChallengePopup(10, 3, 0.85, Modality.KEYBOARD, "kb1")
    tray.handle_engine_action(action)
    first_dialog = tray.active_popup
    assert first_dialog is not None
    tray.handle_engine_action(action)
    assert tray.active_popup is first_dialog  # never stacked

    tray.handle_engine_action(ShowNewDevicePrompt(DeviceKey(Modality.POINTER, "m2"), DeviceClass.MOUSE, 15, 3))
    assert tray.active_popup is first_dialog  # still never stacked

    tray.handle_engine_action(NotifyLearningComplete())
    tray.handle_engine_action(EmitDryRunAlert(0.95, "lock", Modality.KEYBOARD, "kb1", False))
    tray.handle_engine_action(LockFailureAlert("no locker"))
    assert len(notifications) == 3
    for title, body in notifications:
        assert "!" not in title
        assert "!" not in body

    # Quit blocked when PIN prompt canceled; succeeds when verified
    assert tray.request_quit() is False
    assert quit_calls == []
    assert tray.request_quit() is True
    assert quit_calls == [True]
    tray.shutdown()
    orch.close()


def test_control_window_sections_progress_signals_and_no_signal_loops(qapp, tmp_path: Path):
    orch, _ = _make_orchestrator(tmp_path)
    orch.enable_live_lock()
    win = ControlWindow()
    win.show()

    dry_run_events = []
    sensitivity_events = []
    live_lock_events = []
    pause_events = []
    resume_events = []
    retrain_events = []
    wipe_events = []
    win.dry_run_toggled.connect(dry_run_events.append)
    win.sensitivity_changed.connect(sensitivity_events.append)
    win.enable_live_lock_requested.connect(lambda: live_lock_events.append(True))
    win.pause_guest_requested.connect(pause_events.append)
    win.resume_guest_requested.connect(lambda: resume_events.append(True))
    win.retrain_requested.connect(lambda: retrain_events.append(True))
    win.wipe_data_requested.connect(lambda: wipe_events.append(True))

    snap = orch.get_status_snapshot()
    win.update_snapshot(snap)
    label_texts = _collect_all_label_texts(win)
    for kicker in ("STATUS", "ANOMALY SCORE", "DEVICES", "AI ENGINE", "SENSITIVITY", "CONTROLS"):
        assert any(txt == kicker for txt in label_texts), f"Missing kicker: {kicker}"
    assert any("10 / 10" in txt for txt in label_texts) or any(
        "10 / 10" in bar.text() for bar in win.findChildren(type(win.anomaly_bar))
    )
    assert any("Ready" in txt for txt in label_texts)
    assert any("Fast Anomaly ML" in txt for txt in label_texts)
    assert any("Deep Neural Network" in txt for txt in label_texts)
    assert any("Phase 4" in txt for txt in label_texts)
    assert any("10 / 400" in txt for txt in label_texts)

    # Updating snapshot programmatically must never emit user-change signals
    cooldown_snap = EngineStatusSnapshot(
        state=ProtectionState.COOLDOWN,
        engine_id="fast_ml",
        sensitivity=SensitivityPreset.STRICT,
        cooldown_remaining_seconds=125.0,
        guest_remaining_seconds=None,
        last_score=0.72,
        last_modality=Modality.KEYBOARD,
        last_device_id="kb1",
        devices=snap.devices,
    )
    win.update_snapshot(cooldown_snap)
    assert dry_run_events == []
    assert sensitivity_events == []
    assert win.anomaly_bar.value() == 72
    assert any("02:05" in txt for txt in _collect_all_label_texts(win))
    assert any("kb1" in txt for txt in _collect_all_label_texts(win))

    guest_snap = EngineStatusSnapshot(
        state=ProtectionState.PAUSED_GUEST,
        engine_id="fast_ml",
        sensitivity=SensitivityPreset.RELAXED,
        cooldown_remaining_seconds=0.0,
        guest_remaining_seconds=90.0,
        last_score=None,
        last_modality=None,
        last_device_id=None,
        devices=(),
    )
    win.update_snapshot(guest_snap)
    assert win.device_list_count() == 0
    assert any("01:30" in txt for txt in _collect_all_label_texts(win))
    assert win.resume_guest_button.isVisibleTo(win) is True
    assert dry_run_events == []
    assert sensitivity_events == []

    # User actions emit expected signals
    win.sensitivity_combo.setCurrentIndex(win.sensitivity_combo.findData(SensitivityPreset.BALANCED))
    assert sensitivity_events == [SensitivityPreset.BALANCED]
    win.dry_run_checkbox.setChecked(True)
    assert dry_run_events == [True]
    win.enable_live_lock_button.click()
    assert live_lock_events == [True]
    win.resume_guest_button.click()
    assert resume_events == [True]
    win.retrain_button.click()
    assert retrain_events == [True]
    win.wipe_data_button.click()
    assert wipe_events == [True]
    win.pause_guest_menu.actions()[0].trigger()
    assert len(pause_events) == 1

    win.allow_real_close()
    win.close()
    orch.close()


def test_control_window_obsidian_brand_zero_green_and_no_exclamation(qapp, tmp_path: Path):
    orch, _ = _make_orchestrator(tmp_path)
    win = ControlWindow()
    win.update_snapshot(orch.get_status_snapshot())

    qss = win.styleSheet()
    assert "border-radius: 0px" in qss
    assert _FORBIDDEN_GREEN_RE.search(qss) is None
    for m in re.finditer(r"#[0-9a-fA-F]{6}\b", qss):
        assert not _is_green_hex(m.group(0)), f"Green hex found: {m.group(0)}"
    for m in re.finditer(r"border-radius\s*:\s*([^;]+);", qss):
        assert m.group(1).strip() in ("0", "0px")

    assert "!" not in win.windowTitle()
    for lbl in win.findChildren(QLabel):
        assert "!" not in lbl.text()
        assert _FORBIDDEN_GREEN_RE.search(lbl.styleSheet()) is None
    for btn in win.findChildren(QPushButton):
        assert "!" not in btn.text()
    for chk in win.findChildren(QCheckBox):
        assert "!" not in chk.text()
    for combo in win.findChildren(QComboBox):
        for i in range(combo.count()):
            assert "!" not in combo.itemText(i)
    for menu in win.findChildren(QMenu):
        for act in menu.actions():
            assert "!" not in act.text()

    win.allow_real_close()
    win.close()
    orch.close()


def test_tray_popup_clears_after_resolution_and_shutdown_is_silent(qapp, tmp_path: Path):
    orch, locker = _make_orchestrator(tmp_path)
    orch.enable_live_lock()
    notifications = []

    tray = TrayController(
        orch,
        pin_prompter=lambda title, prompt, verifier: "4321",
        notifier=lambda title, body: notifications.append((title, body)),
        start_timer=True,
    )
    assert tray.timer.isActive()
    assert tray.timer.interval() == 100

    # Enter real CHALLENGE_POPUP state and verify resolving clears active_popup
    orch.state_machine._state = ProtectionState.CHALLENGE_POPUP
    orch.state_machine._challenge_attempts = 0
    action1 = ShowChallengePopup(10, 3, 0.85, Modality.KEYBOARD, "kb1")
    tray.handle_engine_action(action1)
    assert tray.active_popup is not None
    tray.active_popup.pin_input.setText("4321")
    assert tray.active_popup.submit_pin() is True
    assert tray.active_popup is None
    assert locker.locks == 0

    # Second popup must now open cleanly after the first resolved
    orch.state_machine._state = ProtectionState.CHALLENGE_POPUP
    orch.state_machine._challenge_attempts = 0
    tray.handle_engine_action(ShowChallengePopup(10, 3, 0.88, Modality.POINTER, "m1"))
    assert tray.active_popup is not None
    popup2 = tray.active_popup

    # Clean shutdown must dismiss popup silently without locking OS
    tray.shutdown()
    assert not tray.timer.isActive()
    assert tray.active_popup is None
    assert popup2.resolved is True
    assert locker.locks == 0
    assert tray.control_window.isVisible() is False
    orch.close()


def test_tray_pin_gated_controls_and_unverified_custom_prompter(qapp, tmp_path: Path):
    orch, _ = _make_orchestrator(tmp_path)
    orch.enable_live_lock()
    notifications = []
    responses = iter(["0000", None, "4321", "4321", "4321", "4321", "4321", "4321"])

    tray = TrayController(
        orch,
        pin_prompter=lambda title, prompt, verifier: next(responses),
        notifier=lambda title, body: notifications.append((title, body)),
        start_timer=False,
    )
    tray.show_control_window()

    # Unverified wrong PIN returned by custom prompter must be rejected
    tray.control_window.sensitivity_combo.setCurrentIndex(
        tray.control_window.sensitivity_combo.findData(SensitivityPreset.STRICT)
    )
    assert orch.config.sensitivity == SensitivityPreset.BALANCED
    assert tray.control_window.sensitivity_combo.currentData() == SensitivityPreset.BALANCED
    assert len(notifications) == 1

    # Canceled prompt blocks dry-run toggle and reverts checkbox
    tray.control_window.dry_run_checkbox.setChecked(True)
    assert orch.state == ProtectionState.WATCHING
    assert tray.control_window.dry_run_checkbox.isChecked() is False

    # Valid PIN allows sensitivity change, guest pause, resume, dry-run, retrain, wipe
    tray.control_window.sensitivity_combo.setCurrentIndex(
        tray.control_window.sensitivity_combo.findData(SensitivityPreset.STRICT)
    )
    assert orch.config.sensitivity == SensitivityPreset.STRICT

    tray._on_pause_guest(900.0)
    assert orch.state == ProtectionState.PAUSED_GUEST

    tray.control_window.resume_guest_button.click()
    assert orch.state == ProtectionState.WATCHING

    tray.control_window.dry_run_checkbox.setChecked(True)
    assert orch.state == ProtectionState.DRY_RUN_WATCHING

    tray.control_window.retrain_button.click()
    assert orch.state == ProtectionState.DRY_RUN_WATCHING

    tray.control_window.wipe_data_button.click()
    assert orch.state == ProtectionState.LEARNING
    assert orch.get_status_snapshot().devices == ()

    tray.shutdown()
    orch.close()


def test_desktop_app_first_run_cancel_and_setup_plus_cli_help(qapp, tmp_path: Path, capsys):
    # Cancel first-run PIN setup -> exits 0 without saving config or starting capture
    cancel_capture = DummyCapture()
    cancel_dir = tmp_path / "cancel_run"
    app_cancel = DesktopApp(
        data_dir=cancel_dir,
        adapter_factory=lambda salt: PlatformAdapter("test", cancel_capture, DummyLocker()),
        pin_setup_runner=lambda: None,
        start_timer=False,
    )
    assert app_cancel.run() == 0
    assert not (cancel_dir / "config.json").exists()
    assert cancel_capture.started is False

    # Complete first-run PIN setup -> hashes PIN, saves config, starts capture, shuts down
    setup_capture = DummyCapture()
    setup_dir = tmp_path / "setup_run"
    app_setup = DesktopApp(
        data_dir=setup_dir,
        adapter_factory=lambda salt: PlatformAdapter("test", setup_capture, DummyLocker()),
        pin_setup_runner=lambda: "7890",
        notifier=lambda title, body: None,
        start_timer=False,
    )
    app_setup.start()
    assert setup_capture.started is True
    cfg = AppConfig.load(setup_dir / "config.json")
    assert verify_pin("7890", cfg.pin_hash) is True
    assert app_setup.orchestrator is not None
    assert app_setup.orchestrator.state == ProtectionState.LEARNING
    app_setup.shutdown()
    assert setup_capture.stopped is True

    # CLI --help exits cleanly with code 0
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert "bplock-ui" in captured.out
    assert "--data-dir" in captured.out


def test_tray_poll_once_wall_clock_timeout_dismisses_stale_popup_and_allows_next(
    qapp,
    tmp_path: Path,
):
    now = [1000.0]
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig(data_dir=tmp_path, fast_ml_min_windows=10, pin_hash=hash_pin("4321"))
    cfg.save(cfg_path)
    locker = DummyLocker()
    orch = ProtectionOrchestrator(
        cfg,
        PlatformAdapter("test", DummyCapture(), locker),
        config_path=cfg_path,
        now_wall=lambda: now[0],
    )
    rng = np.random.default_rng(7)
    for i in range(10):
        orch.ingest_window(
            FeatureWindow(
                i,
                Modality.KEYBOARD,
                "kb1",
                DeviceClass.KEYBOARD,
                20,
                tuple(rng.normal(0.1, 0.01, 12)),
            )
        )
        orch.ingest_window(
            FeatureWindow(
                i,
                Modality.POINTER,
                "m1",
                DeviceClass.MOUSE,
                30,
                tuple(rng.normal(200.0, 10.0, 12)),
            )
        )
    orch.enable_live_lock()

    tray = TrayController(
        orch,
        notifier=lambda title, body: None,
        start_timer=False,
    )
    orch.state_machine._state = ProtectionState.CHALLENGE_POPUP
    orch.state_machine._challenge_deadline = now[0] + 10.0
    orch.state_machine._challenge_attempts = 0
    tray.handle_engine_action(ShowChallengePopup(10, 3, 0.86, Modality.KEYBOARD, "kb1"))
    stale_popup = tray.active_popup
    assert stale_popup is not None
    assert stale_popup.resolved is False

    # Advance wall clock past deadline without ticking the dialog's 1s QTimer
    now[0] += 11.0
    tray.poll_once()
    assert locker.locks == 1
    assert orch.state == ProtectionState.COOLDOWN
    assert tray.active_popup is None
    assert stale_popup.resolved is True

    # A future challenge popup must now open cleanly (not blocked by stale reference)
    tray.handle_engine_action(
        ShowNewDevicePrompt(DeviceKey(Modality.POINTER, "m2"), DeviceClass.MOUSE, 15, 3)
    )
    assert tray.active_popup is not None
    assert tray.active_popup is not stale_popup

    tray.shutdown()
    assert locker.locks == 1
    orch.close()


def test_control_window_close_minimizes_without_tray_and_hides_with_tray(qapp):
    win_no_tray = ControlWindow(hide_to_tray=False)
    win_no_tray.show()
    minimized_calls: list[bool] = []
    orig_show_minimized = win_no_tray.showMinimized

    def _track_minimize() -> None:
        minimized_calls.append(True)
        orig_show_minimized()

    win_no_tray.showMinimized = _track_minimize  # type: ignore[method-assign]
    assert win_no_tray.close() is False
    assert win_no_tray.isVisible() is True
    assert minimized_calls == [True]
    win_no_tray.allow_real_close()
    assert win_no_tray.close() is True

    win_tray = ControlWindow(hide_to_tray=True)
    win_tray.show()
    assert win_tray.close() is False
    assert win_tray.isVisible() is False
    win_tray.allow_real_close()
    assert win_tray.close() is True


def test_tray_passes_tray_availability_to_control_window(qapp, tmp_path: Path, monkeypatch):
    from PySide6.QtWidgets import QSystemTrayIcon

    orch, _ = _make_orchestrator(tmp_path)
    monkeypatch.setattr(QSystemTrayIcon, "isSystemTrayAvailable", staticmethod(lambda: False))
    tray = TrayController(orch, start_timer=False)
    assert tray.control_window._hide_to_tray is False
    tray.control_window.show()
    assert tray.control_window.close() is False
    assert tray.control_window.isVisible() is True
    tray.shutdown()
    orch.close()


def test_idle_refresh_skips_redundant_stylesheet_and_tooltip_calls(qapp, tmp_path: Path):
    orch, _ = _make_orchestrator(tmp_path)
    orch.enable_live_lock()
    tray = TrayController(orch, start_timer=False)
    win = tray.control_window
    snap = orch.get_status_snapshot()
    win.update_snapshot(snap)
    tray._refresh_ui()

    status_calls: list[str] = []
    row_calls: list[str] = []
    tooltip_calls: list[str] = []

    orig_status_ss = win.status_value_label.setStyleSheet
    win.status_value_label.setStyleSheet = (  # type: ignore[method-assign]
        lambda css: (status_calls.append(css), orig_status_ss(css))[1]
    )
    for row in win._device_rows.values():
        orig_row_ss = row.state_label.setStyleSheet
        row.state_label.setStyleSheet = (  # type: ignore[method-assign]
            lambda css, orig=orig_row_ss: (row_calls.append(css), orig(css))[1]
        )
    orig_tooltip = tray.tray_icon.setToolTip
    tray.tray_icon.setToolTip = (  # type: ignore[method-assign]
        lambda tip: (tooltip_calls.append(tip), orig_tooltip(tip))[1]
    )

    win.update_snapshot(snap)
    tray._refresh_ui()
    assert status_calls == []
    assert row_calls == []
    assert tooltip_calls == []

    # Changing state/tooltip updates once and caches again
    orch.state_machine._state = ProtectionState.COOLDOWN
    orch.state_machine._cooldown_until = 9999999999.0
    tray._refresh_ui()
    assert len(status_calls) == 1
    assert len(tooltip_calls) == 1
    assert row_calls == []

    tray.shutdown()
    orch.close()


def test_theme_checkbox_transparent_and_disabled_buttons_override_variants(qapp):
    from bplock.ui.theme import build_stylesheet

    qss = build_stylesheet()
    chk_match = re.search(r"QCheckBox\s*\{([^}]+)\}", qss)
    assert chk_match is not None
    assert "background-color: transparent;" in chk_match.group(1)

    primary_pos = qss.index('QPushButton[variant="primary"]')
    destructive_pos = qss.index('QPushButton[variant="destructive"]')
    disabled_pos = qss.index("QPushButton:disabled")
    assert disabled_pos > primary_pos
    assert disabled_pos > destructive_pos
    assert 'QPushButton[variant="primary"]:disabled' in qss
    assert 'QPushButton[variant="destructive"]:disabled' in qss
    assert _FORBIDDEN_GREEN_RE.search(qss) is None
    for m in re.finditer(r"border-radius\s*:\s*([^;]+);", qss):
        assert m.group(1).strip() in ("0", "0px")


def test_challenge_popup_dismiss_idempotent_and_clears_pin_on_accept(qapp, monkeypatch):
    from PySide6.QtWidgets import QDialog

    from bplock.ui.challenge_popup import CountdownChallengeDialog

    closed_calls: list[bool] = []
    pin_at_accept: list[str] = []
    dialog = CountdownChallengeDialog(
        ShowChallengePopup(10, 3, 0.9, Modality.KEYBOARD, "kb1"),
        on_submit_pin=lambda pin: (pin == "4321", 2),
        on_closed_or_timeout=lambda: closed_calls.append(True),
        start_timer=False,
    )
    orig_accept = dialog.accept

    def _track_accept() -> None:
        pin_at_accept.append(dialog.pin_input.text())
        orig_accept()

    monkeypatch.setattr(dialog, "accept", _track_accept)
    dialog.pin_input.setText("4321")
    assert dialog.submit_pin() is True
    assert pin_at_accept == [""]
    assert dialog.pin_input.text() == ""
    assert dialog.resolved is True

    reject_calls: list[bool] = []
    orig_reject = QDialog.reject

    def _track_reject(self) -> None:
        reject_calls.append(True)
        orig_reject(self)

    monkeypatch.setattr(QDialog, "reject", _track_reject)
    dialog.dismiss_silently()
    assert closed_calls == []
    assert reject_calls == []


def test_tray_verifier_clears_ok_on_failure_and_dry_run_wipe_dismiss_popup(qapp, tmp_path: Path):
    orch, locker = _make_orchestrator(tmp_path)
    orch.enable_live_lock()

    def _replay_prompter(title, prompt, verifier):
        # Verify valid PIN once, then trigger a failed attempt, then return the old PIN.
        assert verifier("4321")[0] is True
        assert verifier("0000")[0] is False
        return "4321"

    notifications: list[tuple[str, str]] = []
    tray = TrayController(
        orch,
        pin_prompter=_replay_prompter,
        notifier=lambda title, body: notifications.append((title, body)),
        start_timer=False,
    )
    # Force orchestrator verify_owner_pin to fail on the replay check after verifier("0000")
    verify_calls: list[str] = []
    orig_verify = orch.verify_owner_pin

    def _counting_verify(candidate: str) -> tuple[bool, float]:
        verify_calls.append(candidate)
        if len(verify_calls) == 3:
            return (False, 30.0)
        return orig_verify(candidate)

    orch.verify_owner_pin = _counting_verify  # type: ignore[method-assign]
    assert tray._prompt_verified_pin("Test", "Prompt") is None
    assert verify_calls == ["4321", "0000", "4321"]
    assert len(notifications) == 1
    orch.verify_owner_pin = orig_verify  # type: ignore[method-assign]

    # Dry-Run success silently dismisses active popup
    tray._pin_prompter = lambda title, prompt, verifier: "4321"
    orch.state_machine._state = ProtectionState.CHALLENGE_POPUP
    orch.state_machine._challenge_attempts = 0
    tray.handle_engine_action(ShowChallengePopup(10, 3, 0.9, Modality.KEYBOARD, "kb1"))
    popup1 = tray.active_popup
    assert popup1 is not None
    tray._on_dry_run_toggled(True)
    assert orch.state == ProtectionState.DRY_RUN_WATCHING
    assert tray.active_popup is None
    assert popup1.resolved is True
    assert locker.locks == 0

    # Wipe Data success silently dismisses active popup
    orch.enable_live_lock()
    orch.state_machine._state = ProtectionState.CHALLENGE_POPUP
    orch.state_machine._challenge_attempts = 0
    tray.handle_engine_action(ShowChallengePopup(10, 3, 0.9, Modality.POINTER, "m1"))
    popup2 = tray.active_popup
    assert popup2 is not None
    tray._on_wipe_data()
    assert orch.state == ProtectionState.LEARNING
    assert tray.active_popup is None
    assert popup2.resolved is True
    assert locker.locks == 0

    tray.shutdown()
    orch.close()
