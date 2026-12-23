"""System tray controller coordinating ControlWindow, popups, notifications, and polling."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math

from PySide6.QtCore import QObject, QSignalBlocker, QTimer
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QDialog, QMenu, QSystemTrayIcon

from bplock.engine.orchestrator import ProtectionOrchestrator
from bplock.engine.state_machine import (
    ApproveDevice,
    ClearInputBuffers,
    EmitDryRunAlert,
    EngineAction,
    LockFailureAlert,
    LockOS,
    NotifyLearningComplete,
    ShowChallengePopup,
    ShowNewDevicePrompt,
)
from bplock.types import EngineStatusSnapshot, ProtectionState, SensitivityPreset
from bplock.ui.challenge_popup import CountdownChallengeDialog
from bplock.ui.control_window import ControlWindow
from bplock.ui.pin_dialog import PinPromptDialog
from bplock.ui.theme import format_countdown, render_tray_icon, status_label

PinVerifier = Callable[[str], tuple[bool, float]]
PinPrompter = Callable[[str, str, PinVerifier], str | None]
Notifier = Callable[[str, str], None]

_ARMED_STATES = frozenset(
    (
        ProtectionState.WATCHING,
        ProtectionState.CHALLENGE_POPUP,
        ProtectionState.NEW_DEVICE_PROMPT,
        ProtectionState.COOLDOWN,
        ProtectionState.PAUSED_GUEST,
    )
)

_DRY_RUN_CONTROLLABLE_STATES = frozenset(
    (
        ProtectionState.DRY_RUN_WATCHING,
        ProtectionState.WATCHING,
        ProtectionState.COOLDOWN,
        ProtectionState.PAUSED_GUEST,
    )
)

_GUEST_PAUSABLE_STATES = frozenset(
    (
        ProtectionState.WATCHING,
        ProtectionState.COOLDOWN,
        ProtectionState.PAUSED_GUEST,
    )
)

_GUEST_DURATIONS: tuple[tuple[str, float | None], ...] = (
    ("15 min", 900.0),
    ("30 min", 1800.0),
    ("1 hour", 3600.0),
    ("Until resumed", None),
)


def _format_pin_failure(wait_seconds: float) -> str:
    if math.isfinite(wait_seconds) and wait_seconds > 0.0:
        remaining = max(1, math.ceil(wait_seconds))
        return f"Too many failed attempts. Try again in {remaining}s."
    return "Incorrect owner PIN. Action canceled."


class TrayController(QObject):
    """Owns QSystemTrayIcon, ControlWindow, active challenge popup, and the 100ms poll loop."""

    def __init__(
        self,
        orchestrator: ProtectionOrchestrator,
        *,
        on_quit: Callable[[], None] | None = None,
        pin_prompter: PinPrompter | None = None,
        notifier: Notifier | None = None,
        start_timer: bool = True,
        poll_interval_ms: int = 100,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.orchestrator = orchestrator
        self._on_quit = on_quit
        self._pin_prompter = pin_prompter
        self._notifier = notifier
        self._start_timer = start_timer
        self._last_icon_state: ProtectionState | None = None
        self._last_tooltip: str | None = None
        self.active_popup: CountdownChallengeDialog | None = None

        self._tray_available = QSystemTrayIcon.isSystemTrayAvailable()
        self.control_window = ControlWindow(hide_to_tray=self._tray_available)
        self._connect_control_window()

        self.tray_icon = QSystemTrayIcon(self)
        self.tray_menu = self._build_tray_menu()
        self.tray_icon.setContextMenu(self.tray_menu)
        self.tray_icon.activated.connect(self._on_tray_activated)

        self._refresh_ui()
        if self._tray_available:
            self.tray_icon.show()

        self.timer = QTimer(self)
        self.timer.setInterval(poll_interval_ms)
        self.timer.timeout.connect(self.poll_once)
        if start_timer:
            self.timer.start()

    def _connect_control_window(self) -> None:
        self.control_window.enable_live_lock_requested.connect(self._on_enable_live_lock)
        self.control_window.dry_run_toggled.connect(self._on_dry_run_toggled)
        self.control_window.sensitivity_changed.connect(self._on_sensitivity_changed)
        self.control_window.pause_guest_requested.connect(self._on_pause_guest)
        self.control_window.resume_guest_requested.connect(self._on_resume_guest)
        self.control_window.retrain_requested.connect(self._on_retrain)
        self.control_window.wipe_data_requested.connect(self._on_wipe_data)

    def _build_tray_menu(self) -> QMenu:
        menu = QMenu()

        open_action = QAction("Open Controls", menu)
        open_action.triggered.connect(self.show_control_window)
        menu.addAction(open_action)
        menu.addSeparator()

        self._menu_enable_live = QAction("Enable Live Lock", menu)
        self._menu_enable_live.triggered.connect(self._on_enable_live_lock)
        menu.addAction(self._menu_enable_live)

        self._menu_dry_run = QAction("Dry-Run Mode", menu)
        self._menu_dry_run.setCheckable(True)
        self._menu_dry_run.toggled.connect(self._on_dry_run_toggled)
        menu.addAction(self._menu_dry_run)

        self._menu_pause = menu.addMenu("Pause (Guest)")
        for label, duration in _GUEST_DURATIONS:
            action = QAction(label, self._menu_pause)
            action.triggered.connect(
                lambda _checked=False, d=duration: self._on_pause_guest(d)
            )
            self._menu_pause.addAction(action)

        self._menu_resume = QAction("Resume Protection", menu)
        self._menu_resume.triggered.connect(self._on_resume_guest)
        menu.addAction(self._menu_resume)
        menu.addSeparator()

        retrain_action = QAction("Retrain Models", menu)
        retrain_action.triggered.connect(self._on_retrain)
        menu.addAction(retrain_action)

        wipe_action = QAction("Wipe Data", menu)
        wipe_action.triggered.connect(self._on_wipe_data)
        menu.addAction(wipe_action)
        menu.addSeparator()

        quit_action = QAction("Quit", menu)
        quit_action.triggered.connect(self.request_quit)
        menu.addAction(quit_action)
        return menu

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.show_control_window()

    def _notify(self, title: str, body: str) -> None:
        if self._notifier is not None:
            self._notifier(title, body)
            return
        if self._tray_available:
            self.tray_icon.showMessage(
                title,
                body,
                QSystemTrayIcon.MessageIcon.Information,
                5000,
            )

    def _prompt_verified_pin(self, title: str, prompt: str) -> str | None:
        if self._pin_prompter is None:
            dialog = PinPromptDialog(
                title,
                prompt,
                self.orchestrator.verify_owner_pin,
                parent=self.control_window,
            )
            if dialog.exec() == QDialog.DialogCode.Accepted:
                return dialog.entered_pin
            return None

        verified_ok: set[str] = set()
        verified_bad: dict[str, float] = {}

        def _tracked_verifier(candidate: str) -> tuple[bool, float]:
            ok, wait_seconds = self.orchestrator.verify_owner_pin(candidate)
            if ok:
                verified_ok.add(candidate)
                verified_bad.pop(candidate, None)
            else:
                verified_ok.clear()
                verified_bad[candidate] = wait_seconds
            return (ok, wait_seconds)

        pin = self._pin_prompter(title, prompt, _tracked_verifier)
        if not pin:
            return None
        if pin in verified_ok:
            return pin
        if pin in verified_bad:
            self._notify("PIN Verification Failed", _format_pin_failure(verified_bad[pin]))
            return None

        ok, wait_seconds = self.orchestrator.verify_owner_pin(pin)
        if not ok:
            self._notify("PIN Verification Failed", _format_pin_failure(wait_seconds))
            return None
        return pin

    def _tooltip_for_snapshot(self, snapshot: EngineStatusSnapshot) -> str:
        base = f"bplock - {status_label(snapshot.state)}"
        if snapshot.state == ProtectionState.COOLDOWN:
            return f"{base} ({format_countdown(snapshot.cooldown_remaining_seconds)})"
        if (
            snapshot.state == ProtectionState.PAUSED_GUEST
            and snapshot.guest_remaining_seconds is not None
        ):
            return f"{base} ({format_countdown(snapshot.guest_remaining_seconds)})"
        return base

    def _refresh_ui(self) -> None:
        snapshot = self.orchestrator.get_status_snapshot()
        self.control_window.update_snapshot(snapshot)

        if snapshot.state != self._last_icon_state:
            self.tray_icon.setIcon(render_tray_icon(snapshot.state))
            self._last_icon_state = snapshot.state
        tooltip = self._tooltip_for_snapshot(snapshot)
        if tooltip != self._last_tooltip:
            self.tray_icon.setToolTip(tooltip)
            self._last_tooltip = tooltip

        self._menu_enable_live.setVisible(
            snapshot.state == ProtectionState.DRY_RUN_WATCHING
        )
        with QSignalBlocker(self._menu_dry_run):
            self._menu_dry_run.setChecked(
                snapshot.state == ProtectionState.DRY_RUN_WATCHING
            )
            self._menu_dry_run.setEnabled(
                snapshot.state in _DRY_RUN_CONTROLLABLE_STATES
            )
        self._menu_pause.setEnabled(snapshot.state in _GUEST_PAUSABLE_STATES)
        self._menu_resume.setVisible(snapshot.state == ProtectionState.PAUSED_GUEST)

    def _clear_active_popup(self, dialog: CountdownChallengeDialog) -> None:
        if self.active_popup is dialog:
            self.active_popup = None

    def _dismiss_active_popup_silently(self) -> None:
        if self.active_popup is not None:
            popup = self.active_popup
            self.active_popup = None
            popup.dismiss_silently()

    def _process_actions(self, actions: Sequence[EngineAction]) -> None:
        for action in actions:
            self.handle_engine_action(action)

    def _open_popup(
        self,
        action: ShowChallengePopup | ShowNewDevicePrompt,
    ) -> None:
        if self.active_popup is not None:
            return

        dialog_ref: list[CountdownChallengeDialog] = []
        is_new_device = isinstance(action, ShowNewDevicePrompt)

        def _submit_pin(pin: str) -> tuple[bool, int]:
            if is_new_device:
                actions = self.orchestrator.submit_new_device_pin(pin)
                success = any(isinstance(act, ApproveDevice) for act in actions)
                remaining = self.orchestrator.state_machine.new_device_attempts_remaining
            else:
                actions = self.orchestrator.submit_challenge_pin(pin)
                success = any(isinstance(act, ClearInputBuffers) for act in actions)
                remaining = self.orchestrator.state_machine.challenge_attempts_remaining

            self._process_actions(actions)
            if success:
                if dialog_ref:
                    self._clear_active_popup(dialog_ref[0])
                self._refresh_ui()
                return (True, self.orchestrator.config.max_pin_attempts)
            if any(isinstance(act, (LockOS, LockFailureAlert)) for act in actions):
                if dialog_ref:
                    self._clear_active_popup(dialog_ref[0])
                self._refresh_ui()
                return (False, 0)
            if remaining <= 0 and dialog_ref:
                self._clear_active_popup(dialog_ref[0])
            self._refresh_ui()
            return (False, remaining)

        def _closed_or_timeout() -> None:
            if dialog_ref:
                self._clear_active_popup(dialog_ref[0])
            actions = (
                self.orchestrator.on_new_device_closed()
                if is_new_device
                else self.orchestrator.on_challenge_closed()
            )
            self._process_actions(actions)
            self._refresh_ui()

        dialog = CountdownChallengeDialog(
            action,
            on_submit_pin=_submit_pin,
            on_closed_or_timeout=_closed_or_timeout,
            start_timer=self._start_timer,
        )
        dialog_ref.append(dialog)
        dialog.finished.connect(lambda _code, d=dialog: self._clear_active_popup(d))
        self.active_popup = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def handle_engine_action(self, action: EngineAction) -> None:
        """Route a single EngineAction to its popup or notification handler."""
        if isinstance(action, (ShowChallengePopup, ShowNewDevicePrompt)):
            self._open_popup(action)
        elif isinstance(action, LockOS):
            self._dismiss_active_popup_silently()
        elif isinstance(action, NotifyLearningComplete):
            self._notify(
                "Learning Complete",
                "Initial baseline learned. Dry-Run monitoring is active.",
            )
        elif isinstance(action, EmitDryRunAlert):
            mode = "dual-modality" if action.dual_modality else action.modality.value
            pct = round(max(0.0, min(1.0, action.score)) * 100)
            self._notify(
                "Dry-Run Alert",
                f"Would trigger {action.zone} on {action.device_id} ({mode}, score {pct}%).",
            )
        elif isinstance(action, LockFailureAlert):
            self._notify(
                "Screen Lock Failed",
                f"Unable to lock screen: {action.error}",
            )

    def _on_enable_live_lock(self) -> None:
        self.orchestrator.enable_live_lock()
        self._refresh_ui()

    def _on_dry_run_toggled(self, enabled: bool) -> None:
        if enabled:
            if self.orchestrator.state not in _ARMED_STATES:
                self._refresh_ui()
                return
            pin = self._prompt_verified_pin(
                "Enable Dry-Run Mode",
                "Enter your owner PIN to disarm live locking and switch to Dry-Run.",
            )
            if pin is None:
                self._refresh_ui()
                return
            if self.orchestrator.set_dry_run(True, pin=pin):
                self._dismiss_active_popup_silently()
            self._refresh_ui()
            return

        self.orchestrator.set_dry_run(False)
        self._refresh_ui()

    def _on_sensitivity_changed(self, preset: SensitivityPreset) -> None:
        if self.orchestrator.state in _ARMED_STATES:
            pin = self._prompt_verified_pin(
                "Change Sensitivity",
                f"Enter your owner PIN to switch sensitivity to {preset.value.title()}.",
            )
            if pin is None:
                self._refresh_ui()
                return
            self.orchestrator.set_sensitivity(preset, pin=pin)
        else:
            self.orchestrator.set_sensitivity(preset)
        self._refresh_ui()

    def _on_pause_guest(self, duration: float | None) -> None:
        if self.orchestrator.state not in _GUEST_PAUSABLE_STATES:
            self._refresh_ui()
            return
        pin = self._prompt_verified_pin(
            "Pause Protection",
            "Enter your owner PIN to enter guest pause mode.",
        )
        if pin is None:
            self._refresh_ui()
            return
        actions = self.orchestrator.pause_guest(pin, duration_seconds=duration)
        self._process_actions(actions)
        self._refresh_ui()

    def _on_resume_guest(self) -> None:
        if self.orchestrator.state != ProtectionState.PAUSED_GUEST:
            self._refresh_ui()
            return
        pin = self._prompt_verified_pin(
            "Resume Protection",
            "Enter your owner PIN to resume live protection.",
        )
        if pin is None:
            self._refresh_ui()
            return
        actions = self.orchestrator.resume_from_guest(pin)
        self._process_actions(actions)
        self._refresh_ui()

    def _on_retrain(self) -> None:
        pin = self._prompt_verified_pin(
            "Retrain Models",
            "Enter your owner PIN to retrain all approved device models.",
        )
        if pin is None:
            self._refresh_ui()
            return
        self.orchestrator.retrain_all(pin)
        self._refresh_ui()

    def _on_wipe_data(self) -> None:
        pin = self._prompt_verified_pin(
            "Wipe All Data",
            "Enter your owner PIN to delete archived features and saved models.",
        )
        if pin is None:
            self._refresh_ui()
            return
        if self.orchestrator.wipe_all_data(pin):
            self._dismiss_active_popup_silently()
        self._refresh_ui()

    def show_control_window(self) -> None:
        """Refresh and bring the compact ControlWindow to the front."""
        self._refresh_ui()
        self.control_window.show()
        self.control_window.raise_()
        self.control_window.activateWindow()

    def poll_once(self) -> None:
        """Execute one non-blocking orchestrator step and refresh UI state."""
        actions = self.orchestrator.step()
        self._process_actions(actions)
        self._refresh_ui()

    def request_quit(self) -> bool:
        """Require owner PIN verification before triggering application quit."""
        pin = self._prompt_verified_pin(
            "Quit bplock",
            "Enter your owner PIN to stop protection and quit.",
        )
        if pin is None:
            return False
        if self._on_quit is not None:
            self._on_quit()
        return True

    def shutdown(self) -> None:
        """Stop polling, silently dismiss active popups, hide tray, and close ControlWindow."""
        self.timer.stop()
        self._dismiss_active_popup_silently()
        self.tray_icon.hide()
        self.control_window.allow_real_close()
        self.control_window.close()
