"""Compact sharp-cornered Obsidian-and-Orange desktop control window for bplock."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtGui import QAction, QCloseEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from bplock.types import (
    DeviceKey,
    DeviceProgress,
    EngineStatusSnapshot,
    ProtectionState,
    SensitivityPreset,
)
from bplock.ui.theme import (
    TOKENS,
    build_stylesheet,
    format_countdown,
    state_accent_hex,
    status_label,
)

_SENSITIVITY_OPTIONS: tuple[tuple[str, SensitivityPreset], ...] = (
    ("Relaxed", SensitivityPreset.RELAXED),
    ("Balanced", SensitivityPreset.BALANCED),
    ("Strict", SensitivityPreset.STRICT),
)

_GUEST_DURATIONS: tuple[tuple[str, float | None], ...] = (
    ("15 min", 900.0),
    ("30 min", 1800.0),
    ("1 hour", 3600.0),
    ("Until resumed", None),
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


@dataclass
class _DeviceRowWidgets:
    """Widget references for one enrolled or pending device progress row."""

    container: QWidget
    name_label: QLabel
    state_label: QLabel
    progress_bar: QProgressBar
    _last_accent: str | None = None


def _create_kicker(text: str) -> QLabel:
    """Create a short uppercase Obsidian section kicker label."""
    label = QLabel(text)
    label.setStyleSheet(
        f"color: {TOKENS['muted_foreground']}; font-size: 10px;"
        " font-weight: 700; letter-spacing: 1px;"
    )
    return label


def _create_card(kicker_text: str) -> tuple[QFrame, QVBoxLayout]:
    """Create a flat #1F1F1F sharp-cornered card container with a kicker header."""
    frame = QFrame()
    frame.setProperty("card", True)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(12, 10, 12, 10)
    layout.setSpacing(6)
    layout.addWidget(_create_kicker(kicker_text))
    return frame, layout


def _device_status_text(progress: DeviceProgress) -> str:
    """Return a concise readiness label for a device progress entry."""
    if progress.model_fitted:
        return "Ready"
    if not progress.approved:
        return "Pending Approval"
    return "Learning"


def _countdown_text(snapshot: EngineStatusSnapshot) -> str:
    """Return cooldown or guest countdown copy when active, otherwise empty string."""
    if snapshot.state == ProtectionState.COOLDOWN:
        return f"Cooldown {format_countdown(snapshot.cooldown_remaining_seconds)}"
    if snapshot.state == ProtectionState.PAUSED_GUEST:
        if snapshot.guest_remaining_seconds is not None:
            return f"Guest pause {format_countdown(snapshot.guest_remaining_seconds)}"
        return "Guest pause until resumed"
    return ""


class ControlWindow(QMainWindow):
    """Compact status and PIN-gated control window that hides to the tray on close."""

    enable_live_lock_requested = Signal()
    dry_run_toggled = Signal(bool)
    sensitivity_changed = Signal(object)
    pause_guest_requested = Signal(object)
    resume_guest_requested = Signal()
    retrain_requested = Signal()
    wipe_data_requested = Signal()

    def __init__(
        self,
        parent: QWidget | None = None,
        hide_to_tray: bool = True,
    ) -> None:
        super().__init__(parent)
        self._allow_close = False
        self._hide_to_tray = hide_to_tray
        self._last_status_accent: str | None = None
        self._device_rows: dict[DeviceKey, _DeviceRowWidgets] = {}

        self.setWindowTitle("bplock Control")
        self.setMinimumWidth(400)
        self.resize(420, 620)
        self.setStyleSheet(build_stylesheet())

        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        root.addWidget(self._build_status_card())
        root.addWidget(self._build_anomaly_card())
        root.addWidget(self._build_devices_card())
        root.addWidget(self._build_engine_card())
        root.addWidget(self._build_controls_card())
        root.addStretch(1)

        self.setCentralWidget(central)

    def _build_status_card(self) -> QFrame:
        card, layout = _create_card("STATUS")

        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        self.status_value_label = QLabel(status_label(ProtectionState.UNCONFIGURED))
        self.status_value_label.setProperty("heading", True)
        initial_accent = state_accent_hex(ProtectionState.UNCONFIGURED)
        self.status_value_label.setStyleSheet(
            f"font-size: 20px; color: {initial_accent};"
        )
        self._last_status_accent = initial_accent
        top_row.addWidget(self.status_value_label)
        top_row.addStretch(1)

        self.countdown_label = QLabel("")
        self.countdown_label.setProperty("muted", True)
        self.countdown_label.setVisible(False)
        top_row.addWidget(self.countdown_label)
        layout.addLayout(top_row)

        self.enable_live_lock_button = QPushButton("Enable Live Lock")
        self.enable_live_lock_button.setProperty("variant", "primary")
        self.enable_live_lock_button.setVisible(False)
        self.enable_live_lock_button.clicked.connect(self.enable_live_lock_requested.emit)
        layout.addWidget(self.enable_live_lock_button)
        return card

    def _build_anomaly_card(self) -> QFrame:
        card, layout = _create_card("ANOMALY SCORE")

        self.anomaly_bar = QProgressBar()
        self.anomaly_bar.setRange(0, 100)
        self.anomaly_bar.setValue(0)
        self.anomaly_bar.setFormat("No score yet")
        layout.addWidget(self.anomaly_bar)

        self.anomaly_source_label = QLabel("Awaiting scored window")
        self.anomaly_source_label.setProperty("muted", True)
        layout.addWidget(self.anomaly_source_label)
        return card

    def _build_devices_card(self) -> QFrame:
        card, layout = _create_card("DEVICES")

        self._devices_container = QWidget()
        self._devices_container.setStyleSheet("background-color: transparent;")
        self._devices_layout = QVBoxLayout(self._devices_container)
        self._devices_layout.setContentsMargins(0, 0, 0, 0)
        self._devices_layout.setSpacing(8)
        layout.addWidget(self._devices_container)

        self._no_devices_label = QLabel("No input devices recorded yet")
        self._no_devices_label.setProperty("muted", True)
        self._devices_layout.addWidget(self._no_devices_label)
        return card

    def _build_engine_card(self) -> QFrame:
        card, layout = _create_card("AI ENGINE")

        fast_row = QHBoxLayout()
        self.fast_ml_label = QLabel("Fast Anomaly ML")
        self.fast_ml_status_label = QLabel("Active")
        self.fast_ml_status_label.setStyleSheet(
            f"color: {TOKENS['primary']}; font-weight: 600;"
        )
        fast_row.addWidget(self.fast_ml_label)
        fast_row.addStretch(1)
        fast_row.addWidget(self.fast_ml_status_label)
        layout.addLayout(fast_row)

        self.deep_nn_label = QLabel("Deep Neural Network (0 / 400, Phase 4)")
        self.deep_nn_label.setProperty("muted", True)
        self.deep_nn_label.setWordWrap(True)
        layout.addWidget(self.deep_nn_label)
        return card

    def _build_controls_card(self) -> QFrame:
        card, layout = _create_card("CONTROLS")

        layout.addWidget(_create_kicker("SENSITIVITY"))
        self.sensitivity_combo = QComboBox()
        for label, preset in _SENSITIVITY_OPTIONS:
            self.sensitivity_combo.addItem(label, preset.value)
        self.sensitivity_combo.currentIndexChanged.connect(self._on_sensitivity_index_changed)
        layout.addWidget(self.sensitivity_combo)

        self.dry_run_checkbox = QCheckBox("Dry-Run Mode")
        self.dry_run_checkbox.toggled.connect(self.dry_run_toggled.emit)
        layout.addWidget(self.dry_run_checkbox)

        guest_row = QHBoxLayout()
        guest_row.setSpacing(8)
        self.pause_guest_button = QPushButton("Pause (Guest)")
        self.pause_guest_menu = QMenu(self.pause_guest_button)
        for label, duration in _GUEST_DURATIONS:
            action = QAction(label, self.pause_guest_menu)
            action.triggered.connect(
                lambda _checked=False, d=duration: self.pause_guest_requested.emit(d)
            )
            self.pause_guest_menu.addAction(action)
        self.pause_guest_button.setMenu(self.pause_guest_menu)
        guest_row.addWidget(self.pause_guest_button)

        self.resume_guest_button = QPushButton("Resume Protection")
        self.resume_guest_button.setProperty("variant", "primary")
        self.resume_guest_button.setVisible(False)
        self.resume_guest_button.clicked.connect(self.resume_guest_requested.emit)
        guest_row.addWidget(self.resume_guest_button)
        layout.addLayout(guest_row)

        action_row = QHBoxLayout()
        action_row.setSpacing(8)
        self.retrain_button = QPushButton("Retrain")
        self.retrain_button.clicked.connect(self.retrain_requested.emit)
        action_row.addWidget(self.retrain_button)

        self.wipe_data_button = QPushButton("Wipe Data")
        self.wipe_data_button.setProperty("variant", "destructive")
        self.wipe_data_button.clicked.connect(self.wipe_data_requested.emit)
        action_row.addWidget(self.wipe_data_button)
        layout.addLayout(action_row)
        return card

    def _on_sensitivity_index_changed(self, index: int) -> None:
        raw = self.sensitivity_combo.itemData(index)
        if raw is None:
            return
        try:
            preset = SensitivityPreset(raw)
        except ValueError:
            return
        self.sensitivity_changed.emit(preset)

    def _create_device_row(self, progress: DeviceProgress) -> _DeviceRowWidgets:
        container = QWidget()
        container.setStyleSheet("background-color: transparent;")
        vbox = QVBoxLayout(container)
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.setSpacing(3)

        header = QHBoxLayout()
        header.setSpacing(8)
        name_label = QLabel(
            f"{progress.device_class.value} / {progress.device_key.device_id}"
        )
        state_label = QLabel(_device_status_text(progress))
        state_label.setProperty("muted", True)
        header.addWidget(name_label)
        header.addStretch(1)
        header.addWidget(state_label)
        vbox.addLayout(header)

        bar = QProgressBar()
        vbox.addWidget(bar)
        return _DeviceRowWidgets(
            container=container,
            name_label=name_label,
            state_label=state_label,
            progress_bar=bar,
        )

    def _rebuild_device_rows(self, devices: tuple[DeviceProgress, ...]) -> None:
        for row in self._device_rows.values():
            self._devices_layout.removeWidget(row.container)
            row.container.setParent(None)
            row.container.deleteLater()
        self._device_rows.clear()

        for dev in devices:
            row = self._create_device_row(dev)
            self._devices_layout.addWidget(row.container)
            self._device_rows[dev.device_key] = row

    def _update_devices(self, devices: tuple[DeviceProgress, ...]) -> None:
        self._no_devices_label.setVisible(len(devices) == 0)
        new_keys = [dev.device_key for dev in devices]
        if list(self._device_rows.keys()) != new_keys:
            self._rebuild_device_rows(devices)

        for dev in devices:
            row = self._device_rows[dev.device_key]
            row.name_label.setText(
                f"{dev.device_class.value} / {dev.device_key.device_id}"
            )
            status_text = _device_status_text(dev)
            row.state_label.setText(status_text)
            if dev.model_fitted:
                accent = TOKENS["status_positive"]
                style = f"color: {accent}; font-weight: 600;"
            elif not dev.approved:
                accent = TOKENS["status_negative"]
                style = f"color: {accent};"
            else:
                accent = TOKENS["primary"]
                style = f"color: {accent};"
            if row._last_accent != accent:
                row.state_label.setStyleSheet(style)
                row._last_accent = accent

            target = max(1, dev.fast_ml_target)
            row.progress_bar.setRange(0, target)
            row.progress_bar.setValue(min(dev.window_count, target))
            row.progress_bar.setFormat(f"{dev.window_count} / {dev.fast_ml_target}")

    def _update_engine_summary(self, snapshot: EngineStatusSnapshot) -> None:
        engine_label = (
            "Fast Anomaly ML" if snapshot.engine_id == "fast_ml" else snapshot.engine_id
        )
        self.fast_ml_label.setText(engine_label)
        self.fast_ml_status_label.setText("Active")

        if snapshot.devices:
            approved = [dev for dev in snapshot.devices if dev.approved]
            basis = approved if approved else list(snapshot.devices)
            deep_count = min(dev.window_count for dev in basis)
            deep_target = max(dev.deep_nn_target for dev in basis)
        else:
            deep_count = 0
            deep_target = 400
        self.deep_nn_label.setText(
            f"Deep Neural Network ({deep_count} / {deep_target}, Phase 4)"
        )

    def device_list_count(self) -> int:
        """Return the number of device rows currently displayed."""
        return len(self._device_rows)

    def update_snapshot(self, snapshot: EngineStatusSnapshot) -> None:
        """Update all sections from an EngineStatusSnapshot without emitting user signals."""
        accent = state_accent_hex(snapshot.state)
        self.status_value_label.setText(status_label(snapshot.state))
        if accent != self._last_status_accent:
            self.status_value_label.setStyleSheet(f"font-size: 20px; color: {accent};")
            self._last_status_accent = accent

        countdown = _countdown_text(snapshot)
        self.countdown_label.setText(countdown)
        self.countdown_label.setVisible(bool(countdown))

        self.enable_live_lock_button.setVisible(
            snapshot.state == ProtectionState.DRY_RUN_WATCHING
        )

        if snapshot.last_score is None:
            self.anomaly_bar.setValue(0)
            self.anomaly_bar.setFormat("No score yet")
            self.anomaly_source_label.setText("Awaiting scored window")
        else:
            pct = round(max(0.0, min(1.0, snapshot.last_score)) * 100)
            self.anomaly_bar.setValue(pct)
            self.anomaly_bar.setFormat(f"{pct}%")
            modality_text = (
                snapshot.last_modality.value
                if snapshot.last_modality is not None
                else "unknown"
            )
            device_text = snapshot.last_device_id or "unknown"
            self.anomaly_source_label.setText(f"{modality_text} / {device_text}")

        self._update_devices(snapshot.devices)
        self._update_engine_summary(snapshot)

        with QSignalBlocker(self.sensitivity_combo):
            idx = self.sensitivity_combo.findData(snapshot.sensitivity.value)
            if idx >= 0:
                self.sensitivity_combo.setCurrentIndex(idx)

        with QSignalBlocker(self.dry_run_checkbox):
            self.dry_run_checkbox.setChecked(
                snapshot.state == ProtectionState.DRY_RUN_WATCHING
            )
            self.dry_run_checkbox.setEnabled(
                snapshot.state in _DRY_RUN_CONTROLLABLE_STATES
            )

        self.pause_guest_button.setEnabled(snapshot.state in _GUEST_PAUSABLE_STATES)
        self.resume_guest_button.setVisible(
            snapshot.state == ProtectionState.PAUSED_GUEST
        )

    def allow_real_close(self) -> None:
        """Allow the next closeEvent to actually close the window during shutdown."""
        self._allow_close = True

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._allow_close:
            event.accept()
            super().closeEvent(event)
            return
        event.ignore()
        if self._hide_to_tray:
            self.hide()
        else:
            self.showMinimized()
