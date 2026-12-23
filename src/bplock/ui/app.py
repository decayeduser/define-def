"""Desktop application bootstrap and `bplock-ui` CLI entrypoint."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

from PySide6.QtWidgets import QApplication, QDialog, QSystemTrayIcon

from bplock.config import AppConfig, resolve_data_dir
from bplock.engine.orchestrator import ProtectionOrchestrator
from bplock.platform import PlatformAdapter, create_platform_adapter
from bplock.security import hash_pin
from bplock.types import ProtectionState
from bplock.ui.pin_dialog import PinSetupDialog
from bplock.ui.theme import build_stylesheet
from bplock.ui.tray import Notifier, PinPrompter, TrayController

AdapterFactory = Callable[[str], PlatformAdapter]
PinSetupRunner = Callable[[], str | None]


def _default_pin_setup_runner() -> str | None:
    dialog = PinSetupDialog()
    if dialog.exec() == QDialog.DialogCode.Accepted:
        return dialog.pin_value
    return None


class DesktopApp:
    """Coordinates Qt initialization, first-run PIN setup, capture, tray, and shutdown."""

    def __init__(
        self,
        *,
        data_dir: Path | None = None,
        adapter_factory: AdapterFactory = create_platform_adapter,
        pin_setup_runner: PinSetupRunner | None = None,
        pin_prompter: PinPrompter | None = None,
        notifier: Notifier | None = None,
        start_timer: bool = True,
    ) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else resolve_data_dir()
        self.config_path = self.data_dir / "config.json"
        self._adapter_factory = adapter_factory
        self._pin_setup_runner = pin_setup_runner or _default_pin_setup_runner
        self._pin_prompter = pin_prompter
        self._notifier = notifier
        self._start_timer = start_timer

        self.qapp: QApplication | None = None
        self.orchestrator: ProtectionOrchestrator | None = None
        self.tray: TrayController | None = None
        self._shut_down = False

    def _ensure_qapp(self) -> QApplication:
        app = QApplication.instance()
        if app is None:
            app = QApplication([])
        app.setQuitOnLastWindowClosed(False)
        app.setApplicationName("bplock")
        app.setStyleSheet(build_stylesheet())
        self.qapp = app
        return app

    def _load_or_create_config(self) -> AppConfig:
        if self.config_path.exists():
            return AppConfig.load(self.config_path)
        return AppConfig(data_dir=self.data_dir)

    def start(self) -> bool:
        """Initialize Qt, run first-run PIN onboarding if needed, and start protection."""
        self._ensure_qapp()
        config = self._load_or_create_config()

        if not (config.pin_hash and config.pin_hash.strip()):
            pin = self._pin_setup_runner()
            if not pin:
                return False
            config.pin_hash = hash_pin(pin)
            config.save(self.config_path)

        adapter = self._adapter_factory(config.device_salt)
        orchestrator = ProtectionOrchestrator(
            config,
            adapter,
            config_path=self.config_path,
        )
        tray = TrayController(
            orchestrator,
            on_quit=self.quit,
            pin_prompter=self._pin_prompter,
            notifier=self._notifier,
            start_timer=self._start_timer,
        )
        self.orchestrator = orchestrator
        self.tray = tray
        self._shut_down = False

        orchestrator.start()
        if (
            not QSystemTrayIcon.isSystemTrayAvailable()
            or orchestrator.state
            in (ProtectionState.LEARNING, ProtectionState.DRY_RUN_WATCHING)
        ):
            tray.show_control_window()
        return True

    def shutdown(self) -> None:
        """Cleanly stop timers, popups, tray, control window, capture, and archive."""
        if self._shut_down:
            return
        self._shut_down = True
        if self.tray is not None:
            self.tray.shutdown()
        if self.orchestrator is not None:
            self.orchestrator.close()

    def quit(self) -> None:
        """Shut down cleanly and exit the Qt event loop."""
        self.shutdown()
        if self.qapp is not None:
            self.qapp.quit()

    def run(self) -> int:
        """Start the application and enter the Qt event loop until PIN-verified quit."""
        if not self.start():
            return 0
        assert self.qapp is not None
        self.qapp.aboutToQuit.connect(self.shutdown)
        try:
            return int(self.qapp.exec())
        finally:
            try:
                self.qapp.aboutToQuit.disconnect(self.shutdown)
            except (RuntimeError, TypeError):
                pass
            self.shutdown()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="bplock-ui",
        description="Behavioral PC lock desktop tray application.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Override the per-user bplock data directory.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entrypoint for the `bplock-ui` console script."""
    args = _parse_args(argv)
    desktop_app = DesktopApp(data_dir=args.data_dir)
    return desktop_app.run()


if __name__ == "__main__":
    raise SystemExit(main())
