"""Obsidian-and-Orange PySide6 desktop UI for bplock."""

from bplock.ui.app import DesktopApp, main
from bplock.ui.challenge_popup import CountdownChallengeDialog
from bplock.ui.control_window import ControlWindow
from bplock.ui.pin_dialog import PinPromptDialog, PinSetupDialog
from bplock.ui.theme import (
    TOKENS,
    build_stylesheet,
    format_countdown,
    render_tray_icon,
    state_accent_hex,
    status_label,
)
from bplock.ui.tray import TrayController

__all__ = [
    "ControlWindow",
    "CountdownChallengeDialog",
    "DesktopApp",
    "PinPromptDialog",
    "PinSetupDialog",
    "TOKENS",
    "TrayController",
    "build_stylesheet",
    "format_countdown",
    "main",
    "render_tray_icon",
    "state_accent_hex",
    "status_label",
]
