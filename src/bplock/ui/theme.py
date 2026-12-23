"""Obsidian-and-Orange Qt stylesheet, design tokens, status copy, and tray icon renderer."""

from __future__ import annotations

import math

from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap

from bplock.types import ProtectionState

TOKENS: dict[str, str] = {
    "background": "#000000",
    "foreground": "#FFFFFF",
    "surface": "#1F1F1F",
    "surface_hover": "#2A2A2A",
    "surface_active": "#333333",
    "surface_foreground": "#FFFFFF",
    "primary": "#FF9B22",
    "primary_hover": "#E68612",
    "primary_foreground": "#000000",
    "secondary": "#FFFFFF",
    "secondary_hover": "#E5E5E5",
    "secondary_foreground": "#000000",
    "muted": "#262626",
    "muted_foreground": "#8C8C8C",
    "accent": "#FF9B22",
    "accent_foreground": "#000000",
    "border": "#2B2B2B",
    "border_subtle": "#242424",
    "border_strong": "#404040",
    "destructive": "#D9383A",
    "destructive_hover": "#B92B2D",
    "destructive_foreground": "#FFFFFF",
    "status_positive": "#FFFFFF",
    "status_highlight": "#FF9B22",
    "status_neutral": "#8C8C8C",
    "status_negative": "#D9383A",
}

_STATE_ACCENTS: dict[ProtectionState, str] = {
    ProtectionState.WATCHING: TOKENS["status_positive"],
    ProtectionState.LEARNING: TOKENS["status_highlight"],
    ProtectionState.DRY_RUN_WATCHING: TOKENS["status_highlight"],
    ProtectionState.COOLDOWN: TOKENS["status_neutral"],
    ProtectionState.PAUSED_GUEST: TOKENS["status_neutral"],
    ProtectionState.UNCONFIGURED: TOKENS["status_neutral"],
    ProtectionState.CHALLENGE_POPUP: TOKENS["status_negative"],
    ProtectionState.NEW_DEVICE_PROMPT: TOKENS["status_negative"],
}

_STATE_LABELS: dict[ProtectionState, str] = {
    ProtectionState.UNCONFIGURED: "Setup Required",
    ProtectionState.LEARNING: "Learning",
    ProtectionState.DRY_RUN_WATCHING: "Dry-Run",
    ProtectionState.WATCHING: "Watching",
    ProtectionState.CHALLENGE_POPUP: "Verification Required",
    ProtectionState.NEW_DEVICE_PROMPT: "New Device Pending",
    ProtectionState.COOLDOWN: "Cooldown",
    ProtectionState.PAUSED_GUEST: "Paused",
}


def state_accent_hex(state: ProtectionState) -> str:
    """Return the brand accent hex color associated with a ProtectionState."""
    return _STATE_ACCENTS[state]


def status_label(state: ProtectionState) -> str:
    """Return an explicit, punctuation-free UI status label for a ProtectionState."""
    return _STATE_LABELS[state]


def format_countdown(seconds: float) -> str:
    """Format remaining countdown seconds as MM:SS, clamping invalid or negative values."""
    if not math.isfinite(seconds) or seconds <= 0.0:
        return "00:00"
    total_seconds = math.ceil(seconds)
    minutes, secs = divmod(total_seconds, 60)
    return f"{minutes:02d}:{secs:02d}"


def build_stylesheet() -> str:
    """Build the Obsidian-and-Orange Qt stylesheet with strict 0px sharp corners."""
    t = TOKENS
    return f"""
QWidget {{
    background-color: {t["background"]};
    color: {t["foreground"]};
    font-family: "Inter", sans-serif;
    font-size: 13px;
    border-radius: 0px;
}}

QMainWindow, QDialog {{
    background-color: {t["background"]};
    color: {t["foreground"]};
    border-radius: 0px;
}}

QFrame {{
    border-radius: 0px;
}}

QFrame[card="true"] {{
    background-color: {t["surface"]};
    border: 1px solid {t["border"]};
    border-radius: 0px;
}}

QLabel {{
    background-color: transparent;
    color: {t["foreground"]};
    border-radius: 0px;
}}

QLabel[muted="true"] {{
    color: {t["muted_foreground"]};
    border-radius: 0px;
}}

QLabel[heading="true"] {{
    font-family: "Barlow Condensed", "Oswald", "Inter", sans-serif;
    font-weight: 700;
    letter-spacing: 1px;
    border-radius: 0px;
}}

QPushButton {{
    background-color: {t["surface"]};
    color: {t["surface_foreground"]};
    border: 1px solid {t["border"]};
    border-radius: 0px;
    padding: 8px 14px;
    font-weight: 600;
}}

QPushButton:hover {{
    background-color: {t["surface_hover"]};
    border: 1px solid {t["border_strong"]};
    border-radius: 0px;
}}

QPushButton:pressed {{
    background-color: {t["surface_active"]};
    border-radius: 0px;
}}

QPushButton[variant="primary"] {{
    background-color: {t["primary"]};
    color: {t["primary_foreground"]};
    border: 1px solid {t["primary"]};
    border-radius: 0px;
    font-weight: 700;
}}

QPushButton[variant="primary"]:hover {{
    background-color: {t["primary_hover"]};
    border: 1px solid {t["primary_hover"]};
    border-radius: 0px;
}}

QPushButton[variant="destructive"] {{
    background-color: {t["destructive"]};
    color: {t["destructive_foreground"]};
    border: 1px solid {t["destructive"]};
    border-radius: 0px;
    font-weight: 700;
}}

QPushButton[variant="destructive"]:hover {{
    background-color: {t["destructive_hover"]};
    border: 1px solid {t["destructive_hover"]};
    border-radius: 0px;
}}

QPushButton:disabled,
QPushButton[variant="primary"]:disabled,
QPushButton[variant="destructive"]:disabled {{
    background-color: {t["muted"]};
    color: {t["muted_foreground"]};
    border: 1px solid {t["border_subtle"]};
    border-radius: 0px;
}}

QLineEdit {{
    background-color: {t["surface"]};
    color: {t["foreground"]};
    border: 1px solid {t["border"]};
    border-radius: 0px;
    padding: 6px 10px;
    selection-background-color: {t["primary"]};
    selection-color: {t["primary_foreground"]};
}}

QLineEdit:focus {{
    border: 1px solid {t["primary"]};
    border-radius: 0px;
}}

QComboBox {{
    background-color: {t["surface"]};
    color: {t["foreground"]};
    border: 1px solid {t["border"]};
    border-radius: 0px;
    padding: 6px 10px;
}}

QComboBox:hover {{
    background-color: {t["surface_hover"]};
    border: 1px solid {t["border_strong"]};
    border-radius: 0px;
}}

QComboBox::drop-down {{
    border: none;
    border-left: 1px solid {t["border"]};
    border-radius: 0px;
    width: 24px;
}}

QComboBox QAbstractItemView {{
    background-color: {t["surface"]};
    color: {t["foreground"]};
    border: 1px solid {t["border_strong"]};
    border-radius: 0px;
    selection-background-color: {t["primary"]};
    selection-color: {t["primary_foreground"]};
}}

QProgressBar {{
    background-color: {t["muted"]};
    color: {t["foreground"]};
    border: 1px solid {t["border"]};
    border-radius: 0px;
    text-align: center;
    min-height: 16px;
}}

QProgressBar::chunk {{
    background-color: {t["primary"]};
    border-radius: 0px;
}}

QCheckBox {{
    background-color: transparent;
    color: {t["foreground"]};
    spacing: 8px;
    border-radius: 0px;
}}

QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    background-color: {t["surface"]};
    border: 1px solid {t["border_strong"]};
    border-radius: 0px;
}}

QCheckBox::indicator:checked {{
    background-color: {t["primary"]};
    border: 1px solid {t["primary"]};
    border-radius: 0px;
}}

QMenu {{
    background-color: {t["surface"]};
    color: {t["foreground"]};
    border: 1px solid {t["border"]};
    border-radius: 0px;
    padding: 4px;
}}

QMenu::item {{
    padding: 6px 14px;
    border-radius: 0px;
}}

QMenu::item:selected {{
    background-color: {t["surface_hover"]};
    color: {t["primary"]};
    border-radius: 0px;
}}

QMenu::separator {{
    height: 1px;
    background-color: {t["border"]};
    margin: 4px 0px;
}}

QToolTip {{
    background-color: {t["surface"]};
    color: {t["foreground"]};
    border: 1px solid {t["border_strong"]};
    border-radius: 0px;
    padding: 6px 8px;
}}
""".strip()


def render_tray_icon(state: ProtectionState, size: int = 64) -> QIcon:
    """Render a crisp square tray icon with a 2px #2B2B2B border and geometric lock mark."""
    if size <= 0:
        raise ValueError(f"size must be positive, got {size}")

    bg_color = QColor(TOKENS["background"])
    border_color = QColor(TOKENS["border"])
    accent_color = QColor(state_accent_hex(state))

    pixmap = QPixmap(size, size)
    pixmap.fill(bg_color)

    painter = QPainter(pixmap)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        # Sharp 2px outer border painted via exact integer fills.
        if size > 4:
            painter.fillRect(0, 0, size, size, border_color)
            painter.fillRect(2, 2, size - 4, size - 4, bg_color)

        inner = max(4, size - 4)
        pad = max(2, round(inner * 0.18))
        box_x = 2 + pad
        box_w = max(4, size - 2 * box_x)
        top_y = 2 + pad
        bottom_y = size - 2 - pad

        # Square geometric shackle centered above lock body.
        shackle_h = max(2, round(box_w * 0.40))
        shackle_inset = max(1, round(box_w * 0.18))
        stroke = max(1, round(box_w * 0.18))
        shackle_x = box_x + shackle_inset
        shackle_w = max(3, box_w - 2 * shackle_inset)
        painter.fillRect(shackle_x, top_y, shackle_w, shackle_h, accent_color)

        hole_w = shackle_w - 2 * stroke
        hole_h = shackle_h - stroke
        if hole_w > 0 and hole_h > 0:
            painter.fillRect(shackle_x + stroke, top_y + stroke, hole_w, hole_h, bg_color)

        # Square geometric lock body with sharp keyhole notch.
        body_y = top_y + shackle_h
        body_h = max(3, bottom_y - body_y)
        painter.fillRect(box_x, body_y, box_w, body_h, accent_color)

        if box_w >= 6 and body_h >= 6:
            key_w = max(2, round(box_w * 0.22))
            key_h = max(2, round(body_h * 0.42))
            key_x = box_x + (box_w - key_w) // 2
            key_y = body_y + (body_h - key_h) // 2
            painter.fillRect(key_x, key_y, key_w, key_h, bg_color)
    finally:
        painter.end()

    return QIcon(pixmap)
