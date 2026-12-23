"""Tests for the Obsidian-and-Orange PySide6 theme, tray icon renderer, and brand invariants."""

from __future__ import annotations

import re

import pytest

from bplock.types import ProtectionState
from bplock.ui.theme import (
    TOKENS,
    build_stylesheet,
    format_countdown,
    render_tray_icon,
    state_accent_hex,
    status_label,
)

_FORBIDDEN_GREEN_RE = re.compile(
    r"(?i)\b(green|lime|emerald|sage|teal)\b|#(?:b8fc64|b7da97|10b981|00ff00|008000)"
)


def _is_green_hex(hex_color: str) -> bool:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return False
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return g > r + 20 and g > b + 20


def test_stylesheet_enforces_obsidian_orange_zero_green_and_sharp_corners():
    """Review Focus #5: zero green hues and zero rounded corners anywhere."""
    qss = build_stylesheet()
    assert "#000000" in qss
    assert "#1F1F1F" in qss
    assert "#FF9B22" in qss
    assert "border-radius: 0px" in qss
    assert _FORBIDDEN_GREEN_RE.search(qss) is None
    for m in re.finditer(r"#[0-9a-fA-F]{6}\b", qss):
        assert not _is_green_hex(m.group(0)), f"Green hex found: {m.group(0)}"
    for m in re.finditer(r"border-radius\s*:\s*([^;]+);", qss):
        assert m.group(1).strip() in ("0", "0px")
    for token_val in TOKENS.values():
        assert not _is_green_hex(token_val)


def test_status_labels_are_explicit_and_free_of_exclamation_marks():
    for state in ProtectionState:
        label = status_label(state)
        assert label.strip()
        assert "!" not in label
        assert not _is_green_hex(state_accent_hex(state))


def test_format_countdown_and_square_tray_icons_offscreen(qapp):
    assert format_countdown(0.0) == "00:00"
    assert format_countdown(-5.0) == "00:00"
    assert format_countdown(float("nan")) == "00:00"
    assert format_countdown(600.0) == "10:00"
    assert format_countdown(65.2) == "01:06"

    qss = build_stylesheet()
    qapp.setStyleSheet(qss)
    assert qapp.styleSheet() == qss

    for state in ProtectionState:
        icon = render_tray_icon(state, size=32)
        assert not icon.isNull()
        pm = icon.pixmap(32, 32)
        assert pm.width() == 32 and pm.height() == 32

        img = pm.toImage()
        allowed = {TOKENS["background"], TOKENS["border"], state_accent_hex(state)}
        observed_colors: set[str] = set()
        for y in range(32):
            for x in range(32):
                hex_rgb = img.pixelColor(x, y).name().upper()
                observed_colors.add(hex_rgb)
                assert hex_rgb in allowed, f"Unexpected pixel {hex_rgb} at ({x},{y}) for {state}"
                assert not _is_green_hex(hex_rgb)
        assert state_accent_hex(state) in observed_colors
        assert img.pixelColor(0, 0).name().upper() == TOKENS["border"]

    with pytest.raises(ValueError):
        render_tray_icon(ProtectionState.WATCHING, size=0)
