"""Shared pytest fixtures for bplock tests."""

from __future__ import annotations

import pytest


@pytest.fixture(scope="session")
def qapp():
    """Provide a session-wide QApplication without importing Qt for headless core tests."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app
