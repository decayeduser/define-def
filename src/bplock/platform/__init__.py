"""Cross-platform OS input capture and screen locking adapters."""

from bplock.platform.base import (
    InputCapture,
    PlatformAdapter,
    ScreenLockError,
    ScreenLocker,
    enqueue_event_nowait,
)
from bplock.platform.factory import create_platform_adapter

__all__ = [
    "InputCapture",
    "PlatformAdapter",
    "ScreenLockError",
    "ScreenLocker",
    "create_platform_adapter",
    "enqueue_event_nowait",
]
