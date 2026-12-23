"""Abstract protocols and shared helpers for OS input capture and screen locking."""

from dataclasses import dataclass
import queue
from typing import Protocol

from bplock.types import RawInputEvent


class ScreenLockError(RuntimeError):
    """Raised when the OS screen locker fails or reports a non-success status."""


class InputCapture(Protocol):
    """Per-device non-blocking OS input event listener."""

    def start(self, event_queue: queue.Queue[RawInputEvent]) -> None:
        """Start capturing raw timing-only input events into event_queue."""
        ...

    def stop(self) -> None:
        """Stop capturing input events and release OS resources."""
        ...


class ScreenLocker(Protocol):
    """OS session locker that verifies the lock request succeeded."""

    def lock(self) -> None:
        """Lock the active OS session or raise ScreenLockError on failure."""
        ...


@dataclass(frozen=True)
class PlatformAdapter:
    """Bundle of platform-specific input capture and screen locking implementations."""

    platform_name: str
    capture: InputCapture
    locker: ScreenLocker


def enqueue_event_nowait(
    event_queue: queue.Queue[RawInputEvent],
    event: RawInputEvent,
) -> bool:
    """Push an event without blocking; return False if dropped due to queue.Full."""
    try:
        event_queue.put_nowait(event)
        return True
    except queue.Full:
        return False
